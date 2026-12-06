"""How sure each body part of a reconstruction is, and one quality score
per person: the same for every approach, from evidence that needs no 3D
truth.

**Landmark confidence.** Each canonical landmark the body has gets

    confidence = detector * agreement * visibility * spread

each factor 0-1:

- ``detector``: the 2D model's confidence in its landmark, full at
  ``detector_full`` and above (0 when the 2D model gave none). Approach B
  joints seen only in neighbouring frames count at least half.
- ``agreement``: ``exp(-e² / 2σ²)`` of the body's projection from that 2D
  landmark, ``e`` in box heights (1 when not compared: the 2D landmark
  was too unsure to compare with, which ``detector`` already counts).
- ``visibility``: where the body puts the part, seen from the camera:
  ``visible`` 1, behind the own body (``self_occluded``) 0.5, behind
  another person nearer the camera (``occluded``) 0.2, outside the frame
  0. Another person hides it when the part projects onto their mask (the
  detector's, the nearer person having the lower feet in the frame, as
  ``inputs.refine_masks`` orders them), or when the camera's ray to it
  passes through their reconstructed body. The own body hides it when the
  ray passes through a limb or the torso of the same body first (the body
  as capsules, ``CAPSULES``), not counting the part's own limb: a heel
  behind its own shin is a few pixels at broadcast size, and the 2D
  model's business.
- ``spread`` (approach B): ``exp(-u / spread_scale)`` of the larger of the
  joint's spread about the pelvis and its distance in a plausible
  alternative solution.

The levels: ``high`` at ``high`` (0.6) and above, ``medium`` at
``medium`` (0.25) and above, ``low`` below. A part hidden behind another
player (0.2) or outside the frame is therefore ``low`` however sure the 2D
model was: there the 2D model may well be reading the other player's leg.
So is a part far (about 12% of the height) from a confident 2D landmark:
the body and the frame disagree there.

**Quality score.** The weighted mean (``QUALITY_WEIGHTS``) of the
components a person has, each 0-1:

- ``landmarks``: the mean landmark confidence (face points a quarter each);
- ``fit``: ``exp(-m² / 2·0.05²)`` of the median projection error ``m``
  in box heights;
- ``silhouette``: the mask IoU, 0.3 → 0 to 0.8 → 1;
- ``ground``: ``exp(-d² / 2·0.5²)`` of the feet's distance from the ground
  position (left out when the body was put there: ``anchored``);
- ``plausibility``: the height against the usual height of the class, and
  a lean beyond 20°;
- ``placement``: ``exp(-σ² / 2·0.5²)`` of the body's spread along the
  camera ray (approaches B and C).

None of these constants is fitted to truth yet: the hand-labelled players
are still being labelled. ``evaluation.body_confidence_benchmark`` checks
how well the confidence ranks the projected bodies' errors against the
hand labels, and whether its hidden parts are those the labeller marked
hidden.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

from backend.vision.pose.landmarks import INDEX, LANDMARKS

from .models import ConfidenceInfo, ConfidenceLevel, LandmarkConfidence, QualityScore, Visibility

#: The body as capsules for the ray test: ``(a, b, radius m, name)`` for a
#: person 1.80 m tall; ``head`` is the middle of the ears, nose and head top.
CAPSULES: tuple[tuple[str, str, float, str], ...] = (
    ("neck", "pelvis", 0.11, "torso"),
    ("left_shoulder", "left_hip", 0.07, "left side of the torso"),
    ("right_shoulder", "right_hip", 0.07, "right side of the torso"),
    ("left_shoulder", "right_shoulder", 0.06, "shoulders"),
    ("left_hip", "right_hip", 0.08, "hips"),
    ("neck", "head", 0.1, "head"),
    *((f"{s}_{a}", f"{s}_{b}", r, f"{s} {n}") for s in ("left", "right") for a, b, r, n in (
        ("shoulder", "elbow", 0.045, "upper arm"), ("elbow", "wrist", 0.035, "forearm"),
        ("hip", "knee", 0.07, "thigh"), ("knee", "ankle", 0.05, "shin"),
        ("ankle", "big_toe", 0.035, "foot"), ("heel", "big_toe", 0.03, "foot"))),
)


def limb(name: str) -> str:
    """The limb of a landmark or a capsule (``CAPSULES``' names): a part is
    not hidden by its own limb."""
    if name in ("head", "head_top", "nose", "left_eye", "right_eye", "left_ear", "right_ear"):
        return "head"
    for side in ("left", "right"):
        if not name.startswith(side):
            continue
        if any(k in name for k in ("elbow", "wrist", "upper arm", "forearm")):
            return f"{side} arm"
        if any(k in name for k in ("knee", "ankle", "heel", "toe", "thigh", "shin", "foot")):
            return f"{side} leg"
    return "torso"


#: A part this far (m) behind the front of a capsule, at least, is hidden by it.
HIDDEN_MARGIN_M = 0.03
#: Landmarks inside a capsule (this many radii from its axis) are not hidden by it.
_INSIDE = 1.25

#: The face's small points count a quarter in the mean.
_FACE = ("left_eye", "right_eye", "left_ear", "right_ear")
#: Hands and arms do not count for offside (Law 11).
_ARMS = ("left_elbow", "right_elbow", "left_wrist", "right_wrist")
OFFSIDE_PARTS: tuple[str, ...] = tuple(n for n in LANDMARKS if n not in _ARMS)

QUALITY_WEIGHTS: dict[str, float] = {
    "landmarks": 0.35, "fit": 0.2, "silhouette": 0.15, "ground": 0.1, "plausibility": 0.1, "placement": 0.1,
}


@dataclass(frozen=True)
class ConfidenceSettings:
    detector_full: float = 0.5
    #: Box heights.
    agreement_sigma: float = 0.07
    visibility: dict[str, float] = field(default_factory=lambda: {
        "visible": 1.0, "self_occluded": 0.5, "occluded": 0.2, "outside": 0.0})
    spread_scale_m: float = 0.3
    high: float = 0.6
    medium: float = 0.25
    #: Seen only in neighbouring frames (approach B): the detector factor's floor.
    neighbours_floor: float = 0.5

    def info(self, vertex_confidence: bool) -> ConfidenceInfo:
        return ConfidenceInfo(detector_full=self.detector_full, agreement_sigma=self.agreement_sigma,
                              visibility_factors=dict(self.visibility), spread_scale_m=self.spread_scale_m,
                              high=self.high, medium=self.medium,
                              quality_weights=dict(QUALITY_WEIGHTS), vertex_confidence=vertex_confidence)


def level(confidence: float, settings: ConfidenceSettings = ConfidenceSettings()) -> ConfidenceLevel:
    if confidence >= settings.high:
        return "high"
    return "medium" if confidence >= settings.medium else "low"


# ------------------------------------------------------------------ visibility


@dataclass(frozen=True)
class Occluder:
    """Another person of the frame who may hide this one's parts."""

    key: str
    #: Boolean mask of the frame's size, or ``None``.
    mask: np.ndarray | None
    #: Their reconstructed canonical landmarks ``(26, 3)`` (world), or ``None``.
    world: np.ndarray | None = None
    stature_m: float = 1.8


def _head(world: np.ndarray) -> np.ndarray:
    pts = world[[INDEX[n] for n in ("left_ear", "right_ear", "nose", "head_top")]]
    pts = pts[np.isfinite(pts).all(axis=1)]
    return pts.mean(axis=0) if len(pts) else np.full(3, np.nan)


def capsules(world: np.ndarray, stature_m: float = 1.8) -> tuple[np.ndarray, np.ndarray, np.ndarray, list[str]]:
    """The body's capsules with both ends known: starts ``(K, 3)``, ends,
    radii ``(K,)`` and names."""
    world = np.asarray(world, np.float64)
    head = _head(world)
    scale = stature_m / 1.8 if np.isfinite(stature_m) and stature_m > 0 else 1.0
    a, b, r, names = [], [], [], []
    for p, q, radius, name in CAPSULES:
        pa = head if p == "head" else world[INDEX[p]]
        pb = head if q == "head" else world[INDEX[q]]
        if np.isfinite(pa).all() and np.isfinite(pb).all():
            a.append(pa)
            b.append(pb)
            r.append(radius * scale)
            names.append(name)
    return (np.array(a, np.float64).reshape(-1, 3), np.array(b, np.float64).reshape(-1, 3),
            np.array(r, np.float64), names)


def _segment_distances(p0: np.ndarray, p1: np.ndarray, q0: np.ndarray, q1: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Closest distance between segments ``p0p1`` ``(N, 3)`` and each of
    ``q0q1`` ``(K, 3)``: ``(N, K)`` distances and the parameter along ``p``
    (0 at ``p0``) of the closest point."""
    d1 = (p1 - p0)[:, None, :]
    d2 = (q1 - q0)[None, :, :]
    r = p0[:, None, :] - q0[None, :, :]
    a = (d1 * d1).sum(-1)
    e = (d2 * d2).sum(-1)
    f = (d2 * r).sum(-1)
    c = (d1 * r).sum(-1)
    b = (d1 * d2).sum(-1)
    denom = a * e - b * b
    with np.errstate(divide="ignore", invalid="ignore"):
        s = np.where(denom > 1e-12, np.clip((b * f - c * e) / denom, 0.0, 1.0), 0.0)
        t = np.where(e > 1e-12, (b * s + f) / e, 0.0)
        t_c = np.clip(t, 0.0, 1.0)
        s = np.where(t != t_c, np.where(a > 1e-12, np.clip((b * t_c - c) / a, 0.0, 1.0), 0.0), s)
    closest = (p0[:, None, :] + s[..., None] * d1) - (q0[None, :, :] + t_c[..., None] * d2)
    return np.linalg.norm(closest, axis=-1), s


def _point_segment(p: np.ndarray, q0: np.ndarray, q1: np.ndarray) -> np.ndarray:
    """Distance of points ``(N, 3)`` from segments ``(K, 3)``: ``(N, K)``."""
    d = q1 - q0
    length2 = np.maximum((d * d).sum(-1), 1e-12)
    t = np.clip(((p[:, None, :] - q0[None]) * d[None]).sum(-1) / length2, 0.0, 1.0)
    return np.linalg.norm(p[:, None, :] - (q0[None] + t[..., None] * d[None]), axis=-1)


def hidden_by_body(centre: np.ndarray, points: np.ndarray, world: np.ndarray, stature_m: float = 1.8,
                   own: bool = True, names: list[str] | None = None) -> list[str | None]:
    """For each point ``(N, 3)``, the name of the capsule of the body
    ``world`` (canonical, ``(26, 3)``) that the camera's ray reaches first
    on its way to it (``None``: none). With ``own``, the body is the
    point's own: a capsule the point is inside of, or of the point's own
    limb (``names``: the points' landmark names), hides nothing."""
    points = np.asarray(points, np.float64).reshape(-1, 3)
    out: list[str | None] = [None] * len(points)
    a, b, r, capsule_names = capsules(world, stature_m)
    ok = np.isfinite(points).all(axis=1)
    if not len(r) or not ok.any():
        return out
    pts = points[ok]
    centre = np.asarray(centre, np.float64).reshape(3)
    dist, s = _segment_distances(np.repeat(centre[None], len(pts), 0), pts, a, b)
    reach = np.linalg.norm(pts - centre, axis=1)
    # The ray meets the capsule before reaching the point, by a margin.
    before = s * reach[:, None] < reach[:, None] - (r[None] + HIDDEN_MARGIN_M)
    hit = (dist < r[None]) & before
    if own:
        hit &= _point_segment(pts, a, b) > _INSIDE * r[None]
        if names is not None:
            limbs = np.array([limb(c) for c in capsule_names])
            hit &= limbs[None] != np.array([limb(n) for n, keep in zip(names, ok) if keep])[:, None]
    for row, i in enumerate(np.flatnonzero(ok)):
        k = np.flatnonzero(hit[row])
        if len(k):
            # The capsule nearest the camera along the ray.
            out[i] = capsule_names[int(k[np.argmin(s[row, k])])]
    return out


def visibility(image: np.ndarray, world: np.ndarray, own_world: np.ndarray, centre: np.ndarray, shape: tuple[int, int],
               occluders: list[Occluder], stature_m: float = 1.8) -> tuple[list[Visibility], list[str | None]]:
    """Each landmark's visibility and what hides it. ``image`` ``(26, 2)``
    are the body's landmarks projected into the frame, ``world`` the same
    in the world (or the camera frame, with ``centre`` the origin);
    ``own_world`` the body whose capsules can hide them (usually ``world``);
    ``occluders`` the people nearer the camera."""
    h, w = shape
    image = np.asarray(image, np.float64).reshape(-1, 2)
    n = len(image)
    vis: list[Visibility] = ["visible"] * n
    by: list[str | None] = [None] * n
    for j in range(n):
        u, v = image[j]
        if not (np.isfinite(u) and np.isfinite(v)):
            continue
        if not (0 <= u < w and 0 <= v < h):
            vis[j] = "outside"
            continue
        x, y = int(u), int(v)
        for o in occluders:
            if o.mask is not None and o.mask[y, x]:
                vis[j], by[j] = "occluded", o.key
                break
    others = [o for o in occluders if o.world is not None]
    rest = [j for j in range(n) if vis[j] == "visible" and np.isfinite(world[j]).all()]
    for o in others:
        if not rest:
            break
        hits = hidden_by_body(centre, world[rest], o.world, o.stature_m, own=False)
        for j, hit in zip(list(rest), hits):
            if hit is not None:
                vis[j], by[j] = "occluded", o.key
        rest = [j for j in rest if vis[j] == "visible"]
    if rest:
        hits = hidden_by_body(centre, world[rest], own_world, stature_m, own=True,
                              names=[LANDMARKS[j] for j in rest])
        for j, hit in zip(rest, hits):
            if hit is not None:
                vis[j], by[j] = "self_occluded", hit
    return vis, by


# ------------------------------------------------------------- confidence


@dataclass(frozen=True)
class LandmarkEvidence:
    """What one person's landmark confidences are made from (canonical order)."""

    #: The body has this landmark (MHR has no head top).
    present: np.ndarray
    #: The 2D model's confidence (0 where it gave none).
    detector: np.ndarray
    #: The body's projection from the 2D landmark, box heights (NaN: not compared).
    error_fraction: np.ndarray
    visibility: list[Visibility]
    occluder: list[str | None]
    #: Approach B: ``seen`` / ``neighbours`` / ``prior``, and spread (m, NaN unknown).
    evidence: list[str] | None = None
    spread_m: np.ndarray | None = None


def factors(ev: LandmarkEvidence, settings: ConfidenceSettings = ConfidenceSettings()) -> dict[str, np.ndarray]:
    """The four factors (each ``(26,)``, 0-1)."""
    det = np.clip(np.nan_to_num(ev.detector, nan=0.0) / settings.detector_full, 0.0, 1.0)
    if ev.evidence is not None:
        det = np.where(np.array([e == "neighbours" for e in ev.evidence]), np.maximum(det, settings.neighbours_floor),
                       det)
    e = np.asarray(ev.error_fraction, np.float64)
    agree = np.where(np.isfinite(e), np.exp(-0.5 * (np.nan_to_num(e) / settings.agreement_sigma) ** 2), 1.0)
    vis = np.array([settings.visibility[v] for v in ev.visibility], np.float64)
    spread = np.ones(len(det))
    if ev.spread_m is not None:
        u = np.asarray(ev.spread_m, np.float64)
        spread = np.where(np.isfinite(u), np.exp(-np.nan_to_num(u) / settings.spread_scale_m), 1.0)
    return {"detector": det, "agreement": agree, "visibility": vis, "spread": spread}


def _reason(name: str, j: int, ev: LandmarkEvidence, f: dict[str, np.ndarray], settings: ConfidenceSettings) -> str:
    vis = ev.visibility[j]
    if vis == "outside":
        return "outside the frame"
    if vis == "occluded":
        return f"hidden behind {ev.occluder[j]}"
    prior = ev.evidence is not None and ev.evidence[j] == "prior"
    weakest = min(("detector", "agreement", "visibility", "spread"), key=lambda k: f[k][j])
    if prior:
        return "not seen in any frame: placed by the priors"
    if weakest == "visibility" and vis == "self_occluded":
        return f"behind the own {ev.occluder[j]}"
    if weakest == "agreement":
        return f"{100 * ev.error_fraction[j]:.0f}% of the height off the 2D landmark"
    if weakest == "spread":
        return f"could be {ev.spread_m[j]:.2f} m elsewhere"
    if ev.evidence is not None and ev.evidence[j] == "neighbours":
        return "seen only in neighbouring frames"
    if ev.detector[j] <= 0:
        return "not found by the 2D model"
    return f"2D model unsure ({ev.detector[j]:.2f})"


def landmark_confidences(ev: LandmarkEvidence, settings: ConfidenceSettings = ConfidenceSettings()
                         ) -> tuple[np.ndarray, list[LandmarkConfidence]]:
    """Per canonical landmark: the confidence (NaN where the body has none)
    and the stored records of those it has."""
    f = factors(ev, settings)
    conf = f["detector"] * f["agreement"] * f["visibility"] * f["spread"]
    conf = np.where(ev.present, conf, np.nan)
    out: list[LandmarkConfidence] = []
    for j, name in enumerate(LANDMARKS):
        if not ev.present[j]:
            continue
        c = float(conf[j])
        lvl = level(c, settings)
        e = ev.error_fraction[j]
        s = None if ev.spread_m is None or not np.isfinite(ev.spread_m[j]) else round(float(ev.spread_m[j]), 3)
        out.append(LandmarkConfidence(
            name=name, confidence=round(c, 3), level=lvl, visibility=ev.visibility[j], occluder=ev.occluder[j],
            detector=round(float(np.nan_to_num(ev.detector[j], nan=0.0)), 3),
            error_fraction=None if not np.isfinite(e) else round(float(e), 4),
            evidence=None if ev.evidence is None else ev.evidence[j], spread_m=s,
            reason=None if lvl == "high" else _reason(name, j, ev, f, settings)))
    return conf, out


def mean_confidence(conf: np.ndarray, names: tuple[str, ...] = LANDMARKS) -> float | None:
    """Mean over ``names`` with a confidence, face points a quarter each."""
    idx = [INDEX[n] for n in names]
    c = np.asarray(conf, np.float64)[idx]
    w = np.array([0.25 if n in _FACE else 1.0 for n in names])
    ok = np.isfinite(c)
    if not ok.any():
        return None
    return float((c[ok] * w[ok]).sum() / w[ok].sum())


# ----------------------------------------------------------------- quality


def _gauss(x: float, sigma: float) -> float:
    return math.exp(-0.5 * (x / sigma) ** 2)


def quality(landmarks: float | None, median_fraction: float | None = None, silhouette_iou: float | None = None,
            ground_offset_m: float | None = None, stature_m: float | None = None,
            stature_prior: tuple[float, float] | None = None, lean_deg: float | None = None,
            depth_sigma_m: float | None = None) -> QualityScore:
    """The person's quality score from what is available (see the module docstring)."""
    comp: dict[str, float] = {}
    if landmarks is not None:
        comp["landmarks"] = landmarks
    if median_fraction is not None:
        comp["fit"] = _gauss(median_fraction, 0.05)
    if silhouette_iou is not None:
        comp["silhouette"] = float(np.clip((silhouette_iou - 0.3) / 0.5, 0.0, 1.0))
    if ground_offset_m is not None:
        comp["ground"] = _gauss(ground_offset_m, 0.5)
    if stature_m is not None and stature_prior is not None:
        mu, sd = stature_prior
        p = _gauss((stature_m - mu) / sd, 2.0)
        if lean_deg is not None:
            p *= _gauss(max(0.0, lean_deg - 20.0), 15.0)
        comp["plausibility"] = p
    if depth_sigma_m is not None:
        comp["placement"] = _gauss(depth_sigma_m, 0.5)
    comp = {k: round(float(v), 3) for k, v in comp.items()}
    if not comp:
        return QualityScore(score=0.0, grade="poor", components={}, weakest=None)
    total = sum(QUALITY_WEIGHTS[k] for k in comp)
    score = sum(QUALITY_WEIGHTS[k] * v for k, v in comp.items()) / total
    # What costs most: the weight times the shortfall.
    weakest = max(comp, key=lambda k: QUALITY_WEIGHTS[k] * (1 - comp[k]))
    grade = "good" if score >= 0.7 else "fair" if score >= 0.45 else "poor"
    return QualityScore(score=round(score, 3), grade=grade, components=comp,
                        weakest=weakest if comp[weakest] < 1 else None)

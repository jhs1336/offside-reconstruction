"""Match unnamed image lines to the pitch template by geometry alone.

Finding lines does not say which marking each one is: two parallel lines
might be the halfway line and a penalty-area edge, or the two sides of the
goal area. This module decides it from the pitch's own geometry, without
the semantic network's names:

1. **Parallelism** (``lines``). The lines fall into two vanishing-point
   families: along the pitch (touchlines, the long sides of the areas) and
   across it (goal lines, the areas' fronts, the halfway line). Which family
   is which is tried both ways.
2. **Known pitch dimensions.** Parallel lines' spacings are fixed by the
   Laws of the Game: 5.5 m and 16.5 m from the goal line, 9.16 m and 20.16 m
   either side of the centre line of the pitch, and so on. Lines through one
   vanishing point ``V`` cut any other line through the *other* vanishing
   point ``U``; along that transversal, a 1D projective coordinate that sends
   ``U`` to infinity is an *affine* function of the lines' pitch positions,
   ``s = alpha x + beta``. So spacing ratios can be compared directly with
   the template's (:func:`match_family`), for every injective, ordered
   assignment of the observed lines to template lines, both ways round.
   The pitch length and width enter linearly and are fitted when enough
   lines constrain them.
3. **Relative line lengths.** With both families matched, every point has
   pitch coordinates, so each line's visible extent is known in metres. It
   must fit within its template line: a 40 m line cannot be a goal-area
   side, and a line that crosses the whole frame is a touchline, a goal line
   or the halfway line.
4. **Intersections.** Where a line visibly ends on another (an L or T
   junction in the frame), the template lines must meet there too.
5. **Symmetry.** Each match has a twin with the pitch turned end for end,
   which fits equally well (``symmetry``). The mirror image of a match puts
   the camera under the pitch and is rejected (step 6). Twins are kept;
   the caller chooses with whatever can tell them apart.
6. **Camera plausibility.** The homography must be one a real camera above
   the pitch makes (``hybrid_calibration.verify.camera_check``).
7. **Goal locations.** Where goal posts are found (the semantic network's
   goal frames, positions only, not names), their feet must lie on a goal
   line, 7.32 m apart about its centre.
8. **Previously identified landmarks.** A user's clicked landmarks, and the
   camera position from other frames of the same camera, must agree.

Survivors are scored on the classical evidence with no names at all: how
many line pixels lie on the projected template, less how much of the
template falls on visible grass with no line under it
(:func:`support_score`). The best few are returned as homographies.

Pixel values are at 960 px wide and scale with the frame width.
"""

from __future__ import annotations

import itertools
from dataclasses import dataclass, field
from functools import lru_cache

import cv2
import numpy as np
from scipy.spatial import cKDTree

from ..hybrid_calibration.evidence import REFERENCE_WIDTH, Evidence
from ..hybrid_calibration.fit import FitSettings
from ..hybrid_calibration.template import primitives, project
from ..hybrid_calibration.verify import camera_check
from ..models import PitchDimensions
from ..pitch_model import DEFAULT_PITCH, landmark_map
from .lines import ImageLine, families, merge_lines
from .symmetry import turned, turned_homography

#: Observed lines used per family (the strongest).
MAX_FAMILY_LINES = 6
#: Spacing tolerance: a line may lie this far from its template position, in
#: pixels along the transversal (scaled by the local stretch of ``s``).
SPACING_TOL_PX = 4.0
#: How far a line's visible extent may run past its template line's ends
#: (m), and past the pitch.
EXTENT_MARGIN_M = 3.0
#: A line ending within this of another line (px), and this far inside the
#: frame, is a junction.
JUNCTION_PX = 6.0
FRAME_MARGIN_PX = 12.0
#: Plausible cameras: height (m) and axis-angle error (deg).
MIN_HEIGHT_M, MAX_HEIGHT_M = 2.0, 80.0
MAX_AXIS_ANGLE_DEG = 20.0
#: Vanishing-point families looked for (spurious ones come from
#: advertising boards and the like, and fail the checks).
FAMILIES = 4
#: Candidates turned into homographies, survivors scored on the evidence
#: (on at most ``SCORE_POINTS`` evidence points), and hypotheses returned.
BUILT = 120
SCORED = 24
SCORE_POINTS = 900
RETURNED = 4
NAME_FREE = FitSettings(semantic_threshold=0.0, mirror_names=False)


@dataclass(frozen=True)
class Slot:
    """A template line of one family: its position ``a + b * size`` (``size``
    is the length for lines across the pitch, the width for lines along it)
    and its extent along its own direction, as ``(lo, hi)`` positions of
    the same form in the other coordinate."""

    names: tuple[str, ...]
    a: float
    b: float
    #: Extents as ((a_lo, b_lo), (a_hi, b_hi)) in the other coordinate,
    #: one per alternative (left or right end, for the areas' sides).
    extents: tuple[tuple[tuple[float, float], tuple[float, float]], ...]

    def position(self, size: float) -> float:
        return self.a + self.b * size


def slots(dims: PitchDimensions = DEFAULT_PITCH) -> tuple[tuple[Slot, ...], tuple[Slot, ...]]:
    """Template lines across the pitch (positions in ``x``, extents in ``z``)
    and along it (positions in ``z``, extents in ``x``), in pitch order."""
    hp, hg = dims.penalty_area_width / 2, dims.goal_area_width / 2
    pd, gd = dims.penalty_area_depth, dims.goal_area_depth
    full_z = (((0.0, 0.0), (0.0, 1.0)),)
    full_x = (((0.0, 0.0), (0.0, 1.0)),)
    pa_z = (((-hp, 0.5), (hp, 0.5)),)
    ga_z = (((-hg, 0.5), (hg, 0.5)),)
    across = (
        Slot(("goal_line_left",), 0.0, 0.0, full_z),
        Slot(("goal_area_left_front",), gd, 0.0, ga_z),
        Slot(("penalty_area_left_front",), pd, 0.0, pa_z),
        Slot(("halfway_line",), 0.0, 0.5, full_z),
        Slot(("penalty_area_right_front",), -pd, 1.0, pa_z),
        Slot(("goal_area_right_front",), -gd, 1.0, ga_z),
        Slot(("goal_line_right",), 0.0, 1.0, full_z),
    )
    area = lambda depth: (((0.0, 0.0), (depth, 0.0)), ((-depth, 1.0), (0.0, 1.0)))  # noqa: E731
    along = (
        Slot(("touchline_top",), 0.0, 0.0, full_x),
        Slot(("penalty_area_left_top", "penalty_area_right_top"), -hp, 0.5, area(pd)),
        Slot(("goal_area_left_top", "goal_area_right_top"), -hg, 0.5, area(gd)),
        Slot(("goal_area_left_bottom", "goal_area_right_bottom"), hg, 0.5, area(gd)),
        Slot(("penalty_area_left_bottom", "penalty_area_right_bottom"), hp, 0.5, area(pd)),
        Slot(("touchline_bottom",), 0.0, 1.0, full_x),
    )
    return across, along


# --- 1D affine coordinates ------------------------------------------------------


@dataclass(frozen=True)
class Axis:
    """A 1D coordinate on the image, affine in one pitch coordinate: points
    are carried along lines through ``carrier`` (the other family's
    vanishing point) onto a transversal through ``infinity`` (this
    coordinate's own vanishing point, which goes to infinity) and the image
    centre."""

    centre: np.ndarray
    direction: np.ndarray
    #: 1 / (distance from the centre to ``infinity`` along the transversal),
    #: 0 when it is at infinity.
    w: float
    carrier: np.ndarray

    @property
    def transversal(self) -> np.ndarray:
        return np.cross([*self.centre, 1.0], [*(self.centre + self.direction), 1.0])

    def of_points(self, points: np.ndarray) -> np.ndarray:
        """Coordinate of image points ``(n, 2)``: ``nan`` where undefined
        (beyond the vanishing point, which is behind the horizon)."""
        points = np.asarray(points, dtype=np.float64).reshape(-1, 2)
        through = np.cross(np.column_stack([points, np.ones(len(points))]), self.carrier)
        q = np.cross(through, self.transversal)
        with np.errstate(invalid="ignore", divide="ignore"):
            t = ((q[:, :2] / q[:, 2:3]) - self.centre) @ self.direction
            denom = 1.0 - t * self.w
            out = t / denom
        return np.where((np.abs(q[:, 2]) > 1e-12) & (denom > 1e-9), out, np.nan)

    def stretch(self, s: np.ndarray) -> np.ndarray:
        """``ds/dt`` at coordinates ``s``: pixels to ``s`` units."""
        t = s / (1.0 + s * self.w)
        return 1.0 / (1.0 - t * self.w) ** 2

    def point(self, s: float) -> np.ndarray:
        """The transversal's point with coordinate ``s``."""
        t = s / (1.0 + s * self.w)
        return self.centre + t * self.direction


def axis(infinity: np.ndarray, carrier: np.ndarray, width: int, height: int) -> Axis:
    c = np.array([width / 2, height / 2])
    v = np.asarray(infinity, dtype=np.float64)
    if abs(v[2]) > 1e-9 * max(float(np.hypot(v[0], v[1])), 1e-12):
        d = v[:2] / v[2] - c
        dist = float(np.hypot(*d))
        if dist < 1e-6:
            d, w = np.array([1.0, 0.0]), 0.0
        else:
            d, w = d / dist, 1.0 / dist
    else:
        d = v[:2] / max(float(np.hypot(v[0], v[1])), 1e-12)
        w = 0.0
    return Axis(c, d, w, np.asarray(carrier, dtype=np.float64))


# --- matching one family ---------------------------------------------------------


@dataclass(frozen=True)
class FamilyMatch:
    #: Slot index per observed line (-1 when the line is left out).
    slot: tuple[int, ...]
    alpha: float
    beta: float
    #: Pitch length (across family) or width (along family) used.
    size: float
    rms: float

    @property
    def matched(self) -> int:
        return sum(i >= 0 for i in self.slot)


def _ordered_assignments(k: int, m: int) -> np.ndarray:
    """``(c, m)``: every increasing choice of ``m`` of ``k`` slots, and every
    decreasing one (the family seen the other way round)."""
    inc = np.array(list(itertools.combinations(range(k), m)), dtype=np.int64).reshape(-1, m)
    return np.vstack([inc, inc[:, ::-1]])


def match_family(s: np.ndarray, tol: np.ndarray, family_slots: tuple[Slot, ...], size0: float,
                 size_range: tuple[float, float]) -> list[FamilyMatch]:
    """Every ordered assignment of the observed coordinates ``s`` to slots
    whose spacing fits within ``tol``, with at least two lines matched;
    those with the most lines and with one fewer are kept. The size is
    fitted when four or more lines are matched and they constrain it;
    otherwise ``size0`` is used. Vectorised over slot assignments."""
    n = len(s)
    order = np.argsort(s)
    out: list[FamilyMatch] = []
    k = len(family_slots)
    slot_a = np.array([sl.a for sl in family_slots])
    slot_b = np.array([sl.b for sl in family_slots])
    best = 0
    for m in range(min(n, k), 1, -1):
        if best and m < best - 1:
            break
        assignments = _ordered_assignments(k, m)        # (c, m)
        sign = np.where(np.arange(len(assignments)) < len(assignments) // 2, 1.0, -1.0)
        a, b = slot_a[assignments], slot_b[assignments]  # (c, m)
        for obs in itertools.combinations(order, m):
            obs = list(obs)  # ascending s
            so, to = s[obs], tol[obs]
            x = a + b * size0
            xm = x.mean(axis=1, keepdims=True)
            var = ((x - xm) ** 2).sum(axis=1)
            with np.errstate(invalid="ignore", divide="ignore"):
                alpha = ((x - xm) * (so - so.mean())).sum(axis=1) / var
            beta = so.mean() - alpha * xm[:, 0]
            size = np.full(len(assignments), size0)
            if m >= 4:
                # Free size: s = alpha a + gamma b + beta, by normal equations.
                design = np.stack([a, b, np.ones_like(a)], axis=2)           # (c, m, 3)
                ata = np.einsum("cmi,cmj->cij", design, design)
                atb = np.einsum("cmi,m->ci", design, so)
                ok = np.abs(np.linalg.det(ata)) > 1e-9
                if ok.any():
                    coef = np.linalg.solve(ata[ok], atb[ok][..., None])[..., 0]
                    fa, fg, fb = coef[:, 0], coef[:, 1], coef[:, 2]
                    with np.errstate(invalid="ignore", divide="ignore"):
                        fs = fg / fa
                    good = np.isfinite(fs) & (fs >= size_range[0]) & (fs <= size_range[1])
                    idx = np.nonzero(ok)[0][good]
                    alpha[idx], beta[idx], size[idx] = fa[good], fb[good], fs[good]
            r = alpha[:, None] * (a + b * size[:, None]) + beta[:, None] - so[None, :]
            fits = np.isfinite(alpha) & (alpha * sign > 0) & np.all(np.abs(r) <= to[None, :], axis=1)
            for c in np.nonzero(fits)[0]:
                slot = [-1] * n
                for o, i in zip(obs, assignments[c]):
                    slot[o] = int(i)
                out.append(FamilyMatch(tuple(slot), float(alpha[c]), float(beta[c]), float(size[c]),
                                       float(np.sqrt(np.mean((r[c] / to) ** 2)))))
        if out:
            best = max(best, max(f.matched for f in out))
    return [f for f in out if f.matched >= best - 1]


# --- combining the families --------------------------------------------------------


@dataclass
class Hypothesis:
    homography: np.ndarray
    #: Template line name per observed line, for both families.
    names: dict[int, str]
    lines: list[ImageLine]
    dimensions: PitchDimensions
    matched: int
    junctions: int
    score: float = 0.0
    camera_height_m: float = 0.0
    details: dict = field(default_factory=dict)


def homography_from(ax: Axis, az: Axis, mx: FamilyMatch, mz: FamilyMatch) -> np.ndarray | None:
    """Pitch-to-image homography of a pair of family matches: the pitch
    point ``(x, z)`` is where the image of ``x = const`` (through ``V_z``)
    meets the image of ``z = const`` (through ``V_x``)."""

    def image(x: float, z: float) -> np.ndarray | None:
        qx = ax.point(mx.alpha * x + mx.beta)
        qz = az.point(mz.alpha * z + mz.beta)
        lx = np.cross([*qx, 1.0], ax.carrier)   # the line x = const passes through V_z
        lz = np.cross([*qz, 1.0], az.carrier)   # the line z = const passes through V_x
        p = np.cross(lx, lz)
        return None if abs(p[2]) < 1e-12 else p[:2] / p[2]

    length, width = mx.size, mz.size
    corners = [(0.0, 0.0), (length, 0.0), (length, width), (0.0, width)]
    pts = [image(x, z) for x, z in corners]
    if any(p is None for p in pts):
        return None
    h = cv2.getPerspectiveTransform(np.float32(corners), np.float32(pts))
    if not np.all(np.isfinite(h)):
        return None
    h = np.asarray(h, dtype=np.float64)
    # Sign so the pitch centre is in front (positive depth).
    if h[2] @ np.array([length / 2, width / 2, 1.0]) < 0:
        h = -h
    return h


def _junction_tables(across: tuple[Slot, ...], along: tuple[Slot, ...], dims: PitchDimensions = DEFAULT_PITCH
                     ) -> tuple[np.ndarray, np.ndarray]:
    """``A[i, j]``: +1 when across slot ``i`` ends on along slot ``j`` in the
    template, else -1; ``B[j, i]``: the same for along slot ``j`` ending on
    across slot ``i``. (The topology does not depend on the pitch size.)"""
    a = -np.ones((len(across), len(along)))
    b = -np.ones((len(along), len(across)))
    for i, sa in enumerate(across):
        ends = [lo + hi * dims.width for (lo, hi) in sa.extents[0]]
        for j, sz in enumerate(along):
            if min(abs(sz.position(dims.width) - e) for e in ends) < 1.0:
                a[i, j] = 1.0
    for j, sz in enumerate(along):
        ends = [lo + hi * dims.length for ext in sz.extents for (lo, hi) in ext]
        for i, sa in enumerate(across):
            if min(abs(sa.position(dims.length) - e) for e in ends) < 1.0:
                b[j, i] = 1.0
    return a, b


def _pair_checks(mxs: list[FamilyMatch], mzs: list[FamilyMatch], ends_a_z: np.ndarray, ends_z_x: np.ndarray,
                 junctions: list[tuple[int, int, int]], na: int, across: tuple[Slot, ...], along: tuple[Slot, ...]
                 ) -> tuple[np.ndarray, np.ndarray]:
    """For every pair of an across match and an along match: whether every
    matched line's visible extent fits its template line (``(Mx, Mz)``
    bool), and the junction agreement (``(Mx, Mz)`` int, see
    :func:`_junction_tables`)."""
    mx_slot = np.array([m.slot for m in mxs])          # (Mx, na)
    mz_slot = np.array([m.slot for m in mzs])          # (Mz, nz)
    ax_, bx_ = np.array([m.alpha for m in mxs]), np.array([m.beta for m in mxs])
    az_, bz_ = np.array([m.alpha for m in mzs]), np.array([m.beta for m in mzs])
    size_x, size_z = np.array([m.size for m in mxs]), np.array([m.size for m in mzs])
    ext_z, ext_x = _extent_table(across), _extent_table(along)
    ok = np.ones((len(mxs), len(mzs)), dtype=bool)
    with np.errstate(invalid="ignore"):
        # Across lines' z extents under each along match: (Mz, na).
        zz = (ends_a_z[None, :, :] - bz_[:, None, None]) / az_[:, None, None]
        z_lo, z_hi = np.nanmin(np.where(np.isnan(zz), np.inf, zz), axis=2), np.nanmax(
            np.where(np.isnan(zz), -np.inf, zz), axis=2)
        for i in range(mx_slot.shape[1]):
            si = mx_slot[:, i]
            e = ext_z[np.maximum(si, 0)]                                    # (Mx, 2, 4)
            lo_t = e[:, None, :, 0] + e[:, None, :, 1] * size_z[None, :, None] - EXTENT_MARGIN_M  # (Mx, Mz, 2)
            hi_t = e[:, None, :, 2] + e[:, None, :, 3] * size_z[None, :, None] + EXTENT_MARGIN_M
            fits = np.any((z_lo[None, :, i, None] >= lo_t) & (z_hi[None, :, i, None] <= hi_t), axis=2)
            ok &= (si < 0)[:, None] | fits
        # Along lines' x extents under each across match: (Mx, nz).
        xx = (ends_z_x[None, :, :] - bx_[:, None, None]) / ax_[:, None, None]
        x_lo, x_hi = np.nanmin(np.where(np.isnan(xx), np.inf, xx), axis=2), np.nanmax(
            np.where(np.isnan(xx), -np.inf, xx), axis=2)
        for j in range(mz_slot.shape[1]):
            sj = mz_slot[:, j]
            e = ext_x[np.maximum(sj, 0)]                                    # (Mz, 2, 4)
            lo_t = e[None, :, :, 0] + e[None, :, :, 1] * size_x[:, None, None] - EXTENT_MARGIN_M  # (Mx, Mz, 2)
            hi_t = e[None, :, :, 2] + e[None, :, :, 3] * size_x[:, None, None] + EXTENT_MARGIN_M
            fits = np.any((x_lo[:, None, j, None] >= lo_t) & (x_hi[:, None, j, None] <= hi_t), axis=2)
            ok &= (sj < 0)[None, :] | fits
    table_a, table_b = _junction_tables(across, along)
    agree = np.zeros((len(mxs), len(mzs)), dtype=np.int64)
    for i, _, j in junctions:
        if (i < na) == (j < na):
            continue
        if i < na:
            si, sj = mx_slot[:, i][:, None], mz_slot[:, j - na][None, :]
            val = table_a[np.maximum(si, 0), np.maximum(sj, 0)]
        else:
            si, sj = mz_slot[:, i - na][None, :], mx_slot[:, j][:, None]
            val = table_b[np.maximum(si, 0), np.maximum(sj, 0)]
        agree += np.where((si >= 0) & (sj >= 0), val, 0).astype(np.int64)
    return ok, agree


def _extent_table(family_slots: tuple[Slot, ...]) -> np.ndarray:
    """``(slots, 2, 4)``: each slot's (up to two) extents as ``a_lo, b_lo,
    a_hi, b_hi``; a missing second alternative repeats the first."""
    out = np.zeros((len(family_slots), 2, 4))
    for k, slot in enumerate(family_slots):
        alts = list(slot.extents) + list(slot.extents[:1]) * (2 - len(slot.extents))
        for a, ((al, bl), (ah, bh)) in enumerate(alts[:2]):
            out[k, a] = (al, bl, ah, bh)
    return out


def _template_samples(dims: PitchDimensions) -> tuple[np.ndarray, np.ndarray]:
    """Points every 0.25 m along every ground marking, and which marking
    each belongs to, for the pitch size rounded to 0.5 m (they only score)."""
    return _samples_for(round(dims.length * 2) / 2, round(dims.width * 2) / 2)


@lru_cache(maxsize=64)
def _samples_for(length: float, width: float) -> tuple[np.ndarray, np.ndarray]:
    dims = DEFAULT_PITCH.model_copy(update={"length": length, "width": width})
    pts, idx = [], []
    for k, prim in enumerate(primitives(dims).values()):
        sm = prim.samples(0.25)
        pts.append(sm)
        idx.append(np.full(len(sm), k))
    return np.vstack(pts), np.concatenate(idx)


def support_score(h: np.ndarray, ev: Evidence, field_mask: np.ndarray | None, dims: PitchDimensions,
                  width: int, height: int, tree: cKDTree | None = None) -> tuple[float, int, float]:
    """Evidence points on the projected template (no names, no
    directions), less the length of template that falls on visible grass
    with no line pixel near it. Returns ``(score, supported points,
    unsupported length in units of 6 px)``."""
    scale = width / REFERENCE_WIDTH
    step = 6.0 * scale
    pts, idx = _template_samples(dims)
    img, front = project(h, pts)
    inside = front & np.all(np.isfinite(img), axis=1)
    inside &= (img[:, 0] >= 0) & (img[:, 0] < width) & (img[:, 1] >= 0) & (img[:, 1] < height)
    if inside.sum() < 2 or not len(ev):
        return 0.0, 0, 0.0
    # Image length each sample stands for: the gap to the next one on the
    # same marking, capped so markings leaving the frame do not count twice.
    gap = np.hypot(*np.diff(img, axis=0).T)
    same = (idx[1:] == idx[:-1]) & inside[1:] & inside[:-1]
    weight = np.zeros(len(img))
    weight[:-1] = np.where(same, np.minimum(gap, 3 * step), 0.0) / step
    visible = inside.copy()
    if field_mask is not None:
        q = img[inside]
        fy = np.clip((q[:, 1] * field_mask.shape[0] / height).astype(int), 0, field_mask.shape[0] - 1)
        fx = np.clip((q[:, 0] * field_mask.shape[1] / width).astype(int), 0, field_mask.shape[1] - 1)
        visible[np.nonzero(inside)[0]] = field_mask[fy, fx]
    template_tree = cKDTree(img[inside])
    d_ev, _ = template_tree.query(ev.points, distance_upper_bound=3.0 * scale)
    supported = int(np.isfinite(d_ev).sum())
    tree = tree if tree is not None else cKDTree(ev.points)
    d_t, _ = tree.query(img[visible], distance_upper_bound=4.0 * scale)
    missing = float(weight[visible][~np.isfinite(d_t)].sum())
    # Line pixels are merged on a 3 px grid, so 6 px of missing line stands
    # for about two missing points.
    return supported - 2.0 * missing, supported, missing


@dataclass(frozen=True)
class Anchors:
    """Cues beyond the lines (steps 7 and 8 of the module docs)."""

    #: Image positions of goal-post feet (any end, any post).
    post_feet: tuple[tuple[float, float], ...] = ()
    #: Landmarks a user clicked: (landmark ID, u, v).
    clicks: tuple[tuple[str, float, float], ...] = ()
    #: Camera position from other frames (x, z, height as ``camera_check``
    #: reports it) and its tolerance (m).
    camera_xz_height: tuple[float, float, float] | None = None
    camera_tolerance_m: float = 15.0


def _anchor_penalty(h: np.ndarray, dims: PitchDimensions, anchors: Anchors, width: int,
                    camera: tuple[float, float, float]) -> float:
    """Score penalty (in evidence points) for disagreeing with the anchors."""
    scale = width / REFERENCE_WIDTH
    penalty = 0.0
    lm = landmark_map(dims)
    if anchors.post_feet:
        posts = [lm[f"{s}_goal_post_{p}"] for s in ("left", "right") for p in ("top", "bottom")]
        img, front = project(h, np.array([(q.x, q.z) for q in posts]))
        img = img[front]
        for u, v in anchors.post_feet:
            d = float(np.min(np.hypot(img[:, 0] - u, img[:, 1] - v))) if len(img) else np.inf
            penalty += 0.0 if d <= 10 * scale else 40.0
    for landmark_id, u, v in anchors.clicks:
        if landmark_id not in lm:
            continue
        img, front = project(h, np.array([(lm[landmark_id].x, lm[landmark_id].z)]))
        d = float(np.hypot(img[0, 0] - u, img[0, 1] - v)) if front[0] else np.inf
        penalty += 0.0 if d <= 10 * scale else 200.0
    if anchors.camera_xz_height is not None:
        d = float(np.linalg.norm(np.array(camera) - np.array(anchors.camera_xz_height)))
        penalty += 0.0 if d <= anchors.camera_tolerance_m else 100.0
    return penalty


def _junctions(lines: list[ImageLine], width: int, height: int) -> list[tuple[int, int, int]]:
    """``(i, end, j)``: line ``i``'s end (0 = ``a``, 1 = ``b``) lies on line
    ``j``, inside the frame."""
    scale = width / REFERENCE_WIDTH
    out = []
    for i, li in enumerate(lines):
        for end, p in enumerate((li.a, li.b)):
            if not (FRAME_MARGIN_PX * scale < p[0] < width - FRAME_MARGIN_PX * scale
                    and FRAME_MARGIN_PX * scale < p[1] < height - FRAME_MARGIN_PX * scale):
                continue
            for j, lj in enumerate(lines):
                if j == i:
                    continue
                d = abs(float(lj.homogeneous @ [*p, 1.0]))
                along = float((p - lj.a) @ lj.direction)
                if d <= JUNCTION_PX * scale and -JUNCTION_PX * scale <= along <= lj.length + JUNCTION_PX * scale:
                    out.append((i, end, j))
    return out


def match_lines(lines: list[ImageLine], width: int, height: int, ev: Evidence,
                field_mask: np.ndarray | None = None, dims: PitchDimensions = DEFAULT_PITCH,
                anchors: Anchors = Anchors()) -> list[Hypothesis]:
    """Named homography hypotheses for unnamed image lines, best first."""
    fams = families(lines, count=FAMILIES)
    if len(fams) < 2:
        return []
    across_slots, along_slots = slots(dims)
    scale = width / REFERENCE_WIDTH
    candidates = []
    pairs = [(fa, fz) for fa in fams for fz in fams if fa is not fz]
    for f_across, f_along in pairs:
        la = sorted(f_across.lines, key=lambda ln: -ln.support)[:MAX_FAMILY_LINES]
        lz = sorted(f_along.lines, key=lambda ln: -ln.support)[:MAX_FAMILY_LINES]
        # Lines across the pitch (x = const) meet at V_z, lines along it at V_x.
        vz, vx = f_across.vanishing_point, f_along.vanishing_point
        ax = axis(vx, vz, width, height)   # x: carried along lines through V_z onto a line through V_x
        az = axis(vz, vx, width, height)   # z: carried along lines through V_x onto a line through V_z
        sx = ax.of_points(np.array([ln.midpoint for ln in la]))
        sz = az.of_points(np.array([ln.midpoint for ln in lz]))
        if np.isnan(sx).any() or np.isnan(sz).any():
            keep_a, keep_z = ~np.isnan(sx), ~np.isnan(sz)
            la, sx = [ln for ln, k in zip(la, keep_a) if k], sx[keep_a]
            lz, sz = [ln for ln, k in zip(lz, keep_z) if k], sz[keep_z]
        if len(la) < 2 or len(lz) < 2:
            continue
        tol_x = SPACING_TOL_PX * scale * ax.stretch(sx)
        tol_z = SPACING_TOL_PX * scale * az.stretch(sz)
        mxs = match_family(sx, tol_x, across_slots, dims.length, (90.0, 120.0))
        mzs = match_family(sz, tol_z, along_slots, dims.width, (45.0, 90.0))
        if not mxs or not mzs:
            continue
        # Extents: each across line's ends in z, each along line's ends in x.
        ends_a_z = np.array([az.of_points(np.array([ln.a, ln.b])) for ln in la])  # (na, 2)
        ends_z_x = np.array([ax.of_points(np.array([ln.a, ln.b])) for ln in lz])  # (nz, 2)
        junctions = _junctions(la + lz, width, height)
        context = (ax, az, la, lz, ends_z_x)
        ok, agree = _pair_checks(mxs, mzs, ends_a_z, ends_z_x, junctions, len(la), across_slots, along_slots)
        ix, iz = np.nonzero(ok)
        for a_, b_ in zip(ix, iz):
            mx, mz = mxs[a_], mzs[b_]
            g = int(agree[a_, b_])
            candidates.append((mx.matched + mz.matched + g, -(mx.rms + mz.rms), g, mx, mz, context))
    # Most lines matched and junctions agreeing first, then the closest spacing.
    candidates.sort(key=lambda c: (c[0], c[1]), reverse=True)
    results: list[Hypothesis] = []
    for _, _, agree, mx, mz, (ax, az, la, lz, ends_z_x) in candidates[:BUILT]:
        h = homography_from(ax, az, mx, mz)
        if h is None:
            continue
        cam = camera_check(h, width, height)
        if cam is None or not (MIN_HEIGHT_M <= cam.position_m[2] <= MAX_HEIGHT_M):
            continue
        if cam.axis_angle_error_deg > MAX_AXIS_ANGLE_DEG:
            continue
        d = dims.model_copy(update={"length": mx.size, "width": mz.size})
        names = {}
        for i, slot_i in enumerate(mx.slot):
            if slot_i >= 0:
                names[i] = across_slots[slot_i].names[0]
        for j, slot_j in enumerate(mz.slot):
            if slot_j >= 0:
                side = 0 if np.nanmean(ends_z_x[j] - mx.beta) / mx.alpha < mx.size / 2 else -1
                names[len(la) + j] = along_slots[slot_j].names[side]
        position = cam.position_m
        if position[1] < d.width / 2:
            # Twins turned end for end fit equally well. By convention the
            # camera is on the bottom touchline's side, as main broadcast
            # cameras are; the caller may choose otherwise (``symmetry``).
            h = turned_homography(h, d)
            names = {k: turned(v) for k, v in names.items()}
            position = (d.length - position[0], d.width - position[1], position[2])
        results.append(Hypothesis(h, names, la + lz, d, mx.matched + mz.matched, agree,
                                  camera_height_m=position[2],
                                  details={"camera": position, "axis_angle": cam.axis_angle_error_deg}))
        if len(results) >= SCORED:
            break
    if not results:
        return []
    sample = ev
    if len(ev) > SCORE_POINTS:
        pick = np.random.default_rng(0).choice(len(ev), SCORE_POINTS, replace=False)
        sample = ev.subset(np.sort(pick))
    tree = cKDTree(ev.points) if len(ev) else None
    for hyp in results:
        score, supported, missing = support_score(hyp.homography, sample, field_mask, hyp.dimensions, width, height,
                                                  tree)
        score -= _anchor_penalty(hyp.homography, hyp.dimensions, anchors, width, hyp.details["camera"])
        hyp.score = score
        hyp.details.update({"supported": supported, "missing": missing})
    results.sort(key=lambda r: -r.score)
    return results


def hypotheses(segments: np.ndarray, width: int, height: int, ev: Evidence, field_mask: np.ndarray | None = None,
               dims: PitchDimensions = DEFAULT_PITCH, anchors: Anchors = Anchors(),
               count: int = RETURNED) -> list[Hypothesis]:
    """The best ``count`` distinct hypotheses for classical segments
    ``(n, 4)`` (source pixels)."""
    found = match_lines(merge_lines(segments, width), width, height, ev, field_mask, dims, anchors)
    out: list[Hypothesis] = []
    for hyp in found:
        if any(_same(hyp.homography, o.homography, width) for o in out):
            continue
        out.append(hyp)
        if len(out) >= count:
            break
    return out


def _same(h1: np.ndarray, h2: np.ndarray, width: int, tol_px: float = 4.0) -> bool:
    pitch = np.array([[52.5, 34.0], [20.0, 20.0], [85.0, 50.0], [10.0, 60.0]])
    a, fa = project(h1, pitch)
    b, fb = project(h2, pitch)
    return bool(np.all(fa == fb) and np.all(np.hypot(*(a - b).T)[fa] <= tol_px * width / REFERENCE_WIDTH))


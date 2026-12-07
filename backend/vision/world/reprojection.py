"""Reprojection validation: the world scene drawn back into the frame it was
built from, and compared with what the frame shows.

Every object of the world scene is projected through the recording camera
(``Camera.project``: the calibration's pose, focal length and lens), exactly
where it ended up after the scene placed it (alignment, height corrections),
and compared with the frame's own evidence:

- **a person with a body**: each joint (head, shoulders, elbows, wrists,
  hips, knees, ankles, feet) against the 2D landmark of the same name, in
  pixels and as a share of the person's height in the frame (the detection
  box); per body region; the mesh's extent against the detection box; the
  mesh's silhouette against the detector's mask (people nearer the camera
  left out); the reconstruction's own scores when it was fitted, so the
  scene's placement can be told from the fit; and, where the person was
  hand-labelled (``pose.labels``), the joints against those labels;
- **a person with no body**: their ground position (feet on the pitch, or
  in the air at their track's height) against the feet the frame shows;
- **the ball**: its centre against its detection, and its apparent size at
  its 3D position against the detection's size, which checks its depth
  along its ray (its centre is on its ray by construction).

The disagreement of a body is split in three (``ReprojectionFit``): a shift
of the whole figure (where it stands, or its height above the pitch), a
difference in size (its depth along the rays, or its stature), and what is
left (the pose). Each says a different part of the reconstruction is wrong.

What it shows and what it does not: a body that cannot redraw the player is
wrong somewhere; one that can is consistent with the frame, not proven
right, since bodies at other depths or in other poses can draw the same
figure. And the 2D landmarks are a model's: the reconstructions were fitted
to (or prompted with) them, so agreeing with them is partly by
construction. The box, the mask and the hand labels are evidence the fits
did not use as targets.

Thresholds (starting points, from docs/experiments/pose-2d.md): RTMPose-l
puts about 80% of seen landmarks within 5% of the person's height of the
hand labels on these frames and about 95% within 10%. So a joint within
``AGREE_FRACTION`` agrees as well as the 2D landmark can tell; one beyond
``FAR_FRACTION`` is further off than the 2D model's error explains in most
cases.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from backend.vision.calibration.camera_model.camera import Camera
from backend.vision.pose.landmarks import GROUPS, INDEX, LANDMARKS
from backend.vision.reconstruction.scoring import silhouette, silhouette_iou

from .models import (
    BALL_RADIUS_M,
    BallReprojection,
    BoxReprojection,
    GroupReprojection,
    LabelReprojection,
    PersonReprojection,
    PointReprojection,
    PointStatus,
    ReprojectionFit,
    ReprojectionThresholds,
    ReprojectionVerdict,
    SceneReprojection,
    WorldObject,
    WorldScene,
)

#: A joint this close to its 2D landmark (share of the person's height)
#: agrees as well as the landmark can tell; further than ``FAR_FRACTION``
#: is more than the 2D model's error explains (module docstring).
AGREE_FRACTION = 0.05
FAR_FRACTION = 0.10
#: 2D landmarks below this confidence are drawn but not compared: the
#: reconstructions' own scoring uses the same (``PromptSettings``), so the
#: fit-time and scene numbers compare like with like.
MIN_CONFIDENCE = 0.5
#: Fewer compared points than this: ``unchecked``.
MIN_POINTS = 4
#: Share of compared joints beyond ``FAR_FRACTION``: at most
#: ``CONSISTENT_FAR_SHARE`` for ``consistent``, over
#: ``INCONSISTENT_FAR_SHARE`` is ``inconsistent``.
CONSISTENT_FAR_SHARE = 0.15
INCONSISTENT_FAR_SHARE = 0.40
#: The ball's detected size against its size at its 3D position: the
#: detector's size has a log spread of about 0.1 about the truth
#: (docs/experiments/world-objects.md), so within ``exp(±0.2)`` (2 sigma)
#: agrees and beyond ``exp(±0.3)`` (3 sigma) the depth is wrong.
BALL_LOG_RATIO = 0.2
BALL_FAR_LOG_RATIO = 0.3
#: The ball's centre is put on its own ray: further than this (px) from
#: its detection is a fault in the scene, not a measurement.
BALL_CENTRE_PX = 1.0
#: Silhouette overlap under this is reported (a reason, not a verdict:
#: masks spill and miss limbs).
LOW_IOU = 0.5
#: A person whose box another, nearer person's box covers this much of is
#: partly hidden: their box and mask show only what is seen.
OCCLUDED_SHARE = 0.15

GROUP_OF = {name: group for group, names in GROUPS.items() for name in names}

_RANK: dict[PointStatus, int] = {"agrees": 0, "off": 1, "far": 2}


@dataclass(frozen=True)
class Observed:
    """What the frame shows of one person."""

    #: The detection's box ``x0, y0, x1, y1`` (``None``: added by hand).
    box: tuple[float, float, float, float] | None = None
    #: Canonical 2D landmarks ``(26, 3)``: ``u, v, confidence`` (NaN missing).
    landmarks: np.ndarray | None = None
    #: The detector's mask, the frame's size.
    mask: np.ndarray | None = None
    #: Hand labels of the person: their task ID and canonical ``(26, 3)``
    #: ``u, v, visible`` (NaN: not labelled).
    labels: tuple[str, np.ndarray] | None = None


@dataclass(frozen=True)
class FitScores:
    """A reconstruction's own scores, when it was fitted."""

    median_px: float | None = None
    silhouette_iou: float | None = None


@dataclass(frozen=True)
class MeshInput:
    """The stored meshes of the scene's bodies (world metres, before the
    scene's offset) and their faces."""

    vertices: dict[str, np.ndarray] = field(default_factory=dict)
    faces: np.ndarray = field(default_factory=lambda: np.zeros((0, 3), np.int64))


def _r(v: float | None, digits: int = 2) -> float | None:
    return None if v is None or not np.isfinite(v) else round(float(v), digits)


def _p2(v) -> tuple[float, float]:
    return tuple(round(float(x), 2) for x in np.asarray(v, np.float64).reshape(2))  # type: ignore[return-value]


def status_of(fraction: float) -> PointStatus:
    return "agrees" if fraction <= AGREE_FRACTION else "off" if fraction <= FAR_FRACTION else "far"


def _in_frame(p: np.ndarray, width: int, height: int) -> bool:
    return bool(0.0 <= p[0] <= width and 0.0 <= p[1] <= height)


def compare_point(name: str, group: str, predicted: np.ndarray, observed: np.ndarray | None, size_px: float,
                  width: int, frame_height: int, level: str | None = None,
                  min_confidence: float = MIN_CONFIDENCE) -> PointReprojection:
    """One projected point against one observed ``(u, v, confidence)``."""
    if not np.isfinite(predicted).all():
        return PointReprojection(name=name, group=group, predicted_px=None, status="behind", level=level)
    seen = observed is not None and np.isfinite(observed[:2]).all()
    obs_px = _p2(observed[:2]) if seen else None
    conf = _r(float(observed[2]), 3) if seen and len(observed) > 2 else None
    err = float(np.linalg.norm(predicted - observed[:2])) if seen else None
    frac = err / size_px if err is not None and size_px > 0 else None
    if not seen:
        status: PointStatus = "outside" if not _in_frame(predicted, width, frame_height) else "unobserved"
    elif conf is not None and conf < min_confidence:
        status = "weak"
    else:
        status = status_of(frac) if frac is not None else "unobserved"
    return PointReprojection(name=name, group=group, predicted_px=_p2(predicted), observed_px=obs_px,
                             observed_confidence=conf, error_px=_r(err), error_fraction=_r(frac, 4), status=status,
                             level=level)


def compared(points: list[PointReprojection]) -> list[PointReprojection]:
    return [p for p in points if p.status in _RANK]


def groups_of(points: list[PointReprojection]) -> list[GroupReprojection]:
    out = []
    order = list(GROUPS) + ["ground"]
    for group in order:
        members = [p for p in points if p.group == group]
        if not members:
            continue
        used = compared(members)
        worst = max(used, key=lambda p: p.error_px or 0.0) if used else None
        med_px = float(np.median([p.error_px for p in used])) if used else None
        med_f = float(np.median([p.error_fraction for p in used])) if used else None
        out.append(GroupReprojection(group=group, count=len(used), median_px=_r(med_px), median_fraction=_r(med_f, 4),
                                     worst=worst.name if worst else None,
                                     status=status_of(med_f) if med_f is not None else None))
    return out


def decompose(predicted: np.ndarray, observed: np.ndarray, size_px: float) -> ReprojectionFit | None:
    """The split of ``ReprojectionFit`` over matched ``(N, 2)`` points (N >= 3)."""
    if len(predicted) < 3 or size_px <= 0:
        return None
    cp, co = predicted.mean(axis=0), observed.mean(axis=0)
    dp, do = predicted - cp, observed - co
    spread_o = float(np.sqrt((do ** 2).sum(axis=1).mean()))
    if spread_o < 1e-6:
        return None
    scale = float(np.sqrt((dp ** 2).sum(axis=1).mean())) / spread_o
    residual = float(np.median(np.linalg.norm(dp - scale * do, axis=1)))
    offset = cp - co
    return ReprojectionFit(offset_px=_p2(offset), offset_fraction=round(float(np.linalg.norm(offset)) / size_px, 4),
                           scale=round(scale, 4), residual_px=round(residual, 2),
                           residual_fraction=round(residual / size_px, 4))


def _box_overlap(a, b) -> float:
    """Share of box ``a`` covered by box ``b``."""
    w = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    h = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    area = max(1e-9, (a[2] - a[0]) * (a[3] - a[1]))
    return w * h / area


def _direction(offset: tuple[float, float]) -> str:
    """``(du, dv)`` in words: ``8 px right and 2 px down``."""
    du, dv = offset
    parts = []
    if abs(du) >= 0.5:
        parts.append(f"{abs(du):.0f} px {'right' if du > 0 else 'left'}")
    if abs(dv) >= 0.5:
        parts.append(f"{abs(dv):.0f} px {'down' if dv > 0 else 'up'}")
    return " and ".join(parts) or "0 px"


def _verdict(count: int, median_f: float | None, far_share: float | None) -> ReprojectionVerdict:
    if count < MIN_POINTS or median_f is None or far_share is None:
        return "unchecked"
    if median_f > FAR_FRACTION or far_share > INCONSISTENT_FAR_SHARE:
        return "inconsistent"
    if median_f <= AGREE_FRACTION and far_share <= CONSISTENT_FAR_SHARE:
        return "consistent"
    return "check"


def _labels(task_id: str, labels: np.ndarray, predicted: dict[str, np.ndarray], landmarks: np.ndarray | None,
            size_px: float, width: int, frame_height: int) -> LabelReprojection:
    """The projected joints, and the 2D landmarks, against hand labels."""
    points = []
    lm_err = []
    for name, pred in predicted.items():
        i = INDEX.get(name)
        if i is None or not np.isfinite(labels[i, :2]).all():
            continue
        truth = np.array([labels[i, 0], labels[i, 1], 1.0])
        points.append(compare_point(name, GROUP_OF.get(name, "other"), pred, truth, size_px, width, frame_height,
                                    min_confidence=0.0))
        if landmarks is not None and np.isfinite(landmarks[i, :2]).all() and landmarks[i, 2] >= MIN_CONFIDENCE:
            lm_err.append(float(np.linalg.norm(landmarks[i, :2] - labels[i, :2])))
    used = compared(points)
    med = float(np.median([p.error_px for p in used])) if used else None
    lm_med = float(np.median(lm_err)) if lm_err else None
    return LabelReprojection(
        task_id=task_id, count=len(used), median_px=_r(med), median_fraction=_r(med / size_px if med else med, 4),
        landmarks_count=len(lm_err), landmarks_median_px=_r(lm_med),
        landmarks_median_fraction=_r(lm_med / size_px if lm_med else lm_med, 4), points=points)


# --- a person with a body -----------------------------------------------------------


def body_reprojection(obj: WorldObject, camera: Camera, seen: Observed, vertices: np.ndarray | None = None,
                      faces: np.ndarray | None = None, occluders: np.ndarray | None = None,
                      occluded: bool = False, fit: FitScores | None = None, cache: dict | None = None,
                      cache_key: tuple | None = None) -> PersonReprojection:
    """A placed body's joints (and mesh) drawn into the frame against the
    person's 2D landmarks, box and mask. ``vertices`` are the body's mesh in
    world metres after the scene's offset. Drawing the mesh is most of the
    time: its overlap is kept in ``cache`` under ``cache_key`` (which must
    name everything it depends on: the mesh, the offset, the camera, the
    detections)."""
    w, h = camera.width, camera.height
    names = [j.name for j in obj.pose if j.name in INDEX]
    world = np.array([j.position_m for j in obj.pose if j.name in INDEX], np.float64).reshape(-1, 3)
    levels = {j.name: j.level for j in obj.pose}
    image = camera.project(world)[0] if len(world) else np.zeros((0, 2))
    projected = dict(zip(names, image))
    mesh_px = None
    if vertices is not None and len(vertices):
        mesh_px = camera.project(vertices)[0]
        mesh_px = mesh_px[np.isfinite(mesh_px).all(axis=1)]
    finite = image[np.isfinite(image).all(axis=1)] if len(image) else image
    extent_src = mesh_px if mesh_px is not None and len(mesh_px) else finite
    predicted_box = None
    if len(extent_src):
        # Cut to the frame, as the detection's box is.
        lo = np.clip(extent_src.min(axis=0), 0, [w, h])
        hi = np.clip(extent_src.max(axis=0), 0, [w, h])
        predicted_box = (*lo, *hi)
    size_px = size_of(seen.box if seen.box is not None else predicted_box)
    lm = seen.landmarks
    points = [compare_point(n, GROUP_OF.get(n, "other"), projected[n], None if lm is None else lm[INDEX[n]],
                            size_px, w, h, levels.get(n)) for n in names]
    used = compared(points)
    errs = np.array([p.error_px for p in used], np.float64)
    fracs = np.array([p.error_fraction for p in used], np.float64)
    med_px = float(np.median(errs)) if len(errs) else None
    med_f = float(np.median(fracs)) if len(fracs) else None
    far_share = float(np.mean(fracs > FAR_FRACTION)) if len(fracs) else None
    worst = max(used, key=lambda p: p.error_px or 0.0).name if used else None
    decomposition = decompose(np.array([p.predicted_px for p in used], np.float64).reshape(-1, 2),
                              np.array([p.observed_px for p in used], np.float64).reshape(-1, 2), size_px)
    swapped = _swapped_median(projected, lm, used, med_px)
    box = None
    if seen.box is not None and predicted_box is not None:
        pb, ob = predicted_box, seen.box
        box = BoxReprojection(
            source="mesh" if mesh_px is not None and len(mesh_px) else "joints",
            predicted=tuple(round(float(v), 1) for v in pb),  # type: ignore[arg-type]
            observed=tuple(round(float(v), 1) for v in ob),  # type: ignore[arg-type]
            top_px=round(float(ob[1] - pb[1]), 1), bottom_px=round(float(pb[3] - ob[3]), 1),
            left_px=round(float(ob[0] - pb[0]), 1), right_px=round(float(pb[2] - ob[2]), 1),
            height_ratio=round(float((pb[3] - pb[1]) / max(1e-9, ob[3] - ob[1])), 3))
    iou = None
    if cache is not None and cache_key is not None and cache_key in cache:
        iou = cache[cache_key]
    elif vertices is not None and faces is not None and len(faces) and seen.mask is not None and seen.box is not None:
        drawn, origin = silhouette(camera, vertices, faces, seen.box, (h, w))
        iou = silhouette_iou(drawn, origin, seen.mask, occluders)
        if cache is not None and cache_key is not None:
            cache[cache_key] = iou
    labels = None
    if seen.labels is not None:
        labels = _labels(seen.labels[0], seen.labels[1], projected, lm, size_px, w, h)
    shift = None
    if obj.body is not None:
        shift = round(float(np.linalg.norm(obj.body.scene_offset_m)), 3)
    verdict = _verdict(len(used), med_f, far_share)
    reasons = _body_reasons(verdict, len(used), med_px, med_f, far_share, groups_of(points), decomposition, box, iou,
                            occluded, size_px, fit, shift, labels, swapped)
    return PersonReprojection(
        key=obj.key, source="body", size_px=_r(size_px, 1), points=points, groups=groups_of(points),
        count=len(used), median_px=_r(med_px), median_fraction=_r(med_f, 4), far_share=_r(far_share, 3), worst=worst,
        fit=decomposition, box=box, silhouette_iou=_r(iou, 3),
        fit_median_px=fit.median_px if fit else None, fit_silhouette_iou=fit.silhouette_iou if fit else None,
        scene_shift_m=shift, labels=labels, swapped_median_px=_r(swapped), verdict=verdict, reasons=reasons)


def size_of(box) -> float:
    """A person's size in the frame: the longer side of their box."""
    if box is None:
        return 0.0
    return float(max(box[2] - box[0], box[3] - box[1]))


#: Left/right exchanged: much better (median under this share of the
#: unswapped one) is reported.
SWAP_GAIN = 0.7


def _swapped_median(projected: dict[str, np.ndarray], lm: np.ndarray | None, used: list[PointReprojection],
                    median_px: float | None) -> float | None:
    """The compared joints' median error with the 2D landmarks' left and
    right exchanged, when much smaller than ``median_px``."""
    if lm is None or median_px is None or len(used) < MIN_POINTS:
        return None
    errs = []
    for p in used:
        other = ("right_" + p.name[5:]) if p.name.startswith("left_") else (
            ("left_" + p.name[6:]) if p.name.startswith("right_") else p.name)
        q = lm[INDEX[other]]
        if not np.isfinite(q[:2]).all() or q[2] < MIN_CONFIDENCE:
            q = lm[INDEX[p.name]]
        errs.append(float(np.linalg.norm(projected[p.name] - q[:2])))
    med = float(np.median(errs))
    return med if med < SWAP_GAIN * median_px and median_px - med > 1.0 else None


def _pct(f: float) -> str:
    # Half up, as the web app rounds.
    return f"{int(100 * f + 0.5)}%"


def _body_reasons(verdict: ReprojectionVerdict, count: int, med_px, med_f, far_share, groups: list[GroupReprojection],
                  fit: ReprojectionFit | None, box: BoxReprojection | None, iou: float | None, occluded: bool,
                  size_px: float, scores: FitScores | None, shift: float | None,
                  labels: LabelReprojection | None, swapped: float | None = None) -> list[str]:
    out = []
    if verdict == "unchecked":
        out.append(f"Only {count} 2D landmark{'s' if count != 1 else ''} confident enough to compare "
                   f"(at least {MIN_POINTS} needed).")
    else:
        out.append(f"Joints {med_px:.1f} px from the 2D landmarks (median, {_pct(med_f)} of the player's "
                   f"{size_px:.0f} px size); {_pct(far_share)} of {count} further than {_pct(FAR_FRACTION)}.")
    # Region by region only when the pose itself differs: a shifted or
    # rescaled figure puts every region off by the same cause.
    far_groups = sorted((g for g in groups if g.status == "far" and g.median_px is not None),
                        key=lambda g: -(g.median_px or 0.0))
    if fit is not None and fit.residual_fraction <= AGREE_FRACTION:
        far_groups = []
    for g in far_groups[:3]:
        out.append(f"{g.group.capitalize()}: {g.median_px:.0f} px off ({_pct(g.median_fraction or 0)}), worst "
                   f"{(g.worst or '').replace('_', ' ')}.")
    if fit is not None and verdict != "unchecked":
        if fit.offset_fraction > AGREE_FRACTION:
            out.append(f"The whole figure is shifted {_direction(fit.offset_px)} from the player: where the body "
                       "stands (or how high above the pitch) is off.")
        if abs(fit.scale - 1.0) > 0.10:
            out.append(f"The figure is drawn {_pct(abs(fit.scale - 1.0))} {'larger' if fit.scale > 1 else 'smaller'} "
                       "than the player: its depth along the camera's rays (or its stature) is off.")
        if fit.residual_fraction > AGREE_FRACTION:
            out.append(f"With the shift and size taken out, the pose still differs by {fit.residual_px:.0f} px "
                       f"({_pct(fit.residual_fraction)}).")
    if box is not None and size_px > 0:
        limit = FAR_FRACTION * size_px
        off = []
        if abs(box.top_px) > limit:
            off.append(f"its top is {abs(box.top_px):.0f} px {'above' if box.top_px > 0 else 'below'} the box's top")
        if abs(box.bottom_px) > limit:
            off.append(f"its bottom is {abs(box.bottom_px):.0f} px {'below' if box.bottom_px > 0 else 'above'} "
                       "the box's bottom")
        if off:
            caveat = " (partly hidden: the box shows only the visible part)" if occluded else ""
            out.append(f"Drawn into the frame, {' and '.join(off)}{caveat}.")
    if iou is not None and iou < LOW_IOU:
        caveat = "; partly hidden, so the mask shows less" if occluded else ""
        out.append(f"The mesh covers the detector's mask poorly (overlap {iou:.2f}{caveat}).")
    if swapped is not None:
        out.append(f"With the 2D landmarks' left and right exchanged the joints are {swapped:.1f} px off: the 2D "
                   "model may have swapped them, or the body faces the other way.")
    if scores is not None and scores.median_px is not None and med_px is not None:
        moved = f" (moved {shift:.2f} m)" if shift else ""
        if med_px - scores.median_px > 2.0:
            out.append(f"When fitted it was {scores.median_px:.1f} px from the landmarks; placed in the scene{moved} "
                       f"it is {med_px:.1f} px: the scene's placement made it worse.")
    if labels is not None and labels.median_px is not None:
        lm = (f"; the 2D landmarks are {labels.landmarks_median_px:.1f} px from the same labels"
              if labels.landmarks_median_px is not None else "")
        out.append(f"Against the hand labels ({labels.task_id}): {labels.median_px:.1f} px "
                   f"({_pct(labels.median_fraction or 0)}) over {labels.count} points{lm}.")
    return out


# --- a person with no body ----------------------------------------------------------


def _foot(lm: np.ndarray, side: str) -> np.ndarray | None:
    """One foot in the frame: its seen heel and toes (the sole), else its
    ankle; ``(u, v, lowest confidence)``."""
    for names in ([f"{side}_{n}" for n in ("heel", "big_toe", "small_toe")], [f"{side}_ankle"]):
        rows = lm[[INDEX[n] for n in names]]
        ok = np.isfinite(rows[:, :2]).all(axis=1) & (rows[:, 2] >= MIN_CONFIDENCE)
        if ok.any():
            return np.array([*rows[ok, :2].mean(axis=0), float(rows[ok, 2].min())])
    return None


def ground_reprojection(obj: WorldObject, camera: Camera, seen: Observed) -> PersonReprojection:
    """A person with no body: their ground position (in the air at their
    track's height) drawn into the frame against the feet the frame shows.
    It lies between the feet: with both seen, it is compared with their
    midpoint; with one, only its height in the frame is compared (the
    ground position of someone with a foot lifted is under the other)."""
    w, h = camera.width, camera.height
    predicted = camera.project(np.array([obj.position_m], np.float64))[0][0]
    size = size_of(seen.box)
    feet = {} if seen.landmarks is None else {
        side: f for side in ("left", "right") if (f := _foot(seen.landmarks, side)) is not None}
    observed = None
    if len(feet) == 2:
        observed = np.array([*(feet["left"][:2] + feet["right"][:2]) / 2, min(feet["left"][2], feet["right"][2])])
    elif len(feet) == 1 and np.isfinite(predicted).all():
        (f,) = feet.values()
        observed = np.array([predicted[0], f[1], f[2]])
    point = compare_point("ground_point", "ground", predicted, observed, size, w, h)
    points = [point]
    count = len(compared(points))
    reasons = []
    if count == 0:
        verdict: ReprojectionVerdict = "unchecked"
        reasons.append("No body, and no foot seen confidently in the frame: nothing to compare its ground position "
                       "with.")
    else:
        verdict = "consistent" if point.status == "agrees" else "check" if point.status == "off" else "inconsistent"
        what = ("the midpoint of the feet the frame shows" if len(feet) == 2 else
                "the one foot the frame shows, in height only")
        reasons.append(f"No body: its ground position is drawn {point.error_px:.1f} px from {what} "
                       f"({_pct(point.error_fraction or 0)} of its {size:.0f} px size).")
        if obj.ground is not None and obj.ground.airborne:
            reasons.append("In the air: it is drawn at the height its track measured.")
    return PersonReprojection(
        key=obj.key, source="ground", size_px=_r(size, 1) if size else None, points=points,
        groups=groups_of(points), count=count, median_px=point.error_px if count else None,
        median_fraction=point.error_fraction if count else None,
        far_share=(1.0 if point.status == "far" else 0.0) if count else None,
        worst="ground_point" if count else None, verdict=verdict, reasons=reasons)


# --- the ball -----------------------------------------------------------------------


def ball_reprojection(obj: WorldObject, camera: Camera, observed_px, observed_diameter_px: float | None
                      ) -> BallReprojection:
    """The ball's centre and apparent size at its 3D position against its detection."""
    centre = np.array(obj.position_m, np.float64)
    right = camera.rotation[0]
    pts = camera.project(np.array([centre, centre - BALL_RADIUS_M * right, centre + BALL_RADIUS_M * right]))[0]
    obs = np.asarray(observed_px, np.float64)
    predicted = pts[0] if np.isfinite(pts[0]).all() else None
    error = None if predicted is None else float(np.linalg.norm(predicted - obs))
    diameter = float(np.linalg.norm(pts[2] - pts[1])) if np.isfinite(pts).all() else None
    ratio = diameter / observed_diameter_px if diameter and observed_diameter_px else None
    rms = obj.ball.trajectory.rms_px if obj.ball is not None and obj.ball.trajectory is not None else None
    reasons = []
    verdict: ReprojectionVerdict = "unchecked"
    if error is None:
        reasons.append("The ball is behind the camera.")
        verdict = "inconsistent"
    elif error > BALL_CENTRE_PX:
        reasons.append(f"Its centre is drawn {error:.1f} px from its detection, though it is put on its own ray: "
                       "a fault in the scene.")
        verdict = "inconsistent"
    if ratio is not None and verdict != "inconsistent":
        log = abs(float(np.log(ratio)))
        verdict = "consistent" if log <= BALL_LOG_RATIO else "check" if log <= BALL_FAR_LOG_RATIO else "inconsistent"
        reasons.append(f"At its 3D position a 0.22 m ball is {diameter:.1f} px across; the detection is "
                       f"{observed_diameter_px:.1f} px ({ratio:.2f}x)."
                       + ("" if verdict == "consistent" else
                          f" It is drawn {'larger' if ratio > 1 else 'smaller'}: the ball would be "
                          f"{'further from' if ratio > 1 else 'nearer to'} the camera."))
    elif ratio is None and verdict != "inconsistent":
        reasons.append("No detected size to check its depth with (a clicked or tracked ball).")
    if rms is not None:
        reasons.append(f"Its path fits its detections in the neighbouring frames to {rms:.1f} px (rms).")
        if verdict == "unchecked":
            verdict = "consistent" if rms <= 3.0 else "check"
    return BallReprojection(
        predicted_px=None if predicted is None else _p2(predicted), observed_px=_p2(obs), error_px=_r(error),
        predicted_diameter_px=_r(diameter), observed_diameter_px=_r(observed_diameter_px),
        size_ratio=_r(ratio, 3), path_rms_px=_r(rms), verdict=verdict, reasons=reasons)


# --- the scene ----------------------------------------------------------------------


def reproject_scene(scene: WorldScene, camera: Camera, observed: dict[str, Observed],
                    meshes: MeshInput | None = None, fits: dict[str, FitScores] | None = None,
                    ball_image=None, ball_diameter_px: float | None = None, landmark_model: str | None = None,
                    landmark_source=None, notes: list[str] | None = None, cache: dict | None = None,
                    cache_key: tuple = ()) -> SceneReprojection:
    """Every person and the ball of ``scene`` drawn back through ``camera``
    and compared with ``observed`` (by key) and the ball's detection.
    ``cache`` keeps the meshes' silhouette overlaps under ``cache_key`` (the
    meshes, camera and detections it was drawn with), the person's key and
    the body's offset."""
    fits = fits or {}
    notes = list(notes or [])
    boxes = {k: o.box for k, o in observed.items() if o.box is not None}
    people = []
    for obj in scene.objects:
        if obj.kind != "person":
            continue
        seen = observed.get(obj.key, Observed())
        if obj.body is not None and obj.pose:
            vertices = None
            faces = None
            if meshes is not None and obj.body.mesh in meshes.vertices:
                vertices = np.asarray(meshes.vertices[obj.body.mesh], np.float64) + np.asarray(obj.body.scene_offset_m)
                faces = meshes.faces
            # People nearer the camera: their box reaches lower in the frame.
            nearer = [k for k, b in boxes.items() if k != obj.key and seen.box is not None and b[3] > seen.box[3]]
            masks = [observed[k].mask for k in nearer if observed[k].mask is not None]
            occluders = np.logical_or.reduce(masks) if masks else None
            occluded = seen.box is not None and any(_box_overlap(seen.box, boxes[k]) >= OCCLUDED_SHARE for k in nearer)
            key = (*cache_key, obj.key, obj.body.scene_offset_m)
            people.append(body_reprojection(obj, camera, seen, vertices, faces, occluders, occluded, fits.get(obj.key),
                                            cache, key))
        else:
            people.append(ground_reprojection(obj, camera, seen))
    ball = None
    ball_obj = next((o for o in scene.objects if o.kind == "ball"), None)
    if ball_obj is not None and ball_image is not None:
        ball = ball_reprojection(ball_obj, camera, ball_image, ball_diameter_px)
    verdicts = {v: sum(p.verdict == v for p in people) for v in ("consistent", "check", "inconsistent", "unchecked")}
    if landmark_source is None:
        notes.append("No 2D landmarks of the current detections: only the people's boxes, masks and ground "
                     "positions could be checked. Run Pose landmarks for a joint-by-joint comparison.")
    if any(p.source == "body" for p in people):
        notes.append("The bodies were fitted to (or prompted with) these 2D landmarks, so agreeing with them is "
                     "partly by construction; the boxes, masks and hand labels were not fitted to.")
    return SceneReprojection(
        landmark_model=landmark_model, landmark_source=landmark_source,
        thresholds=ReprojectionThresholds(agree_fraction=AGREE_FRACTION, far_fraction=FAR_FRACTION,
                                          min_confidence=MIN_CONFIDENCE, ball_log_ratio=BALL_LOG_RATIO),
        people=people, ball=ball, verdicts=verdicts, notes=notes)


__all__ = [
    "AGREE_FRACTION", "FAR_FRACTION", "MIN_CONFIDENCE", "FitScores", "MeshInput", "Observed", "ball_reprojection",
    "body_reprojection", "compare_point", "decompose", "ground_reprojection", "reproject_scene", "status_of",
]

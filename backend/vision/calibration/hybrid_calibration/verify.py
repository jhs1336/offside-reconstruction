"""How far to trust a fitted calibration, from evidence the fit can check itself.

None of these use ground truth; each is a way a wrong or weak calibration
shows itself:

- *Support:* how many classical points lie on their named marking, and on
  how many distinct markings. Two markings can be matched by many wrong
  homographies; five rarely.
- *Uncertainty:* the fit's parameter covariance propagated to where every
  visible part of the pitch appears in the image (``fit.spread``). Large
  when the evidence leaves the homography loose, e.g. one line and a curve.
- *Agreement with the network:* the network's own landmarks and lines,
  which the fit used only lightly, should sit on the projected template.
  Confident landmarks far from it contradict the fit.
- *Camera plausibility:* a homography from a real camera (square pixels,
  centred principal point) maps the pitch's two axes to directions that are
  perpendicular and equally scaled after removing the focal length, and
  puts the camera above the pitch. A homography fitted to mismatched
  markings usually does not.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from ..models import PitchDimensions
from ..pitch_model import landmark_map
from ..semantic_markings.classes import LINE_BY_ID, LINE_IDS, mirrored
from ..semantic_markings.labels import distance_to_polyline
from ..semantic_markings.models import SemanticDetection
from .evidence import REFERENCE_WIDTH
from .fit import FitResult, spread
from .lens import undistort
from .template import primitives, to_pitch

#: Evidence within this of its marking counts as support (px at 960 wide).
SUPPORT_PX = 2.0
#: A marking needs this many supporting points to count as seen.
MARKING_MIN_POINTS = 5
#: Network landmarks and lines at least this confident are checked.
CHECK_CONFIDENCE = 0.5
AGREE_PX = 5.0
CONTRADICT_PX = 15.0
#: Network lines shorter than this are not checked (px at 960 wide).
CHECK_MIN_LENGTH_PX = 40.0
#: Grid step for sampling the visible pitch (px at 960 wide), and how far
#: outside the pitch a sample may be.
GRID_PX = 24.0
PITCH_MARGIN_M = 3.0


@dataclass(frozen=True)
class Assessment:
    #: Evidence points on their named marking, and markings seen.
    support: int
    markings: tuple[str, ...]
    #: RMS distance of supporting points to their marking (px).
    residual_rms_px: float
    #: One-sigma position uncertainty over the visible pitch (px): 90th
    #: percentile and maximum. ``inf`` when nothing of the pitch is visible.
    uncertainty_p90_px: float
    uncertainty_max_px: float
    #: Network landmarks checked, how many sit on the projection, and how
    #: many are far from it.
    keypoints_checked: int
    keypoints_agreeing: int
    keypoints_contradicting: int
    lines_checked: int
    lines_agreeing: int
    #: The camera the homography implies; ``None`` when no real camera fits.
    camera: CameraEstimate | None
    lens_k: float

    @property
    def keypoint_agreement(self) -> float:
        return self.keypoints_agreeing / self.keypoints_checked if self.keypoints_checked else 1.0

    @property
    def line_agreement(self) -> float:
        return self.lines_agreeing / self.lines_checked if self.lines_checked else 1.0

    def as_dict(self) -> dict:
        out = {k: (list(v) if isinstance(v, tuple) else v) for k, v in self.__dict__.items()}
        out["camera"] = None if self.camera is None else {
            k: (list(v) if isinstance(v, tuple) else v) for k, v in self.camera.__dict__.items()}
        return out


@dataclass(frozen=True)
class CameraEstimate:
    """The pinhole camera a homography implies, assuming square pixels and
    the principal point at the frame centre."""

    focal_px: float
    #: How far the homography is from such a camera: the angle between the
    #: mapped pitch axes away from 90 degrees, and the log ratio of their
    #: scales. Both are 0 for a homography made by a real camera.
    axis_angle_error_deg: float
    axis_scale_error: float
    #: Camera position in pitch metres: along the length, across the width
    #: (template ``z``, so beyond the bottom touchline is ``> width``), and
    #: height above the pitch.
    position_m: tuple[float, float, float]


def camera_check(h: np.ndarray, width: int, height: int) -> CameraEstimate | None:
    """The camera behind ``h`` (pitch to undistorted image), or ``None``
    when no positive focal length fits it."""
    shift = np.array([[1.0, 0.0, -width / 2], [0.0, 1.0, -height / 2], [0.0, 0.0, 1.0]])
    m = shift @ h
    (a1, b1, c1), (a2, b2, c2) = m[:, 0], m[:, 1]
    # Columns of K^-1 H are scaled rotation columns, so they are orthogonal
    # and equally long. With w = 1/f^2:  (a1 a2 + b1 b2) w + c1 c2 = 0  and
    # (a1^2 + b1^2 - a2^2 - b2^2) w + (c1^2 - c2^2) = 0. Least squares in w.
    p = np.array([a1 * a2 + b1 * b2, a1**2 + b1**2 - a2**2 - b2**2])
    q = -np.array([c1 * c2, c1**2 - c2**2])
    denom = float(p @ p)
    w = float(p @ q) / denom if denom > 0 else float("nan")
    if not (w > 0 and np.isfinite(w)):
        return None
    f = 1 / math.sqrt(w)
    cols = np.diag([1 / f, 1 / f, 1.0]) @ m
    r1, r2, t = cols[:, 0], cols[:, 1], cols[:, 2]
    n1, n2 = float(np.linalg.norm(r1)), float(np.linalg.norm(r2))
    angle = math.degrees(math.acos(float(np.clip(abs(r1 @ r2) / (n1 * n2), 0, 1))))
    # Nearest rotation to [r1 r2 r1 x r2] / scale. h is signed so pitch
    # points in view have positive depth, so the scale is positive.
    scale = (n1 + n2) / 2
    u, _, vt = np.linalg.svd(np.column_stack([r1 / scale, r2 / scale, np.cross(r1, r2) / scale**2]))
    rot = u @ vt
    centre = -rot.T @ (t / scale)
    # Pitch x and z with x cross z pointing into the ground: height is -w.
    return CameraEstimate(f, abs(90.0 - angle), abs(math.log(n1 / n2)),
                          (float(centre[0]), float(centre[1]), float(-centre[2])))


def visible_pitch(result: FitResult, field: np.ndarray | None, dims: PitchDimensions) -> np.ndarray:
    """Pitch points (metres) seen in the frame: a pixel grid inside the
    field mask (``(h, w)`` bool at any size), mapped onto the pitch, kept
    when on the pitch or within a small margin of it."""
    w, h = result.width, result.height
    step = GRID_PX * w / REFERENCE_WIDTH
    us, vs = np.meshgrid(np.arange(step / 2, w, step), np.arange(step / 2, h, step))
    grid = np.column_stack([us.ravel(), vs.ravel()])
    if field is not None:
        fy = np.clip((grid[:, 1] * field.shape[0] / h).astype(int), 0, field.shape[0] - 1)
        fx = np.clip((grid[:, 0] * field.shape[1] / w).astype(int), 0, field.shape[1] - 1)
        grid = grid[field[fy, fx]]
    pitch, front = to_pitch(result.homography, undistort(grid, result.k, w, h))
    m = PITCH_MARGIN_M
    keep = front & (pitch[:, 0] >= -m) & (pitch[:, 0] <= dims.length + m)
    keep &= (pitch[:, 1] >= -m) & (pitch[:, 1] <= dims.width + m)
    return pitch[keep]


def assess(result: FitResult, detection: SemanticDetection, field: np.ndarray | None = None) -> Assessment:
    dims = result.dimensions
    w = result.width
    support_px = SUPPORT_PX * w / REFERENCE_WIDTH
    a = result.assignment
    on = (a.classes >= 0) & (a.distances <= support_px)
    counts = np.bincount(a.classes[on], minlength=len(LINE_IDS))
    markings = tuple(LINE_IDS[c] for c in np.nonzero(counts >= MARKING_MIN_POINTS)[0])
    rms = float(np.sqrt(np.mean(a.distances[on] ** 2))) if on.any() else float("nan")

    seen = visible_pitch(result, field, dims)
    sig = spread(result, seen) if len(seen) else np.zeros(0)
    finite = sig[np.isfinite(sig)]
    p90 = float(np.percentile(finite, 90)) if len(finite) == len(sig) and len(sig) else float("inf")
    worst = float(finite.max()) if len(finite) == len(sig) and len(sig) else float("inf")

    agree_px, contradict_px = AGREE_PX * w / REFERENCE_WIDTH, CONTRADICT_PX * w / REFERENCE_WIDTH
    template = landmark_map(dims)
    kps = [k for k in detection.keypoints if k.confidence >= CHECK_CONFIDENCE and k.landmark_id in template]
    kp_agree = kp_contra = 0
    if kps:
        proj, front = result.to_image(np.array([(template[k.landmark_id].x, template[k.landmark_id].z) for k in kps]))
        err = np.where(front, np.hypot(*(proj - np.array([(k.u, k.v) for k in kps])).T), np.inf)
        kp_agree = int((err <= agree_px).sum())
        kp_contra = int((err > contradict_px).sum())

    prims = primitives(dims)
    min_len = CHECK_MIN_LENGTH_PX * w / REFERENCE_WIDTH
    lines_checked = lines_agree = 0
    for ln in detection.lines:
        if ln.confidence < CHECK_CONFIDENCE or LINE_BY_ID[ln.class_id].marking_id is None:
            continue
        pts = np.asarray(ln.points, dtype=np.float64)
        if float(np.sum(np.hypot(*np.diff(pts, axis=0).T))) < min_len:
            continue
        lines_checked += 1
        best = np.inf
        for name in {ln.class_id, mirrored(ln.class_id)}:
            image, front = result.to_image(prims[name].samples(0.25))
            if front.sum() >= 2:
                best = min(best, float(np.median([distance_to_polyline(image[front], p) for p in pts])))
        lines_agree += best <= agree_px

    return Assessment(int(on.sum()), markings, rms, p90, worst, len(kps), kp_agree, kp_contra, lines_checked,
                      lines_agree, camera_check(result.homography, w, result.height), result.k)

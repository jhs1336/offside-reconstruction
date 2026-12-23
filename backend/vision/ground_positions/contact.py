"""One frame: where each person meets the pitch.

For each person, every estimate the frame supports is made. The feet are
used whenever they are seen; otherwise the fallback with the smallest
predicted error for this person is kept (their errors were measured, and
which is best depends on the person's size and distance):

- ``feet``: each foot whose keypoints are seen (confidence at least
  ``visible``) is put on the pitch: every seen point is taken at its
  nominal height when the foot is flat (``skeleton.FLAT_HEIGHT_M``) and
  dropped to the ground, the ankle points and the sole points are
  averaged separately and the foot is the mean of the two. The person is
  midway between the feet, or at the one foot seen. One frame cannot tell
  a lifted foot from a planted one, so a lifted foot pulls the midpoint
  away from the camera by half its height times the camera's distance
  over its height; along a track the lifted foot and jumps are found
  (``temporal``);
- ``hips``: the midpoint of the hips taken at their usual height above
  the pitch (0.89 m, the median measured on GSR): an upright person's hips
  are over their feet;
- ``mask``: the lowest band of the person's segmentation mask, taken as
  on the ground (when a foot is hidden behind someone, the mask ends
  higher, so this is less sure than it looks);
- ``box``: the bottom centre of the box, the usual estimate and the last
  resort: the box's bottom is the lowest pixel of either foot, whichever
  is nearer the camera, and boxes are loose by a few pixels, so it lands
  nearer the camera than the feet (0.47 m on average on GSR).

Each method's error was measured on SoccerNet GSR against the two-feet
position of people whose feet were seen (docs/experiments/ground-positions.md),
as a part proportional to the person's height in the image (pixels) and a
part in metres, scaled so that 39% of errors fall inside the one-sigma
ellipse; the covariance is that, through the calibration's local scale.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field

import numpy as np

from .models import ContactSettingsInfo, FootPosition, GroundMethod, GroundPosition, Side
from .projection import GroundProjector
from .skeleton import ANKLE_POINTS, FLAT_HEIGHT_M, FOOT_POINTS, HIP_POINTS, INDEX

#: Methods tried without the feet; the one with the smallest predicted
#: error is kept.
FALLBACKS: tuple[GroundMethod, ...] = ("hips", "mask", "box")


@dataclass(frozen=True)
class MethodError:
    """One method's one-sigma error: ``relative`` times the person's box
    height in image pixels, plus ``metres`` on the pitch."""

    relative: float
    metres: float


#: Each method's error model; see ``ContactSettings.errors``.
MEASURED_ERRORS: dict[str, MethodError] = {
    "feet": MethodError(0.006, 0.06),
    "feet_one": MethodError(0.0204, 0.177),
    "hips": MethodError(0.0216, 0.123),
    "mask": MethodError(0.040, 0.092),
    "box": MethodError(0.044, 0.181),
}


@dataclass(frozen=True)
class ContactSettings:
    #: A keypoint is seen when its confidence is at least this.
    visible: float = 0.5
    #: Which foot points to use: all, the ankles only (as COCO gives) or
    #: the sole points only.
    foot_points: str = "all"
    #: Two feet: ``midpoint``, or the ``nearer`` one to the camera.
    combine: str = "midpoint"
    #: Height of the hips' midpoint above the pitch (m): the median over
    #: GSR people with both feet seen (quartiles 0.84 and 0.93).
    hip_height_m: float = 0.89
    #: The mask's lowest band, as a share of the box height.
    mask_band: float = 0.04
    #: Smallest mask (pixels) to use.
    mask_min_area: int = 50
    #: Measured on GSR ``valid`` (docs/experiments/ground-positions.md).
    #: ``feet``: two feet, from the frame-to-frame noise of the feet (not
    #: against a truth, which GSR does not have); the others against it.
    errors: dict[str, MethodError] = field(default_factory=lambda: dict(MEASURED_ERRORS))
    #: Height of each foot point above the pitch with the foot flat (m).
    #: Each pose network puts its points in slightly different places.
    flat_height_m: dict[str, float] = field(default_factory=lambda: dict(FLAT_HEIGHT_M))

    def info(self) -> ContactSettingsInfo:
        return ContactSettingsInfo(values=asdict(self))


DEFAULT_CONTACT = ContactSettings()


@dataclass(frozen=True)
class FootEstimate:
    side: Side
    names: tuple[str, ...]
    pitch: np.ndarray


def _seen(points: np.ndarray, names, threshold: float) -> list[str]:
    return [n for n in names if points[INDEX[n], 2] >= threshold and np.isfinite(points[INDEX[n], :2]).all()]


def foot_estimates(points: np.ndarray, projector: GroundProjector,
                   settings: ContactSettings = DEFAULT_CONTACT) -> list[FootEstimate]:
    """The feet seen in one person's keypoints (``(K, 3)``), on the pitch."""
    out = []
    for side, names in FOOT_POINTS.items():
        if settings.foot_points == "ankles":
            names = tuple(n for n in names if n in ("L_Ankle", "R_Ankle"))
        elif settings.foot_points == "sole":
            names = tuple(n for n in names if n not in ANKLE_POINTS)
        seen = _seen(points, names, settings.visible)
        if not seen:
            continue
        uv = np.array([points[INDEX[n], :2] for n in seen])
        heights = np.array([settings.flat_height_m[n] for n in seen])
        ground = projector.to_pitch(uv, heights)
        groups = [ground[[n in ANKLE_POINTS for n in seen]], ground[[n not in ANKLE_POINTS for n in seen]]]
        means = [g.mean(axis=0) for g in groups if len(g)]
        foot = np.mean(means, axis=0)
        if np.isfinite(foot).all():
            out.append(FootEstimate(side, tuple(seen), foot))
    return out


def combine_feet(feet: list[FootEstimate], projector: GroundProjector, how: str = "midpoint") -> np.ndarray:
    if len(feet) == 1 or how == "midpoint":
        return np.mean([f.pitch for f in feet], axis=0)
    under = projector.camera_ground()
    if under is None:  # nearer the camera is lower in the image
        v = [projector.to_image(f.pitch)[0, 1] for f in feet]
        return feet[int(np.argmax(v))].pitch
    return feet[int(np.argmin([np.linalg.norm(f.pitch - under) for f in feet]))].pitch


def hips_point(points: np.ndarray, projector: GroundProjector,
               settings: ContactSettings = DEFAULT_CONTACT) -> np.ndarray | None:
    seen = _seen(points, HIP_POINTS, settings.visible)
    if len(seen) < 2:
        return None
    uv = np.mean([points[INDEX[n], :2] for n in seen], axis=0)
    p = projector.to_pitch(uv, settings.hip_height_m)[0]
    return p if np.isfinite(p).all() else None


def mask_contact(mask: np.ndarray, box: np.ndarray, settings: ContactSettings = DEFAULT_CONTACT
                 ) -> np.ndarray | None:
    """Image point where the mask's lowest band meets the ground: the
    band's mean column, at the mean of each column's lowest pixel."""
    if mask is None or mask.sum() < settings.mask_min_area:
        return None
    x0, y0, x1, y1 = (int(round(v)) for v in box)
    h, w = mask.shape
    x0, x1, y0, y1 = max(x0, 0), min(x1, w), max(y0, 0), min(y1, h)
    region = mask[y0:y1, x0:x1]
    if region.size == 0 or not region.any():
        return None
    rows = np.flatnonzero(region.any(axis=1))
    bottom = rows.max()
    band = max(1.0, settings.mask_band * (y1 - y0))
    cols = np.flatnonzero(region[int(max(0, bottom - band)):bottom + 1].any(axis=0))
    if cols.size == 0:
        return None
    lowest = np.array([np.flatnonzero(region[:, c]).max() for c in cols], np.float64)
    keep = lowest >= bottom - band
    # Pixel centres; the lowest pixel's bottom edge is the ground.
    return np.array([x0 + cols[keep].mean() + 0.5, y0 + lowest[keep].mean() + 1.0])


def box_contact(box: np.ndarray) -> np.ndarray:
    x0, _, x1, y1 = (float(v) for v in box)
    return np.array([(x0 + x1) / 2, y1])


def covariance(projector: GroundProjector, image: np.ndarray, box_height: float, error: MethodError) -> np.ndarray:
    """One-sigma covariance (m^2) of a ground point seen at ``image``."""
    j = projector.jacobian(image)[0]
    sigma_px = error.relative * box_height
    cov = sigma_px ** 2 * (j @ j.T) + error.metres ** 2 * np.eye(2)
    return cov if np.isfinite(cov).all() else np.eye(2) * 1e4


@dataclass(frozen=True)
class Candidates:
    """Every estimate one frame gives for one person (pitch metres; ``None``
    when the method has nothing to go on)."""

    feet: list[FootEstimate]
    feet_point: np.ndarray | None
    mask: np.ndarray | None
    hips: np.ndarray | None
    box: np.ndarray | None

    def get(self, method: GroundMethod) -> np.ndarray | None:
        return {"feet": self.feet_point, "mask": self.mask, "hips": self.hips, "box": self.box}.get(method)


def candidates(points: np.ndarray | None, box: np.ndarray, projector: GroundProjector,
               mask: np.ndarray | None = None, settings: ContactSettings = DEFAULT_CONTACT,
               mask_point: np.ndarray | None = None) -> Candidates:
    """Every estimate for one person: ``points`` their keypoints (``(K, 3)``),
    ``mask`` their full-frame mask, or ``mask_point`` its contact point
    already found."""
    feet = foot_estimates(points, projector, settings) if points is not None else []
    feet_point = combine_feet(feet, projector, settings.combine) if feet else None
    mask_uv = mask_contact(mask, box, settings) if mask is not None else mask_point
    if mask_uv is not None and not np.isfinite(mask_uv).all():
        mask_uv = None
    mask_p = projector.to_pitch(mask_uv)[0] if mask_uv is not None else None
    box_p = projector.to_pitch(box_contact(box))[0]

    def finite(p):
        return p if p is not None and np.isfinite(p).all() else None

    return Candidates(feet, finite(feet_point), finite(mask_p),
                      finite(hips_point(points, projector, settings)) if points is not None else None, finite(box_p))


def error_of(method: GroundMethod, feet_count: int, settings: ContactSettings) -> MethodError:
    if method == "feet" and feet_count == 1:
        return settings.errors["feet_one"]
    return settings.errors[method]


def confidence_of(method: GroundMethod, feet_count: int) -> str:
    if method == "feet":
        return "high" if feet_count == 2 else "medium"
    # Measured: one foot, the hips and the mask land 0.24-0.33 m (median)
    # from the two-feet position, the box 0.45 m and always nearer the camera.
    return "low" if method == "box" else "medium"


def foot_models(feet: list[FootEstimate], projector: GroundProjector) -> list[FootPosition]:
    out = []
    for f in feet:
        image = projector.to_image(f.pitch)[0]
        out.append(FootPosition(side=f.side, keypoints=list(f.names), image=(float(image[0]), float(image[1])),
                                pitch_m=(float(f.pitch[0]), float(f.pitch[1]))))
    return out


def position_model(key: str, method: GroundMethod, pitch: np.ndarray, cov: np.ndarray, projector: GroundProjector,
                   feet: list[FootEstimate], notes: list[str] | None = None, **extra) -> GroundPosition:
    image = projector.to_image(pitch)[0]
    worst = float(np.sqrt(max(np.linalg.eigvalsh(cov).max(), 0.0)))
    return GroundPosition(
        id=key, method=method, image=(float(image[0]), float(image[1])), pitch_m=(float(pitch[0]), float(pitch[1])),
        covariance_m2=((float(cov[0, 0]), float(cov[0, 1])), (float(cov[1, 0]), float(cov[1, 1]))),
        uncertainty_m=worst, confidence=extra.pop("confidence", confidence_of(method, len(feet))),
        feet_count=len(feet), feet=foot_models(feet, projector), notes=notes or [], **extra)


def best_estimate(c: Candidates, box: np.ndarray, projector: GroundProjector,
                  settings: ContactSettings = DEFAULT_CONTACT, skip_feet: bool = False
                  ) -> tuple[GroundMethod, np.ndarray, np.ndarray] | None:
    """The feet when seen (unless ``skip_feet``), else the fallback with the
    smallest predicted error: its method, pitch point and covariance."""
    height = float(box[3] - box[1])

    def estimate(method: GroundMethod):
        p = c.get(method)
        if p is None:
            return None
        image = projector.to_image(p)[0]
        return method, p, covariance(projector, image, height, error_of(method, len(c.feet), settings))

    if not skip_feet and (found := estimate("feet")) is not None:
        return found
    options = [e for m in FALLBACKS if (e := estimate(m)) is not None]
    return min(options, key=lambda e: float(np.trace(e[2]))) if options else None


def frame_position(key: str, points: np.ndarray | None, box: np.ndarray, projector: GroundProjector,
                   mask: np.ndarray | None = None, settings: ContactSettings = DEFAULT_CONTACT
                   ) -> GroundPosition | None:
    """One person's ground position from one frame, or ``None`` when even
    the box's bottom is above the horizon."""
    c = candidates(points, box, projector, mask, settings)
    best = best_estimate(c, box, projector, settings)
    if best is None:
        return None
    method, p, cov = best
    notes = []
    if method != "feet":
        notes.append("The feet are not seen clearly; the position is estimated from the "
                     + {"mask": "lowest part of the person's mask.", "hips": "hips.", "box": "box's bottom edge."}[method])
    return position_model(key, method, p, cov, projector, c.feet, notes)

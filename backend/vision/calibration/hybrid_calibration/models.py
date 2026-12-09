"""Output of the hybrid automatic calibration.

Coordinates follow the calibration package (see ``calibration.models``):
image pixels ``(u, v)`` from the top-left corner of the frame, continuous,
with the frame spanning ``[0, width] x [0, height]``; pitch metres ``(x, z)``
from the top-left corner of the pitch diagram.

The camera model is a homography plus one radial lens coefficient ``k``
(the division model about the frame centre, see ``lens``)::

    image = distort(H_pitch_to_image @ pitch)
    pitch = H_image_to_pitch @ undistort(image)

With ``k = 0`` this is a plain homography, as manual calibration produces.
:func:`pitch_to_image` and :func:`image_to_pitch` do both mappings.

Points above the ground need the camera itself, ``camera`` (see
``camera_model``): ``p ~ K [R | t] P`` with the same lens.
"""

from __future__ import annotations

from typing import Literal

import numpy as np
from pydantic import BaseModel, ConfigDict, Field

from ..camera_model.models import CameraModel
from ..models import Matrix3, PitchDimensions, ProjectedLandmark, ProjectedMarking
from .lens import distort, undistort

Confidence = Literal["high", "medium", "low"]


class _Model(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")


class MarkingEvidence(_Model):
    """How one named marking supported the fit."""

    #: Line class (see ``semantic_markings.classes``).
    class_id: str
    #: Classical line points on this marking, within the support distance.
    points: int
    #: RMS distance of those points to the fitted marking (px).
    rms_px: float | None
    #: ``classical`` when classical points carried this marking, ``network``
    #: when only the network's own line did.
    source: Literal["classical", "network"]


class HybridQuality(_Model):
    """The checks behind the confidence rating (see ``verify``)."""

    #: Classical line points lying on their named marking.
    support_points: int
    #: Markings with enough supporting points to count as seen.
    markings_seen: int
    residual_rms_px: float | None
    #: One-sigma uncertainty of where the visible pitch lands in the image,
    #: from the fit's covariance (px): 90th percentile and maximum over the
    #: visible pitch. ``None`` when nothing of the pitch is visible.
    uncertainty_p90_px: float | None
    uncertainty_max_px: float | None
    #: Share of the network's confident landmarks and lines that lie on the
    #: fitted template, and confident landmarks far from it.
    keypoint_agreement: float
    line_agreement: float
    keypoints_contradicting: int
    #: How far the homography is from one a real camera makes.
    axis_angle_error_deg: float | None


class CorrectionResidual(_Model):
    """How the calibration treats one landmark a user clicked to correct it."""

    landmark_id: str
    #: The click, image pixels.
    u: float
    v: float
    #: Where the calibration puts the landmark (with the lens); ``None``
    #: when it puts it behind the camera.
    fitted_u: float | None
    fitted_v: float | None
    #: Distance between the two (px); ``None`` when behind the camera.
    image_error_px: float | None
    #: False when the fit misses the click by enough to warn about it
    #: (``calibrator.CORRECTION_WARN_PX``).
    followed: bool = True


class LineCorrectionResidual(_Model):
    """How the calibration treats one straight line a user drew over to
    correct it."""

    line_id: str
    #: The drawn ends, image pixels.
    u1: float
    v1: float
    u2: float
    v2: float
    #: How far the fitted painted line passes from the farther drawn end
    #: (px, perpendicular); ``None`` when an end is behind the camera.
    image_error_px: float | None
    #: False when the fit misses the line by enough to warn about it.
    followed: bool = True


class HybridCalibration(_Model):
    method: Literal["hybrid"] = "hybrid"
    status: Literal["ok", "failed"]
    #: ``high``: every check passed; the calibration can be used as it is.
    #: ``medium``: probably right; show it for the user to confirm.
    #: ``low``: do not use without checking; manual calibration is safer.
    #: ``None`` when no calibration was found.
    confidence: Confidence | None = None
    image_width: int
    image_height: int
    homography_pitch_to_image: Matrix3 | None = None
    homography_image_to_pitch: Matrix3 | None = None
    #: Lens coefficient (see module docs); 0 means none.
    lens_k: float = 0.0
    #: Pitch size the homography refers to: the given size, or measured from
    #: the frame where the view shows enough of the pitch to do so.
    dimensions: PitchDimensions | None = None
    dimensions_measured: bool = False
    #: Which of the two the frame measured (``dimensions_measured`` is
    #: either); ``None`` in results from before they were reported.
    length_measured: bool | None = None
    width_measured: bool | None = None
    #: The full camera (``camera_model``), for projecting points above the
    #: ground; ``None`` when the calibration failed or the camera was not
    #: asked for.
    camera: CameraModel | None = None
    #: ``network`` when the semantic network's names drove the fit,
    #: ``geometry`` when the lines were matched to the pitch by their
    #: geometry alone (``correspondence``), because the network named too
    #: little to start from.
    names_from: Literal["network", "geometry"] = "network"
    #: Which end of the pitch is which: as the detections say, turned end
    #: for end because the user asked, or because other frames of the same
    #: camera put it at the other end.
    ends: Literal["as_detected", "swapped_by_user", "swapped_to_match_other_frames"] = "as_detected"
    quality: HybridQuality | None = None
    markings: list[MarkingEvidence] = []
    #: Every template marking drawn through the calibration (with the lens),
    #: split where it leaves the visible part of the plane.
    projected_markings: list[ProjectedMarking] = []
    #: Template landmarks that land inside the frame.
    projected_landmarks: list[ProjectedLandmark] = []
    #: Landmarks the user clicked to correct the fit, in the order given.
    corrections: list[CorrectionResidual] = []
    #: Straight lines the user drew over to correct the fit, in the order given.
    line_corrections: list[LineCorrectionResidual] = []
    #: Which starting point the fit came from (see ``hypotheses``).
    hypothesis: str | None = None
    #: Semantic checkpoint used.
    model: str
    warnings: list[str] = []
    timings_ms: dict[str, float] = Field(default_factory=dict)


def _matrices(cal: HybridCalibration) -> tuple[np.ndarray, np.ndarray]:
    if cal.status != "ok" or cal.homography_pitch_to_image is None or cal.homography_image_to_pitch is None:
        raise ValueError("The calibration has no homography.")
    return np.array(cal.homography_pitch_to_image), np.array(cal.homography_image_to_pitch)


def map_pitch_to_image(h_pitch_to_image: Matrix3 | np.ndarray, lens_k: float, width: int, height: int,
                       pitch: np.ndarray) -> np.ndarray:
    """``(n, 2)`` pitch metres to image pixels through a homography (scaled
    so the visible pitch has positive depth) and lens. Points behind the
    camera come out as ``nan``. Works for any stored calibration; manual
    ones have ``lens_k = 0``."""
    h = np.asarray(h_pitch_to_image, dtype=np.float64)
    pts = np.asarray(pitch, dtype=np.float64).reshape(-1, 2)
    hom = np.column_stack([pts, np.ones(len(pts))]) @ h.T
    with np.errstate(divide="ignore", invalid="ignore"):
        image = np.where(hom[:, 2:3] > 0, hom[:, :2] / hom[:, 2:3], np.nan)
    return distort(image, lens_k, width, height)


def map_image_to_pitch(h_pitch_to_image: Matrix3 | np.ndarray, lens_k: float, width: int, height: int,
                       image: np.ndarray) -> np.ndarray:
    """``(n, 2)`` image pixels to pitch metres; the inverse of
    :func:`map_pitch_to_image`. Points above the horizon come out as
    ``nan``."""
    h = np.asarray(h_pitch_to_image, dtype=np.float64)
    pts = undistort(np.asarray(image, dtype=np.float64).reshape(-1, 2), lens_k, width, height)
    hom = np.column_stack([pts, np.ones(len(pts))]) @ np.linalg.inv(h).T
    with np.errstate(divide="ignore", invalid="ignore"):
        pitch = hom[:, :2] / hom[:, 2:3]
        depth = np.column_stack([pitch, np.ones(len(pitch))]) @ h[2]
    return np.where((depth > 0)[:, None], pitch, np.nan)


def pitch_to_image(cal: HybridCalibration, pitch: np.ndarray) -> np.ndarray:
    """``(n, 2)`` pitch metres to image pixels. Points behind the camera
    come out as ``nan``."""
    h, _ = _matrices(cal)
    return map_pitch_to_image(h, cal.lens_k, cal.image_width, cal.image_height, pitch)


def image_to_pitch(cal: HybridCalibration, image: np.ndarray) -> np.ndarray:
    """``(n, 2)`` image pixels to pitch metres. Points above the horizon
    come out as ``nan``."""
    h, _ = _matrices(cal)
    return map_image_to_pitch(h, cal.lens_k, cal.image_width, cal.image_height, image)

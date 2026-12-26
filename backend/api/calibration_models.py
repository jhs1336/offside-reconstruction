"""Request and stored-record models for pitch calibration.

A calibration belongs to one stored incident frame. It is made in one of
two ways:

- ``manual_correspondences``: the user matches clicked pixels to named
  landmarks, and may draw over straight painted lines and name them
  (``lines``), and a homography is fitted to both;
- ``automatic``: the hybrid calibrator finds the pitch markings itself,
  and the user may click landmarks to correct it (``points``).

Either way the client sends only landmark IDs and clicked pixels; the
backend looks up each landmark's pitch position and fits the calibration
itself, so a client cannot store a mismatched world coordinate or matrix.

Landmarks are on the ground (``pitch_model``) or on the goal frames, above
it (``camera_model.goal_frame``). Only the camera uses the latter: the
ground homography is fitted to ground landmarks alone.

Every calibration returned or saved carries its validation
(``validation``): its errors against the frame's detected lines and
landmarks and the user's clicks, and whether it may be accepted without a
person checking it.
"""

from __future__ import annotations

from datetime import datetime
from typing import Annotated, Any, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

from backend.vision.calibration import (
    CalibrationFit,
    Landmark,
    Marking,
    PitchDimensions,
    PitchKnowledge,
    PitchLine,
)
from backend.vision.calibration.camera_model.models import CameraModel
from backend.vision.calibration.hybrid_calibration.models import HybridCalibration
from backend.vision.calibration.models import Matrix3
from backend.vision.calibration.validation.models import CalibrationValidation

from .model_use import ModelUse

CALIBRATION_SCHEMA_VERSION = 4
MAX_CALIBRATION_POINTS = 64
MAX_CALIBRATION_LINES = 32
Finite = Annotated[float, Field(allow_inf_nan=False)]
CalibrationMethod = Literal["manual_correspondences", "automatic"]


class _Model(BaseModel):
    model_config = ConfigDict(extra="forbid")


class GoalLandmark(_Model):
    """A landmark on a goal frame, above the ground: world ``(x, y, z)`` with
    ``y`` the height in metres."""

    id: str
    name: str
    group: str
    x: float
    y: float
    z: float


class PitchTemplate(_Model):
    dimensions: PitchDimensions
    landmarks: list[Landmark]
    markings: list[Marking]
    #: Goal-frame landmarks, which only the camera uses.
    goal_landmarks: list[GoalLandmark] = []
    #: Straight painted lines a user can draw over (manual calibration).
    lines: list[PitchLine] = []


class CalibrationPointInput(_Model):
    landmark_id: Annotated[str, Field(min_length=1, max_length=64)]
    #: Original-video pixel coordinates, origin at the top-left corner.
    u: Finite
    v: Finite


class CalibrationPoint(CalibrationPointInput):
    #: World position of the landmark in metres, filled in by the backend:
    #: ``x`` and ``z`` on the pitch, ``y`` the height (0 on the ground).
    x: float
    z: float
    y: float = 0.0


class CalibrationLineInput(_Model):
    """A line drawn over the visible stretch of a straight painted line.
    Where it starts and stops does not matter, only where it runs."""

    line_id: Annotated[str, Field(min_length=1, max_length=64)]
    #: Original-video pixels of its two ends, origin at the top-left corner.
    u1: Finite
    v1: Finite
    u2: Finite
    v2: Finite


class CalibrationLine(CalibrationLineInput):
    #: Two points of the pitch line in metres, filled in by the backend.
    x1: float
    z1: float
    x2: float
    z2: float
    #: A football field's line: its position is at the field's starting
    #: offset and moves with the offset the fit finds.
    football: bool = False


Lines = Annotated[list[CalibrationLineInput], Field(max_length=MAX_CALIBRATION_LINES)]


class SolveRequest(_Model):
    width: Annotated[int, Field(ge=1, le=16384)]
    height: Annotated[int, Field(ge=1, le=16384)]
    dimensions: PitchDimensions = PitchDimensions()
    points: Annotated[list[CalibrationPointInput], Field(max_length=MAX_CALIBRATION_POINTS)]
    lines: Lines = []


class IncidentSolveRequest(_Model):
    """A manual fit of a stored incident's frame (its size comes from the
    incident), validated against the frame's detected lines."""

    dimensions: PitchDimensions = PitchDimensions()
    points: Annotated[list[CalibrationPointInput], Field(max_length=MAX_CALIBRATION_POINTS)]
    lines: Lines = []


class AutomaticSolveRequest(_Model):
    #: The pitch size to start from; measured from the frame where it can be.
    dimensions: PitchDimensions = PitchDimensions()
    #: The user's corrections: landmarks clicked where they really are.
    points: Annotated[list[CalibrationPointInput], Field(max_length=MAX_CALIBRATION_POINTS)] = []
    #: More corrections: straight painted lines drawn over where they really run.
    lines: Lines = []
    #: Turn the pitch end for end: the user says the detected ends are the
    #: wrong way round.
    swap_ends: bool = False


class SaveCalibrationRequest(_Model):
    method: CalibrationMethod = "manual_correspondences"
    dimensions: PitchDimensions = PitchDimensions()
    #: Manual: the correspondences. Automatic: the corrections, often none.
    points: Annotated[list[CalibrationPointInput], Field(max_length=MAX_CALIBRATION_POINTS)]
    #: Lines drawn over straight painted lines: manual correspondences, or
    #: automatic corrections.
    lines: Lines = []
    #: Automatic only: as in :class:`AutomaticSolveRequest`.
    swap_ends: bool = False


class ManualCalibration(CalibrationFit):
    """A manual fit (``CalibrationFit``) with the camera behind it, recovered
    from the homography and the clicked landmarks (goal-frame ones
    included); ``None`` until the homography can be fitted."""

    camera: CameraModel | None = None
    #: The fit checked against the frame (only the clicks for the stateless
    #: solve, which has no frame); ``None`` before anything is placed.
    validation: CalibrationValidation | None = None


class AutomaticCalibrationResult(HybridCalibration):
    """An automatic calibration with its validation."""

    validation: CalibrationValidation | None = None


class AutomaticCalibrationStatus(_Model):
    available: bool
    #: File name of the semantic-markings checkpoint.
    model: str
    #: Why it is unavailable, written for the user.
    message: str | None = None


class CalibrationFrame(_Model):
    """The frame the calibration applies to, copied from the incident."""

    video_id: str
    pts: int
    time_exact: str
    frame_index: int
    width: int
    height: int


class CalibrationRecord(_Model):
    """A saved calibration. Map pitch to image as ``distort(H @ [x, z, 1])``
    and back as ``H^-1 @ undistort(u, v)``, with the one-coefficient lens of
    ``hybrid_calibration.lens`` (``map_pitch_to_image`` and
    ``map_image_to_pitch`` in ``hybrid_calibration.models`` do both).
    Manual calibrations have ``lens_k = 0``: a plain homography.

    Points above the ground (world ``(x, y, z)``, ``y`` up) need ``camera``:
    ``distort(K [R | t] P)`` (``camera_model.models.camera_of`` rebuilds it).

    Version 1 records (manual only, matrices inside ``fit``) and version 2
    records (no camera) are upgraded when read, without a camera, and
    version 3 records without a validation: saving the calibration again
    adds them."""

    schema_version: Literal[4] = CALIBRATION_SCHEMA_VERSION
    incident_id: str
    method: CalibrationMethod = "manual_correspondences"
    updated_at: datetime
    image_frame: Literal["source_pixels_top_left"] = "source_pixels_top_left"
    #: x along the length from the left goal line, z across the width from
    #: the top touchline, metres; world point (x, 0, z), with y up.
    pitch_frame: Literal["pitch_metres_xz"] = "pitch_metres_xz"
    frame: CalibrationFrame
    #: The pitch size the mapping refers to. For an automatic calibration it
    #: may have been measured from the frame (``automatic.dimensions_measured``).
    dimensions: PitchDimensions
    #: Which of the length and width are known (measured or entered for the
    #: video) rather than assumed, and the end the frame shows; ``None`` for
    #: records saved before this was kept (treated as known, as then).
    pitch: PitchKnowledge | None = None
    #: Manual: the correspondences the homography is fitted to (goal-frame
    #: landmarks, with ``y > 0``, are used by the camera only). Automatic:
    #: the landmarks the user clicked to correct the result.
    points: list[CalibrationPoint]
    #: Manual only: the drawn lines the homography is also fitted to.
    lines: list[CalibrationLine] = []
    homography_pitch_to_image: Matrix3
    homography_image_to_pitch: Matrix3
    #: Lens distortion coefficient; 0 means none.
    lens_k: float = 0.0
    #: Manual only: the fit at save time, without the projected overlay.
    fit: CalibrationFit | None = None
    #: Automatic only: the result at save time (confidence, checks,
    #: warnings), without the projected overlay or the camera (``camera``).
    automatic: HybridCalibration | None = None
    #: The camera, for either method, without its projected overlay; ``None``
    #: when none could be recovered or the record predates the camera model.
    camera: CameraModel | None = None
    #: The calibration's validation at save time, without its overlay (the
    #: debug image, ``calibration_debug.png``, has it drawn); ``None`` for
    #: records saved before validation existed.
    validation: CalibrationValidation | None = None
    #: Which models had a part in it, where the result does not say
    #: (``model_versions``); ``None``: from before this was kept.
    models: list[ModelUse] | None = None

    @model_validator(mode="before")
    @classmethod
    def _upgrade(cls, data: Any) -> Any:
        if isinstance(data, dict) and data.get("schema_version") == 1:
            fit = data.get("fit") or {}
            data = {
                **data,
                "schema_version": 2,
                "homography_pitch_to_image": fit.get("homography_pitch_to_image"),
                "homography_image_to_pitch": fit.get("homography_image_to_pitch"),
                "lens_k": 0.0,
            }
        if isinstance(data, dict) and data.get("schema_version") == 2:
            automatic = data.get("automatic")
            if isinstance(automatic, dict) and isinstance(automatic.get("camera"), dict):
                # Version 2 kept only an estimate of the camera (focal length
                # and position) from the homography, not a camera model.
                automatic = {**automatic, "camera": None}
            data = {**data, "schema_version": 3, "automatic": automatic, "camera": None}
        if isinstance(data, dict) and data.get("schema_version") == 3:
            data = {**data, "schema_version": 4, "validation": None}
        return data

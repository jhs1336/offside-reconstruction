"""Request and stored-record models for pitch calibration.

A calibration belongs to one stored incident frame. It is made in one of
two ways:

- ``manual_correspondences``: the user matches clicked pixels to named
  landmarks and a homography is fitted to them;
- ``automatic``: the hybrid calibrator finds the pitch markings itself,
  and the user may click landmarks to correct it (``points``).

Either way the client sends only landmark IDs and clicked pixels; the
backend looks up each landmark's pitch position and fits the calibration
itself, so a client cannot store a mismatched world coordinate or matrix.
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
)
from backend.vision.calibration.hybrid_calibration.models import HybridCalibration
from backend.vision.calibration.models import Matrix3

CALIBRATION_SCHEMA_VERSION = 2
MAX_CALIBRATION_POINTS = 64
Finite = Annotated[float, Field(allow_inf_nan=False)]
CalibrationMethod = Literal["manual_correspondences", "automatic"]


class _Model(BaseModel):
    model_config = ConfigDict(extra="forbid")


class PitchTemplate(_Model):
    dimensions: PitchDimensions
    landmarks: list[Landmark]
    markings: list[Marking]


class CalibrationPointInput(_Model):
    landmark_id: Annotated[str, Field(min_length=1, max_length=64)]
    #: Original-video pixel coordinates, origin at the top-left corner.
    u: Finite
    v: Finite


class CalibrationPoint(CalibrationPointInput):
    #: Pitch position of the landmark in metres, filled in by the backend.
    x: float
    z: float


class SolveRequest(_Model):
    width: Annotated[int, Field(ge=1, le=16384)]
    height: Annotated[int, Field(ge=1, le=16384)]
    dimensions: PitchDimensions = PitchDimensions()
    points: Annotated[list[CalibrationPointInput], Field(max_length=MAX_CALIBRATION_POINTS)]


class AutomaticSolveRequest(_Model):
    #: The pitch size to start from; measured from the frame where it can be.
    dimensions: PitchDimensions = PitchDimensions()
    #: The user's corrections: landmarks clicked where they really are.
    points: Annotated[list[CalibrationPointInput], Field(max_length=MAX_CALIBRATION_POINTS)] = []


class SaveCalibrationRequest(_Model):
    method: CalibrationMethod = "manual_correspondences"
    dimensions: PitchDimensions = PitchDimensions()
    #: Manual: the correspondences. Automatic: the corrections, often none.
    points: Annotated[list[CalibrationPointInput], Field(max_length=MAX_CALIBRATION_POINTS)]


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

    Version 1 records (manual only, matrices inside ``fit``) are upgraded
    when read."""

    schema_version: Literal[2] = CALIBRATION_SCHEMA_VERSION
    incident_id: str
    method: CalibrationMethod = "manual_correspondences"
    updated_at: datetime
    image_frame: Literal["source_pixels_top_left"] = "source_pixels_top_left"
    #: x along the length from the left goal line, z across the width from
    #: the top touchline, metres; world point (x, 0, z).
    pitch_frame: Literal["pitch_metres_xz"] = "pitch_metres_xz"
    frame: CalibrationFrame
    #: The pitch size the mapping refers to. For an automatic calibration it
    #: may have been measured from the frame (``automatic.dimensions_measured``).
    dimensions: PitchDimensions
    #: Manual: the correspondences the homography is fitted to. Automatic:
    #: the landmarks the user clicked to correct the result.
    points: list[CalibrationPoint]
    homography_pitch_to_image: Matrix3
    homography_image_to_pitch: Matrix3
    #: Lens distortion coefficient; 0 means none.
    lens_k: float = 0.0
    #: Manual only: the fit at save time, without the projected overlay.
    fit: CalibrationFit | None = None
    #: Automatic only: the result at save time (confidence, checks,
    #: warnings), without the projected overlay.
    automatic: HybridCalibration | None = None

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
        return data

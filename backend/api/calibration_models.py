"""Request and stored-record models for manual pitch calibration.

A calibration belongs to one stored incident frame. The client sends only
landmark IDs and the clicked pixels; the backend looks up each landmark's
pitch position, so a client cannot store a mismatched world coordinate.
"""

from __future__ import annotations

from datetime import datetime
from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field

from backend.vision.calibration import (
    CalibrationFit,
    Landmark,
    Marking,
    PitchDimensions,
)

CALIBRATION_SCHEMA_VERSION = 1
MAX_CALIBRATION_POINTS = 64
Finite = Annotated[float, Field(allow_inf_nan=False)]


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


class SaveCalibrationRequest(_Model):
    dimensions: PitchDimensions = PitchDimensions()
    points: Annotated[list[CalibrationPointInput], Field(max_length=MAX_CALIBRATION_POINTS)]


class CalibrationFrame(_Model):
    """The frame the calibration applies to, copied from the incident."""

    video_id: str
    pts: int
    time_exact: str
    frame_index: int
    width: int
    height: int


class CalibrationRecord(_Model):
    schema_version: Literal[1] = CALIBRATION_SCHEMA_VERSION
    incident_id: str
    method: Literal["manual_correspondences"] = "manual_correspondences"
    updated_at: datetime
    image_frame: Literal["source_pixels_top_left"] = "source_pixels_top_left"
    #: x along the length from the left goal line, z across the width from
    #: the top touchline, metres; world point (x, 0, z).
    pitch_frame: Literal["pitch_metres_xz"] = "pitch_metres_xz"
    frame: CalibrationFrame
    dimensions: PitchDimensions
    points: list[CalibrationPoint]
    #: Fit at save time, without the projected overlay geometry.
    fit: CalibrationFit

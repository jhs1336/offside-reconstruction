"""Stored player/ball detections of an incident frame.

The detections themselves (``FrameDetections``) are in the incident frame's
original pixels; the record ties them to the frame they were run on by its
PTS and pixel hash, so a result can never be shown over a different frame.
"""

from __future__ import annotations

from datetime import datetime
from typing import Literal

from pydantic import BaseModel, ConfigDict

from backend.vision.detection import FrameDetections
from backend.vision.detection.classes import DetectionClass

SCHEMA_VERSION = 1


class _Model(BaseModel):
    model_config = ConfigDict(extra="forbid")


class DetectionFrame(_Model):
    pts: int
    time_exact: str
    frame_index: int
    pixel_sha256: str


class DetectionRecord(_Model):
    schema_version: Literal[1] = SCHEMA_VERSION
    incident_id: str
    created_at: datetime
    frame: DetectionFrame
    #: When the calibration whose pitch positions were used was saved;
    #: ``None`` when the frame had no calibration.
    calibration_updated_at: datetime | None = None
    #: When the user last corrected a role (``None``: never).
    corrected_at: datetime | None = None
    result: FrameDetections


class RoleChange(_Model):
    """A person's role as the user says it is."""

    class_name: DetectionClass


class DetectionStatus(_Model):
    """Whether detection can run here, and with which model."""

    available: bool
    #: ``roles``: the fine-tuned detector that tells players, goalkeepers,
    #: referees and others apart; ``pretrained``: COCO weights, people only.
    model: Literal["roles", "pretrained"] | None
    roles: bool
    loaded: bool
    message: str | None = None

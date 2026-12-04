"""Stored 2D body landmarks of the incident frame's detected people."""

from __future__ import annotations

from datetime import datetime
from typing import Literal

from pydantic import BaseModel, ConfigDict

from backend.vision.pose.landmarks import KeypointFormat
from backend.vision.pose.models import FrameLandmarks

LANDMARKS_SCHEMA_VERSION = 1


class _Model(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")


class FrameLandmarkRecord(_Model):
    schema_version: Literal[1] = LANDMARKS_SCHEMA_VERSION
    incident_id: str
    created_at: datetime
    #: The detections used: their record's ``created_at`` and
    #: ``corrected_at``, and the frame's pixel hash.
    detections_created_at: datetime
    detections_corrected_at: datetime | None = None
    pixel_sha256: str
    result: FrameLandmarks


class FrameLandmarkStatus(_Model):
    """``none``: never estimated. ``current``: ``record`` matches the saved
    detections. ``stale``: they changed since; estimate again."""

    state: Literal["none", "current", "stale"]
    record: FrameLandmarkRecord | None = None


class PoseModelEntry(_Model):
    name: str
    keypoint_format: KeypointFormat
    licence: str
    trained_on: str
    #: Network input (width, height).
    input_size: tuple[int, int]
    confidence_threshold: float
    #: The canonical landmarks this model cannot give.
    missing: list[str]
    default: bool
    #: The weights are on disk (otherwise the first use downloads them).
    installed: bool

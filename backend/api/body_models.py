"""Stored 3D body reconstructions of the incident frame's people."""

from __future__ import annotations

from datetime import datetime
from typing import Literal

from pydantic import BaseModel, ConfigDict

from backend.vision.reconstruction.models import Approach, FrameReconstruction

BODIES_SCHEMA_VERSION = 1


class _Model(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")


class BodyRecord(_Model):
    schema_version: Literal[1] = BODIES_SCHEMA_VERSION
    incident_id: str
    created_at: datetime
    #: What the reconstruction was made from: the detections (their
    #: record's times and the frame's pixel hash), the calibration, the 2D
    #: landmarks and ground positions when used.
    detections_created_at: datetime
    detections_corrected_at: datetime | None = None
    pixel_sha256: str
    calibration_updated_at: datetime
    landmarks_created_at: datetime | None = None
    ground_positions_created_at: datetime | None = None
    #: Approach B's neighbouring frames: the tracking run and camera track used.
    tracks_created_at: datetime | None = None
    camera_track_created_at: datetime | None = None
    #: ``all``: everyone in the 3D scene; ``roles``: the offside selection's
    #: passer, attackers and defenders.
    people: Literal["all", "roles"]
    #: Made quickly from this frame alone, before the play was followed, to have
    #: something to look at: no verdict is given on it, and the first bodies made
    #: properly take its place.
    preview: bool = False
    result: FrameReconstruction


class BodyStatus(_Model):
    """``none``: never reconstructed. ``current``: ``record`` matches the
    saved detections and calibration. ``stale``: they changed since."""

    state: Literal["none", "current", "stale"]
    approach: Approach
    record: BodyRecord | None = None
    #: Why it is stale.
    reason: str | None = None


class BodyModelEntry(_Model):
    name: str
    weights: str
    licence: str
    approach: Approach
    default: bool
    #: The weights are in the Hugging Face cache (otherwise the first use
    #: downloads them, once access to the gated repository is granted).
    installed: bool
    #: The vendored code and its packages (the ``body3d`` extra) are there.
    available: bool
    reason: str | None = None

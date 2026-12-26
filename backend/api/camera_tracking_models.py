"""Request and stored-record models for tracking the camera through an
incident's shot (``backend.vision.calibration.camera_tracking``).

The track belongs to one stored incident, is computed in the background
from the incident's source video, and is saved next to the incident as
``camera_track.json``. Frames are named by video frame index and PTS, as
in the incident record.
"""

from __future__ import annotations

from datetime import datetime
from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field

from backend.vision.calibration import ProjectedLandmark, ProjectedMarking
from backend.vision.calibration.camera_tracking.models import CameraTrack, TrackedFrame

from .model_use import ModelUse

CAMERA_TRACK_SCHEMA_VERSION = 1


class _Model(BaseModel):
    model_config = ConfigDict(extra="forbid")


class CameraTrackRequest(_Model):
    #: The incident's source video, opened (``POST /api/incidents/{id}/open``)
    #: and probed.
    video_id: Annotated[str, Field(min_length=1, max_length=64)]
    #: Seconds examined before and after the incident frame.
    before_s: Annotated[float, Field(gt=0, le=15)] = 4.0
    after_s: Annotated[float, Field(gt=0, le=15)] = 4.0
    #: Seconds between keyframes (more are added where the camera moves far).
    keyframe_interval_s: Annotated[float, Field(ge=0.2, le=5)] = 1.0
    #: Anchor the track on the incident's saved calibration. ``False``: track
    #: from the frames around it alone, so that the track is evidence of its
    #: own for calibrating the incident frame again (``incident_track_start``).
    use_saved: bool = True


class CameraTrackRecord(_Model):
    """A saved track. ``track.frames`` holds the camera of every frame of
    the incident's shot within the window (see ``CameraTrack``)."""

    schema_version: Literal[1] = CAMERA_TRACK_SCHEMA_VERSION
    incident_id: str
    created_at: datetime
    video_id: str
    request: CameraTrackRequest
    #: When the incident's saved calibration at the time was saved: the
    #: track's first keyframe unless ``request.use_saved`` is off. ``None``
    #: when there was none and the incident frame was calibrated afresh.
    calibration_updated_at: datetime | None = None
    track: CameraTrack
    #: Which models had a part in it, where the result does not say
    #: (``model_versions``); ``None``: from before this was kept.
    models: list[ModelUse] | None = None


class CameraTrackProgress(_Model):
    #: ``graphics``, ``flow``, ``keyframes`` or ``solve``.
    stage: str
    done: int
    total: int


class CameraTrackStatus(_Model):
    """``none``: never tracked. ``running``: tracking now (``progress``).
    ``done``: ``record`` holds the track. ``failed``: ``error`` says why
    (``record`` keeps any earlier track)."""

    state: Literal["none", "running", "done", "failed"]
    progress: CameraTrackProgress | None = None
    error: str | None = None
    record: CameraTrackRecord | None = None
    #: The incident's calibration was saved again after the track was made,
    #: so the track does not use it.
    stale: bool = False


class TrackedFrameView(_Model):
    """One tracked frame and the pitch drawn through its camera (source
    pixels, lens included), for checking the track by eye."""

    frame: TrackedFrame
    markings: list[ProjectedMarking]
    landmarks: list[ProjectedLandmark]
    goal_frames: list[ProjectedMarking]

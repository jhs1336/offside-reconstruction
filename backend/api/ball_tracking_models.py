"""Request and stored-record models for following the ball through the
frames around an incident (``backend.vision.ball``).

The ball's track belongs to one stored incident, is computed in the
background from the incident's source video, and is saved next to the
incident as ``ball_track.json``: every frame's ball candidates and, for
each frame where the tracker has the ball, where it is and whether it was
detected there or only interpolated or predicted (``BallTrackPoint``).
"""

from __future__ import annotations

from datetime import datetime
from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field

from backend.vision.ball.models import BallFrameDetections, BallTrack, BallTrackPoint

from .model_use import ModelUse

BALL_TRACK_SCHEMA_VERSION = 1


class _Model(BaseModel):
    model_config = ConfigDict(extra="forbid")


class BallTrackRequest(_Model):
    #: The incident's source video, opened and probed.
    video_id: Annotated[str, Field(min_length=1, max_length=64)]
    #: Seconds tracked before and after the incident frame.
    before_s: Annotated[float, Field(ge=0, le=15)] = 4.0
    after_s: Annotated[float, Field(ge=0, le=15)] = 4.0


class BallTrackRecord(_Model):
    schema_version: Literal[1] = BALL_TRACK_SCHEMA_VERSION
    incident_id: str
    created_at: datetime
    video_id: str
    request: BallTrackRequest
    incident_frame_index: int
    #: First frames of new shots inside the window (from the camera track),
    #: or ``None`` when there was no camera track.
    cuts: list[int] | None = None
    #: Whether the people's boxes (from the player tracks) were left out of
    #: the camera-motion estimate.
    people_masked: bool = False
    result: BallTrack
    #: Which models had a part in it, where the result does not say
    #: (``model_versions``); ``None``: from before this was kept.
    models: list[ModelUse] | None = None


class BallTrackProgress(_Model):
    done: int
    total: int


class BallTrackStatus(_Model):
    """As ``PlayerTrackStatus``: ``none``, ``running`` (``progress``),
    ``done`` (``record``) or ``failed`` (``error``; ``record`` keeps any
    earlier track)."""

    state: Literal["none", "running", "done", "failed"]
    progress: BallTrackProgress | None = None
    error: str | None = None
    record: BallTrackRecord | None = None


class BallFrame(_Model):
    """The ball in one frame: the tracker's point (``None`` when it does
    not have the ball there) and the detector's candidates."""

    frame_index: int
    point: BallTrackPoint | None
    candidates: BallFrameDetections | None

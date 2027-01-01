"""Request and response models for the video API.

Times are exact: every frame is identified by its integer PTS in the
stream's time base, which is sent as a numerator/denominator pair.
``time_s`` values are for display only.
"""

from __future__ import annotations

from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field

from backend.vision.video import Rational


class _Model(BaseModel):
    model_config = ConfigDict(extra="forbid")


class LocalPathSource(_Model):
    kind: Literal["local_path"]
    path: Annotated[str, Field(min_length=1, max_length=4096)]


# A discriminated union, so new input kinds (e.g. "upload") can be added
# without changing the endpoint or its callers.
VideoSource = Annotated[LocalPathSource, Field(discriminator="kind")]


class VideoFile(_Model):
    """A video file that can be opened, from the allowed media folders."""

    path: str
    file_name: str
    #: Its folder below the allowed one ("" at its top).
    folder: str
    size_bytes: int


class ChosenVideo(_Model):
    #: ``None``: the dialog was closed without choosing one.
    path: str | None


class RegisterVideoRequest(_Model):
    source: VideoSource


class VideoDetails(_Model):
    """The parts of the probe the frame selection tool needs."""

    width: int
    height: int
    codec_name: str
    pixel_format: str | None
    time_base: Rational
    frame_count: int
    first_pts: int
    last_pts: int
    first_time_s: float
    last_time_s: float
    presented_duration_s: float | None
    measured_frame_rate: float | None
    average_frame_rate: Rational | None
    is_variable_frame_rate: bool
    has_audio: bool
    warnings: list[str]


class VideoSummary(_Model):
    id: str
    status: Literal["probing", "ready", "failed"]
    source_kind: Literal["local_path"]
    file_name: str
    error: str | None
    details: VideoDetails | None


class FramePtsList(_Model):
    """PTS of every decoded frame in presentation order."""

    time_base: Rational
    pts: list[int]


class FrameRef(_Model):
    pts: int
    time_s: float
    #: Position in presentation order, 0 = first frame.
    position: int
    previous_pts: int | None
    next_pts: int | None

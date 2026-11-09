"""Stored incident records: one selected analysis frame and its annotations.

Every timing value here is derived by the backend from the probe and frame
index. The browser only names a video ID and a PTS, so no rounded client
value can enter a record. ``time_exact`` is the exact presentation time as a
fraction ``"numerator/denominator"`` of seconds; ``time_s`` is for display.
"""

from __future__ import annotations

from datetime import datetime
from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field

from backend.vision.video import ProbeTool, Rational, VideoFingerprint

SCHEMA_VERSION = 1
MAX_POINTS = 200
MAX_NOTE = 10_000
MAX_LABEL = 80


class _Model(BaseModel):
    model_config = ConfigDict(extra="forbid")


class VideoRecord(_Model):
    #: Stable content-based ID (see backend/vision/video/fingerprint.py).
    video_id: str
    source_path: str
    file_name: str
    size_bytes: int
    #: File modification time when the incident was stored, in ns.
    modified_time_ns: int
    fingerprint: VideoFingerprint
    container_format: str
    codec_name: str
    pixel_format: str | None
    width: int
    height: int
    stream_index: int
    probe_tool: ProbeTool


class TimingRecord(_Model):
    #: Presentation timestamp of the frame, in ``time_base`` units.
    pts: int
    time_base: Rational
    #: Exact presentation time in seconds as "numerator/denominator".
    time_exact: str
    time_s: float
    #: Position in presentation order among decoded frames, 0 = first frame.
    frame_index: int
    frame_count: int
    stream_start_pts: int | None
    first_frame_pts: int
    measured_frame_rate: float | None
    is_variable_frame_rate: bool


class FrameImageRecord(_Model):
    file: Literal["frame.png"] = "frame.png"
    format: Literal["png"] = "png"
    width: int
    height: int
    #: SHA-256 of the decoded RGB pixels (see images.pixel_sha256).
    pixel_sha256: str


class AnnotationPointInput(_Model):
    label: Annotated[str, Field(max_length=MAX_LABEL)] = ""
    #: Original-video pixel coordinates, origin at the top-left corner.
    x: Annotated[float, Field(allow_inf_nan=False)]
    y: Annotated[float, Field(allow_inf_nan=False)]


class AnnotationPoint(AnnotationPointInput):
    id: str
    created_at: datetime
    source: Literal["manual"] = "manual"


class AnnotationsInput(_Model):
    note: Annotated[str, Field(max_length=MAX_NOTE)] = ""
    points: Annotated[list[AnnotationPointInput], Field(max_length=MAX_POINTS)] = []


class Annotations(_Model):
    note: str = ""
    points: list[AnnotationPoint] = []
    updated_at: datetime
    coordinate_frame: Literal["source_pixels_top_left"] = "source_pixels_top_left"


class IncidentRecord(_Model):
    schema_version: Literal[1] = SCHEMA_VERSION
    id: str
    created_at: datetime
    selection_method: Literal["manual_frame_selection"] = "manual_frame_selection"
    video: VideoRecord
    timing: TimingRecord
    frame_image: FrameImageRecord
    annotations: Annotations


class CreateIncidentRequest(_Model):
    video_id: Annotated[str, Field(min_length=1, max_length=64)]
    pts: int
    annotations: AnnotationsInput = AnnotationsInput()


class IncidentSummary(_Model):
    id: str
    created_at: datetime
    file_name: str
    pts: int
    time_s: float
    frame_index: int
    note_preview: str
    point_count: int


class IncidentVerification(_Model):
    """Result of reopening a stored incident against its source video."""

    status: Literal["probing", "matches", "mismatch", "failed"]
    video_id: str | None
    #: True when the reopened file's content ID equals the stored video ID.
    same_video: bool
    #: True when re-decoding the stored PTS gives identical pixels.
    same_pixels: bool | None
    #: Frame index of the stored PTS in the reopened video.
    frame_index: int | None
    messages: list[str]

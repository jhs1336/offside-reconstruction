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

from .verdict_models import Decision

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


class CandidateReceiver(_Model):
    """Whom the scan thought the pass was for (``passes.linking``)."""

    #: Their box in the suggested frame, or in one beside it when they were not
    #: found in that very frame.
    box: tuple[float, float, float, float]
    probability: float
    angle_deg: float = 0.0
    miss_m: float = 0.0


class CandidateRecord(_Model):
    """The touch an incident was made from (a pass scan's suggestion,
    ``backend.vision.passes``), as it was when the user confirmed it."""

    scan_id: str
    touch_id: str
    #: The frame the scan suggested, and how sure it was.
    suggested_frame_index: int
    suggested_pts: int | None = None
    confidence: float
    kind: str
    part: str | None = None
    #: The frame chosen minus the one suggested (frames): 0 when the user
    #: kept the suggestion.
    offset_frames: int = 0
    #: Stage 2 (``passes.refine``), when the touch was refined: stage 1's
    #: frame, the frames it listed (most likely first), and the
    #: probability it gave the frame chosen (``None``: outside its window).
    stage1_frame_index: int | None = None
    candidate_frames: list[int] = []
    chosen_probability: float | None = None
    #: The ball's centre in the frame chosen, and how the scan had it
    #: (``passes.models.RefinedFrame``; one it did not see is not kept).
    ball: tuple[float, float] | None = None
    ball_source: Literal["detected", "weak"] | None = None
    #: ``None``: nobody in view, or from before this was kept.
    receiver: CandidateReceiver | None = None


class CandidateInput(_Model):
    scan_id: Annotated[str, Field(min_length=1, max_length=64)]
    touch_id: Annotated[str, Field(min_length=1, max_length=64)]


class IncidentRecord(_Model):
    schema_version: Literal[1] = SCHEMA_VERSION
    id: str
    created_at: datetime
    #: ``automatic_candidate_confirmed``: the user chose the frame from a
    #: touch the pass scan found (``candidate``).
    selection_method: Literal["manual_frame_selection", "automatic_candidate_confirmed"] = "manual_frame_selection"
    candidate: CandidateRecord | None = None
    video: VideoRecord
    timing: TimingRecord
    frame_image: FrameImageRecord
    annotations: Annotations


class CreateIncidentRequest(_Model):
    video_id: Annotated[str, Field(min_length=1, max_length=64)]
    pts: int
    annotations: AnnotationsInput = AnnotationsInput()
    #: The scan's touch the frame was chosen from, if any.
    candidate: CandidateInput | None = None


class IncidentSummary(_Model):
    id: str
    created_at: datetime
    file_name: str
    pts: int
    time_s: float
    frame_index: int
    note_preview: str
    point_count: int
    selection_method: Literal["manual_frame_selection", "automatic_candidate_confirmed"] = "manual_frame_selection"
    #: What the user decided; ``None``: nothing yet.
    decision: Decision | None = None
    #: What the user called its project; ``None``: nothing.
    name: str | None = None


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

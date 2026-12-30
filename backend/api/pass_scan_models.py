"""Request and stored-record models for scanning a video for touches
(``backend.vision.passes``): every moment a player touches the ball in the
whole video or a stretch of it, before any incident exists.

A scan belongs to a video (by its content ID), is computed in the
background chunk by chunk, and is stored under
``data/videos/<video_id>/pass_scans/<scan_id>/``: ``scan.json`` (what was
asked, how far it got) and one ``chunks/<first frame>.json`` per chunk
done (``ScanChunk``).
"""

from __future__ import annotations

from datetime import datetime
from typing import Annotated, Any, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

from backend.vision.passes.models import PassRecord, TouchRecord

PASS_SCAN_SCHEMA_VERSION = 1


class _Model(BaseModel):
    model_config = ConfigDict(extra="forbid")


class PassScanRequest(_Model):
    #: The stretch to scan, by PTS (both included); both ``None``: the
    #: whole video.
    start_pts: int | None = None
    end_pts: int | None = None
    #: Also look at the players around each break (slower, better).
    players: bool = True


class PassScanRecord(_Model):
    schema_version: Literal[1] = PASS_SCAN_SCHEMA_VERSION
    id: str
    video_id: str
    file_name: str
    created_at: datetime
    request: PassScanRequest
    first_frame_index: int
    last_frame_index: int
    chunk_frames: int
    #: The settings, detectors and touch model, for provenance.
    settings: dict = {}
    #: First frames of the chunks done, in order.
    done: list[int] = []
    finished_at: datetime | None = None
    warnings: list[str] = []

    @model_validator(mode="before")
    @classmethod
    def _of_a_stop(cls, data: Any) -> Any:
        """For two days a search could start from where the user had stopped;
        those made then say where."""
        if not isinstance(data, dict):
            return data
        data = {k: v for k, v in data.items() if k != "focus_frame_index"}
        if isinstance(data.get("request"), dict):
            data["request"] = {k: v for k, v in data["request"].items() if k not in ("focus_pts", "instead")}
        return data


class PassScanProgress(_Model):
    #: Frames of the scan's range done (whole chunks), and in all.
    done_frames: int
    total_frames: int
    #: What the current chunk is doing: ``actions`` (the spotter), ``ball``, ``people`` or ``passes``
    #: (following everyone to whoever has the ball next), and how far.
    stage: str | None = None
    stage_done: int = 0
    stage_total: int = 0
    #: How much of the whole search is done (0 to 1), the current chunk's
    #: part too (``None``: not running, or the models are still being loaded).
    share: float | None = None
    #: Estimated seconds left, from how long this run has taken so far.
    remaining_s: float | None = None


ScanState = Literal["running", "stopping", "stopped", "done", "failed"]


class PassScanSummary(_Model):
    id: str
    state: ScanState
    created_at: datetime
    first_frame_index: int
    last_frame_index: int
    first_time_s: float | None = None
    last_time_s: float | None = None
    whole_video: bool
    progress: PassScanProgress
    touches: int
    shown: int
    #: Likely passes among them (``None``: scanned before they were looked
    #: for, or without the players).
    passes: int | None = None
    error: str | None = None


class PassScanStatus(_Model):
    scan: PassScanSummary
    record: PassScanRecord
    #: Every touch found so far, in time order.
    touches: list[TouchRecord]
    #: Every pass found so far, in time order: who played it, whom it was
    #: likely for, the ball's way there and how sure (``None``: as above).
    passes: list[PassRecord] | None = None
    #: First frames of new shots found so far.
    cuts: list[int] = []
    #: Stretches left out as close-ups (first and last frame).
    close_ups: list[tuple[int, int]] = []


class PassScanList(_Model):
    scans: list[PassScanSummary]
    #: How long a frame took in the last searches of this video (``None``: none
    #: tell), for saying beforehand how long one will.
    seconds_per_frame: float | None = None


class DeleteScanResult(_Model):
    deleted: Annotated[str, Field(min_length=1)]

"""Touches found in a stretch of video, as the app stores and shows them.

Frame indices are positions in the video; ``contact_time`` is in the same
units but continuous (12.3: a third of the way from frame 12 to 13).
Image points are source pixels of the touch's frame.
"""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict

SCHEMA_VERSION = 1

Box = tuple[float, float, float, float]


class _Model(BaseModel):
    model_config = ConfigDict(extra="forbid")


class TouchRecord(_Model):
    #: ``t<frame_index>``: unique within a scan.
    id: str
    #: The contact frame (``frame_source`` says which estimate gave it).
    frame_index: int
    pts: int | None = None
    time_s: float | None = None
    contact_time: float
    frame_source: Literal["trajectory", "interaction", "spotter"]
    #: The trajectory's own contact frame (where the ball's paths meet);
    #: ``None`` for a touch the ball-action spotter found alone.
    trajectory_frame_index: int | None = None
    #: Where the ball's paths meet (or the ball nearest a spotter touch;
    #: ``None`` when none was seen).
    point: tuple[float, float] | None = None
    #: How likely a player's touch (``passes.scoring``); ``shown`` when at
    #: least the display threshold.
    confidence: float
    shown: bool
    kind: Literal["pass", "touch"]
    #: No detections before it (the ball appeared, already moving).
    onset: bool = False
    #: Who touched it and with what, when someone was near.
    part: str | None = None
    toucher_box: Box | None = None
    #: The toucher's nearest part's distance from the contact (body heights).
    distance: float | None = None
    speed_in_ms: float | None = None
    speed_out_ms: float | None = None
    angle_deg: float = 0.0
    gain: float = 0.0
    #: The ball-action spotter's action there (PASS, CROSS, DRIVE...), when
    #: sure enough, and its "any action" score (``passes.spotter``).
    action: str | None = None
    spotter_score: float | None = None


class SpotterRecord(_Model):
    """The spotter's probabilities for every frame of a chunk."""

    first_frame_index: int
    #: Column names: BACKGROUND, then the actions.
    columns: list[str]
    probs: list[list[float]]


class ScanChunk(_Model):
    """One stretch of a scan, saved as soon as it is done."""

    schema_version: Literal[1] = SCHEMA_VERSION
    first_frame_index: int
    last_frame_index: int
    touches: list[TouchRecord]
    #: First frames of new shots found in the stretch.
    cuts: list[int] = []
    detected_balls: int = 0
    #: Frames where the people were detected (around the breaks).
    people_frames: int = 0
    elapsed_s: float | None = None
    warnings: list[str] = []
    #: The ball-action spotter's scores (``None``: it did not run).
    spotter: SpotterRecord | None = None

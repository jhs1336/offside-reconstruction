"""Touches found in a stretch of video, as the app stores and shows them.

Frame indices are positions in the video; ``contact_time`` is in the same
units but continuous (12.3: a third of the way from frame 12 to 13).
Image points are source pixels of the touch's frame.
"""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, model_validator

SCHEMA_VERSION = 1

Box = tuple[float, float, float, float]


class _Model(BaseModel):
    model_config = ConfigDict(extra="forbid")


class RefinedFrame(_Model):
    """One frame of a candidate's window (``passes.refine``)."""

    frame_index: int
    #: How likely this is the contact frame (the window's sum to 1).
    probability: float
    #: The ball's centre and how it was found: ``detected`` (the
    #: tracker's), ``weak`` (a weak candidate on the fitted path) or
    #: ``path`` (where the fitted path puts it; not seen).
    ball: tuple[float, float] | None = None
    ball_source: Literal["detected", "weak", "path"] | None = None
    #: The toucher in this frame, their part nearest the ball, that part's
    #: nearest keypoint, and its distance from the ball (body heights).
    toucher_box: Box | None = None
    part: str | None = None
    part_point: tuple[float, float] | None = None
    distance: float | None = None
    #: How likely the ball's path breaks in this frame (``None``: unknown).
    break_probability: float | None = None
    #: The ball-action spotter's "any action" score here.
    spotter: float | None = None


class RefinementRecord(_Model):
    """Stage 2: every frame of the window around a candidate, ranked."""

    first_frame_index: int
    last_frame_index: int
    frames: list[RefinedFrame]
    #: The frames to step through, most likely first (together at least
    #: the coverage, at most a few).
    candidates: list[int]
    #: The most likely moment of the ball's break (frames, continuous).
    contact_time: float | None = None
    #: Weak candidates taken as the ball.
    weak_detections: int = 0
    #: Where the frame model's weights come from.
    model: str = ""


class TouchRecord(_Model):
    #: ``t<frame_index>`` (stage 1's frame): unique within a scan.
    id: str
    #: The contact frame (``frame_source`` says which estimate gave it;
    #: ``refined``: stage 2's most likely frame).
    frame_index: int
    pts: int | None = None
    time_s: float | None = None
    contact_time: float
    frame_source: Literal["trajectory", "interaction", "spotter", "refined"]
    #: Stage 1's frame, when stage 2 moved it (or kept it).
    stage1_frame_index: int | None = None
    refinement: RefinementRecord | None = None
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
    #: How likely it is a pass, and whether enough to be offered as one: the
    #: ``PassRecord``'s confidence, or this touch's own when it looks like a pass
    #: (``kind``), whatever was seen to come of it. ``None``: scanned before that
    #: was looked at, or without the players.
    pass_confidence: float | None = None
    likely_pass: bool | None = None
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


class PassPerson(_Model):
    """Someone who plays a pass, or may get it, followed through its flight."""

    #: Their box when the ball is played (``None``: not in view then), and at
    #: the last frame of the flight they were looked at in.
    box: Box | None
    last_box: Box
    last_frame_index: int
    #: One of the two kits in view (``None``: neither, or not told apart). The
    #: numbers hold within one pass only; the shirt's colour is what to show.
    team: Literal[0, 1] | None = None
    colour: str | None = None


class ReceiverOption(_Model):
    """A team-mate the pass may be for (``passes.receiver``)."""

    person: PassPerson
    probability: float
    #: Between the way the ball leaves and the way to them (degrees); how near
    #: the two come if both go on as they do; how far apart they are when the
    #: ball is last seen (rough metres, by the people's size).
    angle_deg: float
    miss_m: float
    now_m: float


class BallPoint(_Model):
    frame_index: int
    #: The ball's centre as detected, in that frame's pixels; and in those of
    #: the frame the pass is played in, the camera's motion taken out.
    point: tuple[float, float]
    at_contact: tuple[float, float]


class PassRecord(_Model):
    """A pass: a touch whose ball went on to someone else (``passes.linking``)."""

    #: ``p<frame>`` for the touch ``t<frame>`` it starts with.
    id: str
    touch_id: str
    #: When it is played, and the last frame of the ball's flight watched.
    frame_index: int
    pts: int | None = None
    time_s: float | None = None
    end_frame_index: int
    end_time_s: float | None = None
    #: ``received``: a team-mate had the ball next; ``opponent``: one of the
    #: others did; ``unseen``: nobody was seen to get it.
    outcome: Literal["received", "opponent", "unseen"]
    #: How likely it is a pass; ``shown`` when worth listing first.
    confidence: float
    shown: bool
    passer: PassPerson
    #: Who got it, or whom it was most likely for (``None``: nobody in view).
    receiver: PassPerson | None = None
    receiver_probability: float | None = None
    #: The likeliest team-mates, and the chance that it was for nobody in view.
    options: list[ReceiverOption] = []
    nobody: float | None = None
    #: Where the ball was detected on its way (never where it was guessed).
    ball: list[BallPoint] = []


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
    #: The passes among them (``None``: scanned before they were looked for,
    #: or without the players).
    passes: list[PassRecord] | None = None
    #: First frames of new shots found in the stretch.
    cuts: list[int] = []
    #: Stretches (first and last frame) not searched: close-ups, where nobody
    #: is the size of a player in play.
    close_ups: list[tuple[int, int]] = []
    detected_balls: int = 0
    #: Frames where the people were detected (around the breaks).
    people_frames: int = 0
    elapsed_s: float | None = None
    warnings: list[str] = []
    #: The ball-action spotter's scores (``None``: it did not run).
    spotter: SpotterRecord | None = None

    @model_validator(mode="before")
    @classmethod
    def _of_a_stop(cls, data: Any) -> Any:
        """For two days a chunk could be searched in part, from where the user
        had stopped, and said which part."""
        return {k: v for k, v in data.items() if k != "searched"} if isinstance(data, dict) else data

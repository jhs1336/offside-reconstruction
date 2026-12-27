"""The offside estimate of an incident as the API returns it and the final
scene keeps it: the result in effect, the user's corrections in it, and the
system's own estimate beside it."""

from __future__ import annotations

from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

from backend.vision.offside import EligiblePart, OffsideInputs, OffsideResult
from backend.vision.reconstruction.models import Approach

from .selection_models import Finite, ImagePoint, MeasuredBodies

CorrectionKind = Literal["attack_team", "attack_direction", "opponents_out_of_view", "ball", "role", "placement",
                         "added_person", "second_last", "counted", "bodies", "body_part", "boundary"]


class _Model(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")


class AppliedCorrection(_Model):
    """Something the user set that the estimate rests on, in words."""

    kind: CorrectionKind
    #: The person it is about, or ``ball``.
    key: str | None = None
    text: str


class PartChoice(_Model):
    key: str
    part: EligiblePart
    image: ImagePoint | None = None


class OffsideChoices(_Model):
    """The user's corrections of the calculation that are in effect."""

    second_last: str | None = None
    #: Opponents who count for the line, or do not, by the user.
    counted: dict[str, bool] = {}
    bodies: MeasuredBodies | None = None
    parts: list[PartChoice] = []
    boundary_x_m: float | None = None


class OffsideEstimate(_Model):
    inputs: OffsideInputs
    result: OffsideResult | None = None
    #: What it took from the user because the system could not tell.
    notes: list[str] = []


class OffsideStatus(_Model):
    """``unavailable``: ``reason`` says what is missing (detections, a
    calibration). ``ready``: ``inputs`` says what was measured, or that the
    attack is not chosen; ``result`` is then ``None``."""

    state: Literal["ready", "unavailable"]
    reason: str | None = None
    #: The estimate in effect, with the user's corrections.
    inputs: OffsideInputs | None = None
    result: OffsideResult | None = None
    #: The corrections in it (none: it is the system's own).
    corrections: list[AppliedCorrection] = []
    choices: OffsideChoices = OffsideChoices()
    #: The system's own estimate, without any of them; ``None`` when there
    #: are none (``inputs`` and ``result`` are it).
    automatic: OffsideEstimate | None = None
    #: The current reconstructions people can be measured on.
    available_bodies: list[Approach] = []


class SecondLastChange(BaseModel):
    model_config = ConfigDict(extra="forbid")
    key: str


class CountsChange(BaseModel):
    """Whether an opponent counts for the line: someone who left the pitch
    without the referee's leave does, someone off it with that leave does not."""

    model_config = ConfigDict(extra="forbid")
    counts: bool


class BodiesChange(BaseModel):
    model_config = ConfigDict(extra="forbid")
    bodies: MeasuredBodies


class PartChange(BaseModel):
    model_config = ConfigDict(extra="forbid")
    part: EligiblePart
    #: Its most forward point, marked on the frame.
    image: ImagePoint | None = None


class BoundaryChange(BaseModel):
    """Where the boundary goes: a world ``x``, or a point on the pitch
    clicked in the image that it goes through."""

    model_config = ConfigDict(extra="forbid")
    x_m: Annotated[Finite, Field(ge=0)] | None = None
    image: ImagePoint | None = None

    @model_validator(mode="after")
    def _one(self) -> BoundaryChange:
        if (self.x_m is None) == (self.image is None):
            raise ValueError("Give x_m or image.")
        return self

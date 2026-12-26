"""What the user decided about an incident (``verdict.json``), and the answer
they had in front of them when they did."""

from __future__ import annotations

from datetime import datetime
from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field

from backend.vision.offside.models import BodyApproach, Classification

#: ``unclear``: too close to call.
Decision = Literal["offside", "onside", "unclear"]
Note = Annotated[str, Field(max_length=2000)]


class _Model(BaseModel):
    model_config = ConfigDict(extra="forbid")


class DecidedOn(_Model):
    """One attacker's part of an answer."""

    key: str
    margin_m: float
    #: 95% of the time within this of it.
    range_m: float
    classification: Classification
    line_goal_distance_m: float
    #: The bodies measured on; ``None``: where people stand.
    approach: BodyApproach | None


class VerdictRecord(_Model):
    schema_version: Literal[1] = 1
    incident_id: str
    decided_at: datetime
    decision: Decision
    #: Why, in the user's words.
    note: Note = ""
    answer: DecidedOn


class VerdictChange(_Model):
    decision: Decision
    note: Note = ""
    #: The attacker it is about.
    about: Annotated[str, Field(min_length=1, max_length=64)]


class VerdictStatus(_Model):
    #: ``None``: not decided yet.
    verdict: VerdictRecord | None = None
    #: What the answer says of the same attacker now; ``None``: it does not
    #: measure them any more, or nothing is decided.
    now: DecidedOn | None = None
    #: The answer is another one than was decided on.
    changed: bool = False

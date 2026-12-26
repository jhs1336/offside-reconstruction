"""What the user has told the app about an incident that the analysis does not
rest on (``workspace.json``): what they call everyone, and how far they have
been through the steps. It is kept with the incident, so that any browser,
and a copy on another computer, opens it as it was left.
"""

from __future__ import annotations

from datetime import datetime
from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field

#: A person's key (``det_003``, ``man_001``), or ``team0`` and ``team1``.
NameKey = Annotated[str, Field(min_length=1, max_length=64)]
GivenName = Annotated[str, Field(max_length=200)]
Keys = Annotated[list[NameKey], Field(max_length=1000)]
#: The steps, counted from 0 (the moment) to 5 (offside).
StepNumber = Annotated[int, Field(ge=1, le=5)]
Flights = Annotated[list[Literal["bodies", "offside"]], Field(max_length=2)]


class _Model(BaseModel):
    model_config = ConfigDict(extra="forbid")


class WorkspaceRecord(_Model):
    schema_version: Literal[1] = 1
    incident_id: str
    updated_at: datetime
    #: Only those the user gave.
    names: Annotated[dict[NameKey, GivenName], Field(max_length=1000)] = {}
    #: The furthest step the user went on to.
    confirmed: StepNumber = 1
    #: They went on without bodies.
    skipped_bodies: bool = False
    #: The chosen frame is right, whatever touch was found near it.
    moment_kept: bool = False
    #: People the app has already made referees by itself, so that it does not
    #: do so again after the user has changed one back.
    referees: Keys = []
    #: Results to be shown by flying into the 3D that have not been yet.
    flights: Flights = []
    #: Following the play was stopped: it goes on only when asked to.
    held: bool = False


class WorkspaceChange(_Model):
    """What changed; everything left out stays as it is."""

    #: Added to those there are. ``null`` or empty: back to what it was called.
    names: Annotated[dict[NameKey, GivenName | None], Field(max_length=1000)] | None = None
    confirmed: StepNumber | None = None
    skipped_bodies: bool | None = None
    moment_kept: bool | None = None
    referees: Keys | None = None
    flights: Flights | None = None
    held: bool | None = None

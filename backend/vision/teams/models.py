"""Team classification results.

A classification covers one set of people: the detections of one frame
(members keyed by detection ID) or the tracks of one tracking run (keyed
by track ID). It holds the two **kits** found (team 0, "Team A", and team
1, "Team B") and every **member** with their team, or no team and why.

Team numbers mean "this kit" within one classification only: team A of the
incident frame and team A of the tracks need not be the same team. Which
team attacks is the user's call.
"""

from __future__ import annotations

from datetime import datetime
from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field

from ..detection.classes import DetectionClass
from ..detection.models import BoundingBox

SCHEMA_VERSION = 1

TeamId = Literal[0, 1]
TEAM_LABELS: tuple[str, str] = ("Team A", "Team B")

#: Why a member has no team from the kits: not a player (a referee or
#: other person), a goalkeeper (their kit matches neither team), no
#: clothing colour (box too small or off the frame), farther than the
#: outlier limit from both kits, or too few players to find two kits.
NoTeamReason = Literal["not_player", "goalkeeper", "no_colour", "outlier", "too_few"]


class _Model(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")


class TeamKit(_Model):
    team: TeamId
    label: str
    #: The kit's colour for display ("#rrggbb"): the median of its fitted
    #: members' shirt colours.
    colour: str | None
    #: Members in this team (including those put there by hand), and how
    #: many of them shaped the kit.
    members: int
    fitted: int


class TeamSegment(_Model):
    """Part of a track with one automatic team, from its first to its last
    frame described in that team (video frame indices)."""

    first_frame: int
    last_frame: int
    team: TeamId


class FrameOdds(_Model):
    """How surely a track's team is known in one frame: the log-odds of team
    0 (negative: team 1), from the whole track (``steady``)."""

    frame: int
    odds: float


class TeamMember(_Model):
    #: The detection's ID, or the track's ID as text.
    key: str
    #: The person's role when classified (for a track, its voted role).
    class_name: DetectionClass
    team: TeamId | None
    #: ``corrected`` when the user set the team (or no team) by hand.
    source: Literal["automatic", "corrected"] = "automatic"
    #: The team the kits alone give, whatever was set by hand; ``None``
    #: with ``reason`` saying why.
    automatic_team: TeamId | None = None
    reason: NoTeamReason | None = None
    #: How much nearer the own kit is than the other: 0 (equally near both)
    #: to 1 (``classify``); ``None`` without kits or colour.
    margin: Annotated[float, Field(ge=0, le=1)] | None = None
    #: The automatic team is a close call (low margin, or the two kits
    #: are much alike); worth checking.
    uncertain: bool = False
    #: Distance (weighted Hellinger, 0 to 1) to team 0's and team 1's kit.
    distances: tuple[float, float] | None = None
    #: Whether this member shaped the kits.
    fitted: bool = False
    #: The member's shirt colour ("#rrggbb").
    colour: str | None = None
    #: The clothing-colour feature (``colours``), kept so the teams can be
    #: refitted after a correction without the images.
    feature: list[float] | None = None
    #: A detection's box, in source pixels (frame classifications).
    box: BoundingBox | None = None
    #: A track's frames whose colours were described (track classifications).
    observations: int | None = None
    #: A track's automatic team along it, in runs of frames. More than one
    #: run: the colours changed team part-way, most likely because the
    #: tracker switched to a player of the other team. ``team`` (and
    #: ``automatic_team``) is the team of most of the track.
    segments: list[TeamSegment] | None = None
    #: How likely a track's team is right, by how often such a team was on
    #: annotated matches (``steady.chance_right``), and its odds frame by
    #: frame. ``None``: a frame's member, or a result from before these.
    chance: Annotated[float, Field(ge=0, le=1)] | None = None
    along: list[FrameOdds] | None = None
    #: The detection's or track's score.
    confidence: float | None = None


class TeamMethod(_Model):
    features: str = "clothing colour histograms (shirt and shorts, grass removed)"
    clustering: str = "k-means, two clusters"
    #: ``colours.ColourSettings`` and ``classify.TeamSettings``.
    colour_settings: dict
    team_settings: dict
    #: Whether segmentation masks limited the clothing pixels, for how many members.
    masked: int = 0


class TeamClassification(_Model):
    schema_version: Literal[1] = SCHEMA_VERSION
    created_at: datetime
    method: TeamMethod
    #: The two kits, team 0 first; empty when too few players were seen.
    teams: list[TeamKit]
    members: list[TeamMember]
    #: Distance between the two kits (0 to 1).
    separation: float | None = None
    #: The two kits are so alike that the split may be wrong.
    one_kit: bool = False
    warnings: list[str] = []
    elapsed_s: Annotated[float, Field(ge=0)] = 0.0

    def member(self, key: str) -> TeamMember | None:
        return next((m for m in self.members if m.key == key), None)

    def teams_of(self) -> dict[str, TeamId | None]:
        return {m.key: m.team for m in self.members}

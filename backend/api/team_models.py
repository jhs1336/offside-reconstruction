"""Stored team classifications of an incident (``backend.vision.teams``).

Two classifications, each beside the incident:

- ``teams.json``: the incident frame's detections, member by detection ID,
  tied to the detections they were made from (their ``created_at`` and
  ``corrected_at``), so a classification of older detections is known to
  be stale;
- ``player_track_teams.json``: the tracks around the incident, member by
  track ID, made by the tracking job and tied to that run's tracks.

Teams set by hand are members with ``source: "corrected"``.
"""

from __future__ import annotations

from datetime import datetime
from typing import Literal

from pydantic import BaseModel, ConfigDict

from backend.vision.teams import TeamClassification, TeamId

TEAMS_SCHEMA_VERSION = 1


class _Model(BaseModel):
    model_config = ConfigDict(extra="forbid")


class FrameTeamRecord(_Model):
    schema_version: Literal[1] = TEAMS_SCHEMA_VERSION
    incident_id: str
    #: When the teams were last classified or corrected.
    created_at: datetime
    #: The detections classified: their record's ``created_at`` and
    #: ``corrected_at`` (role corrections), and the frame's pixel hash.
    detections_created_at: datetime
    detections_corrected_at: datetime | None = None
    pixel_sha256: str
    #: When the user last set a team by hand (``None``: never).
    corrected_at: datetime | None = None
    result: TeamClassification


class FrameTeamStatus(_Model):
    """``none``: never classified. ``current``: ``record`` matches the saved
    detections. ``stale``: the detections changed since (detected again,
    or a role corrected), so classify again (corrections carry over)."""

    state: Literal["none", "current", "stale"]
    record: FrameTeamRecord | None = None


class TrackTeamRecord(_Model):
    schema_version: Literal[1] = TEAMS_SCHEMA_VERSION
    incident_id: str
    created_at: datetime
    #: The tracking run classified (``PlayerTrackRecord.created_at``).
    tracks_created_at: datetime
    corrected_at: datetime | None = None
    result: TeamClassification


class TeamChange(_Model):
    """A person's team as the user says it is; ``None``: in neither team."""

    team: TeamId | None

"""A second opinion on a frame's teams, from the frames around it.

One frame's colours are sometimes a close call: a small, half-hidden or
badly lit player. The same player's track saw them for seconds, so the
team their track has at this frame settles it
(docs/experiments/team-classification.md, "The incident frame helped by
the tracks"). Only close calls are touched: where one frame's kits are
clear it is as good as the track, which can switch players.

The two classifications number their teams on their own, so they are
matched first, on the players the frame is sure of.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass

from .classify import DEFAULT_TEAMS
from .models import TeamClassification, TeamMember

#: The two classifications are the same two teams when at least this many of
#: the frame's sure players, and this share of them, agree on the numbering.
MIN_AGREEING = 3
MIN_AGREEING_SHARE = 0.8


@dataclass(frozen=True)
class TrackTeam:
    """The team a person's track gives them in the frame."""

    team: int
    #: The track keeps one team all through, and not by a close call.
    sure: bool


def team_at(member: TeamMember | None, frame_index: int) -> int | None:
    """A track's team in a frame: the user's, else the one its colours give
    around that frame."""
    if member is None:
        return None
    if member.source == "corrected":
        return member.team
    for segment in member.segments or ():
        if segment.first_frame <= frame_index <= segment.last_frame:
            return segment.team
    return member.automatic_team


def _sure(member: TeamMember) -> bool:
    if member.source == "corrected":
        return True
    return len(member.segments or ()) <= 1 and (member.margin or 0.0) >= DEFAULT_TEAMS.uncertain_margin


def settle_close_calls(frame: TeamClassification, tracks: TeamClassification, track_of: Mapping[str, int],
                       frame_index: int) -> dict[str, TrackTeam]:
    """The team of each of the frame's close calls whose track knows it, by
    member key. ``track_of``: the track each member is on. Empty when the two
    classifications cannot be matched."""
    seen = {m.key: m for m in tracks.members}
    along = {m.key: team_at(seen.get(str(track_of[m.key])), frame_index) for m in frame.members if m.key in track_of}
    same = swapped = 0
    for m in frame.members:
        if m.team is not None and not m.uncertain and along.get(m.key) is not None:
            same += along[m.key] == m.team
            swapped += along[m.key] != m.team
    most = max(same, swapped)
    if most < MIN_AGREEING or most < MIN_AGREEING_SHARE * (same + swapped):
        return {}
    flip = swapped > same
    out = {}
    for m in frame.members:
        team = along.get(m.key)
        if m.uncertain and m.source == "automatic" and team is not None:
            out[m.key] = TrackTeam(1 - team if flip else team, _sure(seen[str(track_of[m.key])]))
    return out

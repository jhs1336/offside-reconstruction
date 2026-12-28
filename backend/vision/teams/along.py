"""A second opinion on a frame's teams, from the frames around it.

One frame's colours are sometimes wrong, or a close call: a small,
half-hidden or badly lit player. The same player's track saw them for
seconds, so the team their track has at this frame settles it
(docs/experiments/team-classification.md, "The incident frame helped by the
tracks"):

- everyone's, where the track is sure at this frame (``steady.SURE_ODDS``);
- a close call's, and that of someone the frame gives no team, also where it
  is not;
- never one the user set.

Where a sure track and a frame that was sure too disagree, the track is
taken, as it is right more often, but the team stays marked for the user to
check. Tracks from before their odds were kept settle close calls only.

The two classifications number their teams on their own, so they are
matched first, on the players the frame is sure of.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass

from .assign import TEAM_ROLES
from .classify import DEFAULT_TEAMS, chance_by_margin
from .models import TeamClassification, TeamMember
from .steady import SURE_ODDS, chance_right

#: The two classifications are the same two teams when at least this many of
#: the frame's sure players, and this share of them, agree on the numbering.
#: Less is asked of tracks with odds: where the two disagree most, it is the
#: frame that went wrong, and needs them most.
MIN_AGREEING = 3
MIN_AGREEING_SHARE = 0.6
MIN_AGREEING_SHARE_NO_ODDS = 0.8
#: How often the team someone was given was right (GSR ``valid``) where the
#: frame was a close call and the track not sure either, and where a sure track
#: overruled a frame that was sure too.
UNSURE_RIGHT = 0.76
OVERRULED_RIGHT = 0.93


@dataclass(frozen=True)
class TrackTeam:
    """The team a person's track gives them in the frame."""

    team: int
    #: Nothing is left to check: the track is sure of it, and the frame did
    #: not surely say the other.
    sure: bool
    #: How likely it is right (``None``: tracks from before that was kept).
    chance: float | None = None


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


def odds_at(member: TeamMember, frame_index: int) -> float | None:
    """How surely, in log-odds of either team, at the described frame nearest
    this one (``None``: not kept)."""
    if not member.along:
        return None
    return abs(min(member.along, key=lambda a: abs(a.frame - frame_index)).odds)


def sure_at(member: TeamMember, frame_index: int) -> bool:
    """Whether a track's team at a frame needs no second look."""
    if member.source == "corrected":
        return True
    odds = odds_at(member, frame_index)
    if odds is not None:
        return odds >= SURE_ODDS
    return len(member.segments or ()) <= 1 and (member.margin or 0.0) >= DEFAULT_TEAMS.uncertain_margin


def chance_of(member: TeamMember | None, settled: TrackTeam | None) -> float | None:
    """How likely the team someone ends up with in a frame is right, by how
    often such a team was on annotated matches (``None``: nothing says)."""
    if settled is not None and settled.chance is not None:
        overruled = member is not None and member.team is not None and not member.uncertain
        return settled.chance if settled.sure else min(settled.chance, OVERRULED_RIGHT if overruled else UNSURE_RIGHT)
    if member is None or member.margin is None or member.team is None:
        return None
    return chance_by_margin(member.margin)


def numbered_otherwise(frame: TeamClassification, tracks: TeamClassification, track_of: Mapping[str, int],
                       frame_index: int) -> bool | None:
    """Whether the tracks' teams 0 and 1 are the frame's 1 and 0 (``None``: the
    two classifications cannot be matched). ``track_of``: the track each of the
    frame's members is on."""
    seen = {m.key: m for m in tracks.members}
    same = swapped = 0
    for m in frame.members:
        team = team_at(seen.get(str(track_of[m.key])), frame_index) if m.key in track_of else None
        if m.team is not None and not m.uncertain and team is not None:
            same += team == m.team
            swapped += team != m.team
    most = max(same, swapped)
    share = MIN_AGREEING_SHARE if any(m.along for m in tracks.members) else MIN_AGREEING_SHARE_NO_ODDS
    return None if most < MIN_AGREEING or most < share * (same + swapped) else swapped > same


def settle_teams(frame: TeamClassification, tracks: TeamClassification, track_of: Mapping[str, int],
                 frame_index: int) -> dict[str, TrackTeam]:
    """The team of each of the frame's people that their track settles, by
    member key: only those it changes or makes sure. ``track_of``: the track
    each member is on. Empty when the two classifications cannot be matched."""
    seen = {m.key: m for m in tracks.members}
    along = {m.key: team_at(seen.get(str(track_of[m.key])), frame_index) for m in frame.members if m.key in track_of}
    flip = numbered_otherwise(frame, tracks, track_of, frame_index)
    if flip is None:
        return {}
    out = {}
    for m in frame.members:
        team = along.get(m.key)
        if m.source != "automatic" or m.class_name not in TEAM_ROLES or team is None:
            continue
        track = seen[str(track_of[m.key])]
        team = 1 - team if flip else team
        odds = odds_at(track, frame_index)
        open_ = m.uncertain or m.team is None
        if not open_ and (team == m.team or odds is None or odds < SURE_ODDS):
            continue
        if odds is None and m.team is None:
            continue
        by_hand = track.source == "corrected"
        out[m.key] = TrackTeam(team, sure_at(track, frame_index) and (open_ or by_hand),
                               None if odds is None or by_hand else chance_right(odds))
    return out

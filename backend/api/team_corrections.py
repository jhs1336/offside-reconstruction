"""Team corrections that survive detecting or tracking again.

The user's teams are keyed by detection ID (incident frame) or track ID
(tracks), and both change when the detector or the tracker runs again.
The corrections, and the earlier automatic teams (so team A stays team A),
are carried over to the new detections whose boxes overlap the old ones by
IoU 0.5 or more (best pairs first), or to the new tracks that follow the
same person: the most frames in which the two tracks' boxes overlap by IoU
0.5, at least 3 frames and 30% of the old track's.

When the user moves detections between tracks by hand
(``track_corrections``), the tracks' teams follow their detections
(``rekey_tracks``): each frame keeps the automatic team it had, and a
team set by hand stays with the track that kept most of its detections.
A frame's odds follow its detection too. The colours of single frames are not
kept, so a changed track's margin is that of the one-team tracks it took
detections from (or its team's typical margin), not measured again.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Sequence

import numpy as np

from backend.vision.detection import Detection
from backend.vision.detection.masks import iou, match_greedy
from backend.vision.teams import (
    SURE_ODDS,
    FrameOdds,
    TeamClassification,
    TeamMember,
    TeamSegment,
    chance_right,
    with_corrections,
)
from backend.vision.teams.assign import TEAM_ROLES
from backend.vision.teams.classify import DEFAULT_TEAMS
from backend.vision.tracking import PlayerTracking

CARRY_OVER_IOU = 0.5
TRACK_MIN_FRAMES = 3
TRACK_MIN_SHARE = 0.3


def carry_frame(previous: TeamClassification, detections: Sequence[Detection]
                ) -> tuple[dict[str, int | None], dict[str, int | None], int]:
    """The corrections and earlier teams of ``previous`` keyed by the new
    ``detections``' IDs, and how many corrections found no new detection."""
    old = [m for m in previous.members if m.box is not None]
    new = [d for d in detections if d.class_name != "ball"]
    corrected = sum(1 for m in previous.members if m.source == "corrected")
    if not old or not new:
        return {}, {}, corrected
    overlap = iou(np.array([m.box.as_list() for m in old]), np.array([d.box.as_list() for d in new]))
    corrections, teams = {}, {}
    for r, c in match_greedy(overlap, CARRY_OVER_IOU):
        teams[new[c].id] = old[r].team
        if old[r].source == "corrected":
            corrections[new[c].id] = old[r].team
    return corrections, teams, corrected - len(corrections)


def match_tracks(old: PlayerTracking, new: PlayerTracking) -> dict[int, int]:
    """Old track ID to the new track that follows the same person."""
    by_frame: dict[int, tuple[list, list]] = {}
    for o in old.observations:
        by_frame.setdefault(o.frame_index, ([], []))[0].append(o)
    for o in new.observations:
        if o.frame_index in by_frame:
            by_frame[o.frame_index][1].append(o)
    together: Counter[tuple[int, int]] = Counter()
    for olds, news in by_frame.values():
        if not olds or not news:
            continue
        overlap = iou(np.array([o.detection.box.as_list() for o in olds]),
                      np.array([o.detection.box.as_list() for o in news]))
        for r, c in match_greedy(overlap, CARRY_OVER_IOU):
            together[(olds[r].track_id, news[c].track_id)] += 1
    length = {t.track_id: t.observations for t in old.tracks}
    out: dict[int, int] = {}
    taken: set[int] = set()
    for (a, b), count in together.most_common():
        if a in out or b in taken:
            continue
        if count >= max(TRACK_MIN_FRAMES, TRACK_MIN_SHARE * length.get(a, 0)):
            out[a] = b
            taken.add(b)
    return out


def carry_tracks(previous: TeamClassification, old: PlayerTracking, new: PlayerTracking
                 ) -> tuple[dict[str, int | None], dict[str, int | None], int]:
    """As ``carry_frame``, for the tracks of a new tracking run."""
    mapping = match_tracks(old, new)
    corrections, teams = {}, {}
    for m in previous.members:
        target = mapping.get(int(m.key))
        if target is None:
            continue
        teams[str(target)] = m.team
        if m.source == "corrected":
            corrections[str(target)] = m.team
    corrected = sum(1 for m in previous.members if m.source == "corrected")
    return corrections, teams, corrected - len(corrections)


def _team_at(member: TeamMember | None, frame: int) -> int | None:
    """``member``'s automatic team in ``frame``: its segment's there, else its overall one."""
    if member is None or member.automatic_team is None:
        return None
    for segment in member.segments or ():
        if segment.first_frame <= frame <= segment.last_frame:
            return segment.team
    return member.automatic_team


def _segments(frames: list[int], teams: list[int]) -> list[TeamSegment]:
    out: list[TeamSegment] = []
    for f, t in zip(frames, teams):
        if out and out[-1].team == t:
            out[-1] = out[-1].model_copy(update={"last_frame": f})
        else:
            out.append(TeamSegment(first_frame=f, last_frame=f, team=t))
    return out


def rekey_tracks(previous: TeamClassification, old: PlayerTracking, new: PlayerTracking) -> TeamClassification:
    """``previous`` (the teams of ``old``'s tracks) for ``new``'s tracks,
    the same detections on other tracks after a correction by hand."""
    members = {m.key: m for m in previous.members}
    before = {(o.frame_index, o.detection.id): o.track_id for o in old.observations}
    odds = {(int(m.key), a.frame): a for m in previous.members for a in m.along or ()}
    rows_of: dict[int, list] = {}
    for o in old.observations:
        rows_of.setdefault(o.track_id, []).append((o.frame_index, o.detection.id))
    corrections: dict[str, int | None] = {
        m.key: m.team for m in previous.members if m.source == "corrected"}
    steady = [m for m in previous.members if m.margin is not None and m.automatic_team is not None
              and len(m.segments or ()) == 1]
    typical = {team: float(np.median([m.margin for m in steady if m.automatic_team == team]))
               for team in {m.automatic_team for m in steady}}
    out = []
    for track in new.tracks:
        key = str(track.track_id)
        rows = [(o.frame_index, o.detection.id) for o in new.observations if o.track_id == track.track_id]
        sources = Counter(before[r] for r in rows if r in before)
        main, count = sources.most_common(1)[0] if sources else (None, 0)
        base = members.get(str(main)) if main is not None else None
        corrections.pop(key, None)
        if base is not None and base.source == "corrected" and 2 * count >= len(rows):
            corrections[key] = base.team
        if base is not None and rows == rows_of.get(main) and base.class_name == track.class_name:
            out.append(base.model_copy(update={"key": key}))  # unchanged but for its ID
            continue
        frames, teams = [], []
        for frame, detection_id in rows:
            source = before.get((frame, detection_id))
            team = _team_at(members.get(str(source)) if source is not None else None, frame)
            if team is not None:
                frames.append(frame)
                teams.append(team)
        reason = None
        automatic = None
        segments = None
        if track.class_name == "goalkeeper":
            reason = "goalkeeper"
        elif track.class_name not in TEAM_ROLES:
            reason = "not_player"
        elif not teams:
            reason = "no_colour"
        else:
            automatic = Counter(teams).most_common(1)[0][0]
            segments = _segments(frames, teams)
        if base is None:
            base = TeamMember(key=key, class_name=track.class_name, team=None)
        share = count / max(len(rows_of.get(main, ())), 1) if main is not None else 0.0
        margin = chance = None
        along: list[FrameOdds] = []
        if automatic is not None:
            along = [odds[at] for frame, d in rows if (at := (before.get((frame, d)), frame)) in odds]
            sizes = [abs(a.odds) for a in along if (a.odds > 0) == (automatic == 0)]
            chance = round(chance_right(float(np.median(sizes))), 3) if sizes else None
            known = [(members[str(t)].margin, n) for t, n in sources.items()
                     if str(t) in members and members[str(t)].margin is not None
                     and len(members[str(t)].segments or ()) == 1 and members[str(t)].automatic_team == automatic]
            margin = (sum(m * n for m, n in known) / sum(n for _, n in known) if known
                      else typical.get(automatic))
        out.append(base.model_copy(update={
            "key": key, "class_name": track.class_name, "team": automatic, "source": "automatic",
            "automatic_team": automatic, "reason": reason, "segments": segments,
            "observations": None if base.observations is None else int(round(base.observations * share)),
            "uncertain": automatic is not None and (previous.one_kit or len(segments or ()) > 1 or (
                (margin or 0.0) < DEFAULT_TEAMS.uncertain_margin if chance is None else chance < chance_right(SURE_ODDS))),
            "chance": chance, "along": along or None,
            "margin": None if margin is None else round(margin, 4),
            "distances": base.distances if automatic is not None else None}))
    keys = {m.key for m in out}
    corrections = {k: v for k, v in corrections.items() if k in keys}
    return with_corrections(previous.model_copy(update={"members": out}), corrections)

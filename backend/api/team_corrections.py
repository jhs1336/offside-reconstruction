"""Team corrections that survive detecting or tracking again.

The user's teams are keyed by detection ID (incident frame) or track ID
(tracks), and both change when the detector or the tracker runs again.
The corrections, and the earlier automatic teams (so team A stays team A),
are carried over to the new detections whose boxes overlap the old ones by
IoU 0.5 or more (best pairs first), or to the new tracks that follow the
same person: the most frames in which the two tracks' boxes overlap by IoU
0.5, at least 3 frames and 30% of the old track's.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Sequence

import numpy as np

from backend.vision.detection import Detection
from backend.vision.detection.masks import iou, match_greedy
from backend.vision.teams import TeamClassification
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

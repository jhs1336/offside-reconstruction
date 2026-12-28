"""People who should be in a frame by their tracks, and were not found in it.

The detector misses a player in about one frame in four, nearly always one
hidden behind someone else, at the picture's edge or far away
(docs/experiments/missed-players.md). The tracks around the frame often know
better: someone followed until just before it and again just after it was there
in between.

``find_missing`` works out who is expected in the frame, pairs them with the
people shown in it, and returns whoever is left over:

1. **Expected**: everyone whose track has them before and after the frame. In
   it they are where the track has them, or, when it has a gap there, between
   where it lost them and where it found them again. A straight line between
   the two is put right by how far the others are from theirs, as they all move
   with the camera.
2. **Paired**, one to one, with the people shown, by overlap. Not by which track
   took which detection: when one box covers two players, either track may have
   it. What counts is that two people are expected and one is shown.
3. **Left over**: players and goalkeepers with nobody to pair with. ``faint``:
   the detector did see them, below the score people are shown from, so their
   box is real; ``hidden``: their box is worked out from the frames around.

Of two people under one box, which one is the box's and which one is missing
cannot be told from boxes or looks (the right one was named in 74% of such
cases, and nothing tried did better), so the other is given too (``Rival``):
where the shown person's feet are decides it (``api.missing``).

Nobody is added to the frame here. It is for the user to say (``api.missing``).

But often the detector did find both players, and the second box was **merged**
into the first as if one person had been found twice (``detection.duplicates``).
``find_merged`` says which of those boxes the tracks have a second person for,
and which of the two is on which track: with a box each, that can be told.
"""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Literal

import numpy as np

from .matching import iou
from .models import PlayerTracking

#: Who counts for offside.
PLAYERS = ("player", "goalkeeper")
#: An expected person and a shown one overlapping by this much can be one.
SAME_IOU = 0.3
#: Prefer the pairs the tracks have, when overlaps are alike.
OWN_BONUS = 0.05
#: Overlapping someone shown by less than this, they stand in the open.
COVERED_IOU = 0.1
#: In the open people are nearly always found, so someone expected there is
#: believed only over a gap this short (s).
OPEN_GAP_S = 0.4
#: A merged box is somebody without asking when the detector was as sure of it as
#: of anyone shown, and they were out of sight for no longer than this (s).
#: Measured in docs/experiments/missed-players.md.
SURE_GAP_S = 0.4
#: From this much better a fit than the other way round (``Merged.margin``) on,
#: it is taken as told which of the two is on which track.
CLEAR_MARGIN = 0.3
#: The others needed to put a straight line right.
MIN_OTHERS = 3


@dataclass(frozen=True)
class Sighting:
    """One track's person in one frame."""

    frame: int
    #: ``x_min, y_min, x_max, y_max`` in source pixels.
    box: tuple[float, float, float, float]
    #: The detector's score for each role.
    roles: Mapping[str, float]


@dataclass(frozen=True)
class Rival:
    """Whoever the shown box over someone missing was taken for: it may be the
    other way round."""

    track_id: int
    class_name: str
    #: Which of the ``shown`` is taken for them.
    shown: int
    #: Where they would be by the frames around alone, and the frames since and
    #: until those.
    box: tuple[float, float, float, float]
    before: int
    after: int


@dataclass(frozen=True)
class Missing:
    track_id: int
    kind: Literal["faint", "hidden"]
    class_name: str
    box: tuple[float, float, float, float]
    #: Frames since they were last seen, and until they are seen again (0
    #: both when ``faint``).
    before: int
    after: int
    #: How often someone suggested like this was there (``chance``).
    chance: float
    rival: Rival | None = None


@dataclass(frozen=True)
class Merged:
    """A box merged into someone shown that is a person of their own."""

    #: Which of the ``merged`` boxes, and which of the ``shown`` it was merged into.
    box: int
    shown: int
    #: Whose the box is, and whose the shown one (``None``: only the first is known).
    track_id: int
    other_id: int | None
    #: Where the tracks have the one shown, as their box may be drawn round both.
    other_box: tuple[float, float, float, float] | None
    #: How long (s) whoever was missing was out of sight.
    gap_s: float
    #: How much better the two fit their boxes this way round than the other
    #: (overlap, 0 to 2). Near 0 nobody could say whose is whose.
    margin: float = 2.0


def chance(kind: str, gap_s: float) -> float:
    """How often a suggestion was a player nobody had found (GSR ``valid``,
    clips the detector was not trained on). The gap is all of it, before and
    after."""
    if kind == "faint":
        return 0.95
    return float(np.interp(gap_s, (0.1, 0.5, 1.0, 2.0), (0.95, 0.80, 0.70, 0.60)))


def sightings(tracking: PlayerTracking) -> dict[int, list[Sighting]]:
    out: dict[int, list[Sighting]] = defaultdict(list)
    for o in tracking.observations:
        d = o.detection
        out[o.track_id].append(Sighting(o.frame_index, tuple(d.box.as_list()), d.class_scores or {d.class_name: d.confidence}))
    return dict(out)


def _role(seen: Sequence[Sighting]) -> tuple[str, float]:
    """The likeliest role over a track, and the players' share of the votes."""
    votes: dict[str, float] = defaultdict(float)
    for s in seen:
        for role, score in s.roles.items():
            if role != "ball":
                votes[role] += score
    total = sum(votes.values())
    if not total:
        return "other_person", 0.0
    return max(votes, key=votes.__getitem__), sum(votes[r] for r in PLAYERS if r in votes) / total


@dataclass
class _Expected:
    track_id: int
    before: Sighting
    after: Sighting
    here: Sighting | None
    box: np.ndarray


def _between(a: Sighting, b: Sighting, frame: int) -> np.ndarray:
    w = (frame - a.frame) / (b.frame - a.frame)
    return (1 - w) * np.array(a.box) + w * np.array(b.box)


def _bend(at: Mapping[int, Mapping[int, Sighting]], a: int, frame: int, b: int) -> np.ndarray:
    """How far (px, right and down) the others were from the straight line
    between frames ``a`` and ``b``: the camera's part of anyone's path."""
    off = []
    for seen in at.values():
        if a in seen and b in seen and frame in seen:
            d = np.array(seen[frame].box) - _between(seen[a], seen[b], frame)
            off.append(((d[0] + d[2]) / 2, (d[1] + d[3]) / 2))
    return np.median(off, axis=0) if len(off) >= MIN_OTHERS else np.zeros(2)


def _rival(at: Mapping[int, Mapping[int, Sighting]], expected: Sequence[_Expected], paired: Mapping[int, int],
           overlap: np.ndarray, i: int, frame: int) -> Rival | None:
    """The one paired with the shown box that overlaps person ``i`` most, with
    their place over the same gap: their own sighting here is that box."""
    j = int(overlap[i].argmax())
    other = next((expected[k] for k, shown in paired.items() if shown == j), None)
    if other is None or overlap[i, j] < SAME_IOU:
        return None
    seen, gone = at[other.track_id], expected[i]
    earlier, later = [f for f in seen if f <= gone.before.frame], [f for f in seen if f >= gone.after.frame]
    role, _ = _role(list(seen.values()))
    if not earlier or not later or role not in PLAYERS:
        return None
    a, b = seen[max(earlier)], seen[min(later)]
    dx, dy = _bend(at, a.frame, frame, b.frame)
    box = _between(a, b, frame) + np.array([dx, dy, dx, dy])
    return Rival(other.track_id, role, j, tuple(float(v) for v in box), frame - a.frame, b.frame - frame)


def find_missing(tracks: Mapping[int, Sequence[Sighting]], frame: int, shown: np.ndarray, width: int, height: int,
                 fps: float = 25.0) -> list[Missing]:
    """Players expected in ``frame`` whom none of the ``(N, 4)`` ``shown``
    people's boxes can be, the surest first."""
    from scipy.optimize import linear_sum_assignment

    shown = np.asarray(shown, np.float64).reshape(-1, 4)
    at = {t: {s.frame: s for s in seen} for t, seen in tracks.items()}
    expected: list[_Expected] = []
    for track_id, seen in at.items():
        earlier, later = [f for f in seen if f < frame], [f for f in seen if f > frame]
        if not earlier or not later:
            continue
        a, b, here = seen[max(earlier)], seen[min(later)], seen.get(frame)
        if here is not None:
            box = np.array(here.box)
        else:
            dx, dy = _bend(at, a.frame, frame, b.frame)
            box = _between(a, b, frame) + np.array([dx, dy, dx, dy])
        expected.append(_Expected(track_id, a, b, here, box))
    if not expected:
        return []
    paired: dict[int, int] = {}
    overlap = np.zeros((len(expected), 0))
    if len(shown):
        overlap = iou(np.array([e.box for e in expected]), shown)
        gain = np.where(overlap >= SAME_IOU, overlap, 0.0)
        for i, e in enumerate(expected):
            if e.here is not None and overlap[i].max() >= 0.9:
                gain[i, int(overlap[i].argmax())] += OWN_BONUS
        paired = {int(i): int(j) for i, j in zip(*linear_sum_assignment(-gain)) if overlap[i, j] >= SAME_IOU}
    out = []
    for i, e in enumerate(expected):
        if i in paired:
            continue
        role, share = _role(list(at[e.track_id].values()))
        if role not in PLAYERS or share <= 0.5:
            continue
        x0, y0, x1, y1 = e.box
        if not (0 <= (x0 + x1) / 2 < width and 0 <= (y0 + y1) / 2 < height):
            continue
        before, after = (0, 0) if e.here is not None else (frame - e.before.frame, e.after.frame - frame)
        gap_s = (before + after) / fps
        covered = overlap.shape[1] > 0 and float(overlap[i].max()) >= COVERED_IOU
        if e.here is None and not covered and gap_s > OPEN_GAP_S:
            continue
        kind = "hidden" if e.here is None else "faint"
        box = (max(x0, 0.0), max(y0, 0.0), min(x1, float(width)), min(y1, float(height)))
        rival = _rival(at, expected, paired, overlap, i, frame) if e.here is None and covered else None
        out.append(Missing(e.track_id, kind, role, tuple(float(v) for v in box), before, after, chance(kind, gap_s), rival))
    return sorted(out, key=lambda m: -m.chance)


#: A person's own sighting is this box again.
SAME_BOX = 0.9


def find_merged(tracks: Mapping[int, Sequence[Sighting]], frame: int, shown: np.ndarray, merged: np.ndarray,
                width: int, height: int, fps: float = 25.0) -> list[Merged]:
    """Those of the ``(M, 4)`` ``merged`` boxes that are someone the tracks miss
    in ``frame``, at most one for each person missed, the surest first."""
    shown = np.asarray(shown, np.float64).reshape(-1, 4)
    merged = np.asarray(merged, np.float64).reshape(-1, 4)
    if not len(merged) or not len(shown):
        return []
    left, out = list(range(len(merged))), []
    everyone = shown

    def missed(people: np.ndarray) -> list[Missing]:
        return find_missing(tracks, frame, people, width, height, fps)

    before = missed(everyone)
    for m in before:
        overlap = iou(np.array([m.box]), merged)[0]
        if m.kind == "faint":
            # Already on their track with this very box: it was put back before.
            j = max(left, key=lambda k: overlap[k], default=None)
            if j is None or overlap[j] < SAME_BOX:
                continue
            into = int(iou(merged[[j]], shown)[0].argmax())
            found = Merged(j, into, m.track_id, None, None, 0.0)
        elif m.rival is not None:
            r = m.rival
            theirs = iou(np.array([r.box]), merged)[0]
            mine_shown, their_shown = (float(iou(np.array([b]), shown[[r.shown]])[0, 0]) for b in (m.box, r.box))
            # Both ways round, and the box and the way that fit the two of them best.
            ways = [(min(a, b), a + b, j, first) for j in left
                    for a, b, first in ((float(overlap[j]), their_shown, True), (float(theirs[j]), mine_shown, False))]
            ways = [w for w in ways if w[0] >= SAME_IOU]
            if not ways:
                continue
            _, fit, j, first = max(ways, key=lambda w: w[1])
            gap = (m.before + m.after) / fps
            margin = fit - (float(theirs[j]) + mine_shown if first else float(overlap[j]) + their_shown)
            found = (Merged(j, r.shown, m.track_id, r.track_id, r.box, gap, margin) if first
                     else Merged(j, r.shown, r.track_id, m.track_id, m.box, gap, margin))
        else:
            continue
        # With them there, one fewer is missing: it is not the shown person's own second box.
        after = missed(np.vstack([everyone, merged[[found.box]]]))
        if len(after) >= len(missed(everyone)):
            continue
        everyone = np.vstack([everyone, merged[[found.box]]])
        left.remove(found.box)
        out.append(found)
    return out

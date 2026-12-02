"""Second pass over finished tracks: split where a track changes person,
link pieces that are one person.

The online tracker (``trackers``) decides frame by frame and never looks
back. Two kinds of error remain once two players overlap
(docs/experiments/tracking-occlusion.md):

- **a track jumps to another person** when one box covers both, and
  follows them from then on;
- **a person's track ends** while they are hidden, and they come back
  under a new ID.

Both can be seen afterwards, when the whole of each track is known:

1. **Split** (``split``): along each track, the people's looks
   (``appearance`` embeddings, or kit colours) are compared over
   ``window`` detections before and after each frame. Where they differ by
   more than ``split_distance``, the track is cut in two; each piece is
   then a candidate for linking. Only detections that overlap no other
   detection (``isolated_iou``) are used, since a box covering two people
   mixes their looks.
2. **Link** (``link``): every piece that ends is compared with every
   piece that starts later, at most ``max_gap_s`` on: their looks, and
   where the first would be by then, moved on by its own velocity and by
   the camera's motion (``gmc``). The cost is the looks' distance plus
   ``motion_weight`` times the distance between the predicted and the
   found box, in box heights. Pairs that cannot be
   the same person (too far, too different, or overlapping in time) are
   ruled out, and the rest are linked by the minimum-cost assignment;
   linked pieces take the earlier piece's ID. The offset is in box
   heights; it may be at most ``max_offset`` plus ``max_speed`` per
   second of gap.

Nothing is linked across a cut (``cuts``). The pass changes only which ID
each detection carries; no detection is added or removed.
"""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from dataclasses import asdict, dataclass

import numpy as np

from .appearance import cosine_distance
from .matching import appearance_cost, assign, iou


@dataclass(frozen=True)
class RefineSettings:
    #: ``cosine`` for embeddings, ``kit`` for kit descriptors.
    feature_metric: str = "cosine"
    #: Detections overlapping another by this IoU or more are not used for looks.
    isolated_iou: float = 0.1
    split: bool = True
    #: Isolated detections compared either side of a candidate split.
    window: int = 10
    #: ... at least this many on each side.
    min_window: int = 4
    split_distance: float = 0.15
    #: Split only where something happened between the two isolated
    #: detections either side: the track's box overlapped another, or the
    #: track was unseen.
    split_events: bool = True
    #: A split track's two pieces are joined again unless another link
    #: costs less than this (a split is a proposal; ``None``: splits stand
    #: unless linked like any other piece).
    keep_cost: float | None = 0.15
    link: bool = True
    max_gap_s: float = 2.0
    #: Looks of the last/first this many isolated detections of a piece.
    link_window: int = 10
    max_link_distance: float = 0.2
    motion_weight: float = 0.1
    #: Ruled out beyond this many box heights (plus ``max_speed`` per s of gap).
    max_offset: float = 1.0
    max_speed: float = 3.0
    #: Pairs costing more than this are not linked.
    max_link_cost: float = 0.3

    def as_dict(self) -> dict:
        return asdict(self)


#: The app's second pass: the trained re-identification embeddings
#: (``reid_head``) of every other frame, chosen on the held-out GSR
#: ``valid`` clips (docs/experiments/tracking-occlusion.md).
APP_REFINE = RefineSettings(feature_metric="cosine", split_distance=0.1, keep_cost=0.25)
APP_EMBED_EVERY = 2


@dataclass
class Piece:
    """A run of one track's detections: ``(frame, detection index)`` pairs,
    frames 0-based and increasing."""

    id: int
    rows: list[tuple[int, int]]
    #: The track this piece was split from, and the piece after it in that track.
    parent: int = -1
    next_in_parent: int | None = None

    @property
    def start(self) -> int:
        return self.rows[0][0]

    @property
    def end(self) -> int:
        return self.rows[-1][0]


def _distance(metric: str, a: np.ndarray, b: np.ndarray) -> float:
    if metric == "kit":
        ok = np.ones(1, bool)
        return float(appearance_cost(a[None], ok, b[None], ok)[0, 0])
    return float(cosine_distance(a[None], b[None])[0, 0])


def _mean(metric: str, features: np.ndarray) -> np.ndarray:
    m = features.mean(axis=0)
    if metric == "cosine":
        m = m / max(float(np.linalg.norm(m)), 1e-12)
    return m


class Refiner:
    """One clip's detections, looks and camera motion; ``run`` refines tracks."""

    def __init__(self, boxes: Sequence[np.ndarray], features: Sequence[np.ndarray] | None,
                 feature_valid: Sequence[np.ndarray] | None, motion: Sequence[np.ndarray] | None,
                 fps: float = 25.0, settings: RefineSettings | None = None, cuts: Iterable[int] = ()) -> None:
        """Per frame (0-based): ``(N, 4)`` boxes, ``(N, D)`` features and
        which are valid, and the camera's 2x3 motion from the previous
        frame (``None``: still). ``cuts``: frames starting a new shot."""
        self.settings = settings or RefineSettings()
        self.boxes = [np.asarray(b, np.float64).reshape(-1, 4) for b in boxes]
        self.features = features
        self.valid = feature_valid
        self.motion = motion
        self.fps = fps
        self.shot = np.zeros(len(self.boxes), np.int64)
        for c in sorted(set(int(c) for c in cuts)):
            if 0 < c < len(self.shot):
                self.shot[c:] += 1
        self._isolated = [self._isolated_in(f) for f in range(len(self.boxes))]

    def _isolated_in(self, f: int) -> np.ndarray:
        b = self.boxes[f]
        if len(b) < 2:
            return np.ones(len(b), bool)
        overlap = iou(b, b)
        np.fill_diagonal(overlap, 0.0)
        return overlap.max(axis=1) < self.settings.isolated_iou

    def _looks(self, rows: Sequence[tuple[int, int]]) -> np.ndarray:
        """Features of the isolated, valid detections among ``rows``."""
        if self.features is None:
            return np.zeros((0, 0))
        out = [self.features[f][i] for f, i in rows
               if (self.valid is None or self.valid[f][i]) and self._isolated[f][i]]
        if not out:
            return np.zeros((0, 0))
        return np.asarray(out, np.float64)

    def run(self, tracks: Sequence[Sequence[tuple[int, int]]]) -> list[list[tuple[int, int]]]:
        """``tracks``: each track's ``(frame, detection index)`` pairs in
        frame order. Returns the refined tracks the same way, in order of
        first frame."""
        pieces: list[Piece] = []
        for parent, rows in enumerate(tracks):
            rows = list(rows)
            if not rows:
                continue
            parts = self.split(rows) if self.settings.split and self.features is not None else [rows]
            for k, part in enumerate(parts):
                pieces.append(Piece(len(pieces), part, parent,
                                    len(pieces) + 1 if k + 1 < len(parts) else None))
        if self.settings.link and len(pieces) > 1:
            pieces = self.link(pieces)
        return [p.rows for p in sorted(pieces, key=lambda p: (p.start, p.id))]

    # Splitting.
    def split(self, rows: list[tuple[int, int]]) -> list[list[tuple[int, int]]]:
        """Cut ``rows`` where the looks either side differ most, if by more
        than ``split_distance``, and again within each part."""
        s = self.settings
        use = [k for k, (f, i) in enumerate(rows)
               if (self.valid is None or self.valid[f][i]) and self._isolated[f][i]]
        if len(use) < 2 * s.min_window:
            return [rows]
        feats = np.asarray([self.features[rows[k][0]][rows[k][1]] for k in use], np.float64)
        best, best_at = 0.0, None
        for j in range(s.min_window, len(use) - s.min_window + 1):
            if s.split_events and not self._event(rows, use[j - 1], use[j]):
                continue
            before = feats[max(0, j - s.window):j]
            after = feats[j:j + s.window]
            d = _distance(s.feature_metric, _mean(s.feature_metric, before), _mean(s.feature_metric, after))
            if d > best:
                best, best_at = d, j
        if best_at is None or best <= s.split_distance:
            return [rows]
        # Cut halfway between the last isolated detection before and the first after.
        a, b = use[best_at - 1], use[best_at]
        cut = (rows[a][0] + rows[b][0]) / 2
        k = next(k for k in range(a + 1, b + 1) if rows[k][0] > cut) if b > a + 1 else b
        return self.split(rows[:k]) + self.split(rows[k:])

    def _event(self, rows: list[tuple[int, int]], a: int, b: int) -> bool:
        """Whether the track was unseen or overlapped another box between
        its rows ``a`` and ``b``."""
        if rows[b][0] - rows[a][0] > b - a:
            return True
        return any(not self._isolated[f][i] for f, i in rows[a + 1:b])

    # Linking.
    def _velocity(self, rows: list[tuple[int, int]], last: int = 10) -> np.ndarray:
        """Centre velocity in pixels per frame over the last detections, the
        camera's motion taken out."""
        rows = rows[-last:]
        if len(rows) < 2:
            return np.zeros(2)
        steps = []
        for (f0, i0), (f1, i1) in zip(rows, rows[1:]):
            c0 = self._centre(f0, i0)
            for f in range(f0 + 1, f1 + 1):
                c0 = self._move(c0, f)
            steps.append((self._centre(f1, i1) - c0) / (f1 - f0))
        return np.mean(steps, axis=0)

    def _centre(self, f: int, i: int) -> np.ndarray:
        b = self.boxes[f][i]
        return np.array([(b[0] + b[2]) / 2, (b[1] + b[3]) / 2])

    def _move(self, point: np.ndarray, f: int) -> np.ndarray:
        """``point`` in frame ``f - 1``'s pixels to frame ``f``'s."""
        if self.motion is None or self.motion[f] is None:
            return point
        a = np.asarray(self.motion[f], np.float64)
        return a[:, :2] @ point + a[:, 2]

    def link_cost(self, a: Piece, b: Piece, looks_a: np.ndarray, looks_b: np.ndarray) -> float:
        """Cost of ``b`` continuing ``a`` (``inf``: ruled out)."""
        s = self.settings
        gap = b.start - a.end
        if gap < 1 or gap > s.max_gap_s * self.fps or self.shot[a.end] != self.shot[b.start]:
            return np.inf
        f, i = a.rows[-1]
        centre = self._centre(f, i)
        v = self._velocity(a.rows)
        for t in range(a.end + 1, b.start + 1):
            centre = self._move(centre, t) + v
        found = self._centre(*b.rows[0])
        height = max(self.boxes[f][i][3] - self.boxes[f][i][1], self.boxes[b.rows[0][0]][b.rows[0][1]][3]
                     - self.boxes[b.rows[0][0]][b.rows[0][1]][1], 1.0)
        seconds = gap / self.fps
        offset = float(np.linalg.norm(found - centre)) / height
        if offset > s.max_offset + s.max_speed * seconds:
            return np.inf
        motion = offset
        if len(looks_a) and len(looks_b):
            looks = _distance(s.feature_metric, _mean(s.feature_metric, looks_a), _mean(s.feature_metric, looks_b))
            if looks > s.max_link_distance:
                return np.inf
        else:
            looks = s.max_link_distance
        return looks + s.motion_weight * motion

    def link(self, pieces: list[Piece]) -> list[Piece]:
        """Join pieces into chains by the minimum-cost assignment of each
        piece's end to a later piece's start."""
        s = self.settings
        tail = {p.id: self._looks(p.rows[-s.link_window * 3:])[-s.link_window:] for p in pieces}
        head = {p.id: self._looks(p.rows[:s.link_window * 3])[:s.link_window] for p in pieces}
        n = len(pieces)
        cost = np.full((n, n), np.inf)
        for r, a in enumerate(pieces):
            for c, b in enumerate(pieces):
                if b.start > a.end:
                    cost[r, c] = self.link_cost(a, b, tail[a.id], head[b.id])
                    if a.next_in_parent == b.id and s.keep_cost is not None:
                        cost[r, c] = min(cost[r, c], s.keep_cost)
        finite = np.where(np.isfinite(cost), cost, s.max_link_cost + 1.0)
        matches, _, _ = assign(finite, s.max_link_cost)
        successor = {r: c for r, c in matches}
        has_predecessor = {c for _, c in matches}
        out = []
        for r in range(n):
            if r in has_predecessor:
                continue
            rows = list(pieces[r].rows)
            k = r
            while k in successor:
                k = successor[k]
                rows.extend(pieces[k].rows)
            out.append(Piece(pieces[r].id, rows))
        return out

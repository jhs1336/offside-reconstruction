"""Ball detection metrics: matching by centre distance, average precision,
top-1 accuracy and where the misses are.

A ball is 10-20 px across in a 1080p broadcast frame, so a box overlap
(IoU 0.5) is too strict a test: a box 4 px off-centre on an 11 px ball
already fails it. A predicted ball matches an annotated one when their
centres are at most ``radius`` pixels apart (10 px by default, scaled by
the frame height from 1080p: about one ball diameter).

There is one ball, so two views of the same predictions are scored:

- **all candidates** (``BallTally.average_precision``): every prediction,
  matched greedily by score, at most one per annotated ball; extra
  predictions near the ball are false positives. This is the detector's
  ability to put the ball among its candidates, which a tracker can then
  choose from.
- **top-1** (``BallTally.top1``): only each frame's highest-scoring
  prediction, shown when it reaches a threshold. This is what a user sees
  without a tracker. Precision is the share of shown balls that are right,
  recall the share of annotated balls that were shown right.

Misses (of the top-1 at a threshold) are broken down by the conditions
the ball is hard in: its size, its speed (from the annotated centre in the
previous and next frames: a fast ball is blurred), and whether its centre
lies inside a person's box (at a player's feet, or partly hidden).
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field

import numpy as np

#: Match radius at 1080p; scaled by the frame height for other sizes.
RADIUS_1080 = 10.0
#: Ball size bands (box diagonal in 1080p pixels).
SIZE_BANDS: tuple[tuple[str, float, float], ...] = (
    ("small (< 14 px)", 0.0, 14.0),
    ("medium (14-22 px)", 14.0, 22.0),
    ("large (>= 22 px)", 22.0, 1e9),
)
#: Ball speed bands (annotated centre's motion, 1080p pixels per frame).
SPEED_BANDS: tuple[tuple[str, float, float], ...] = (
    ("still or slow (< 5 px/frame)", 0.0, 5.0),
    ("moving (5-15 px/frame)", 5.0, 15.0),
    ("fast (>= 15 px/frame)", 15.0, 1e9),
)


def radius_for(height: int, radius_1080: float = RADIUS_1080) -> float:
    return radius_1080 * height / 1080.0


@dataclass(frozen=True)
class BallTruth:
    """An annotated ball: centre and box size in pixels, and its
    conditions (``None`` when unknown)."""

    x: float
    y: float
    width: float
    height: float
    #: Centre motion in 1080p pixels per frame.
    speed: float | None = None
    #: Centre inside a person's box.
    near_person: bool = False
    #: Box diagonal in 1080p pixels (the size the bands are in).
    diagonal_1080: float | None = None


@dataclass(frozen=True)
class BallGuess:
    x: float
    y: float
    score: float


@dataclass
class BallTally:
    """Accumulates frames; one annotated ball per frame at most."""

    radius_1080: float = RADIUS_1080
    #: Every candidate: (score, true positive), and the number of balls.
    _scores: list[float] = field(default_factory=list)
    _hits: list[bool] = field(default_factory=list)
    balls: int = 0
    frames: int = 0
    #: Per frame: top candidate's score (or -1), whether it is right, its
    #: error (px, 1080p) and the frame's truth (or None).
    _top: list[tuple[float, bool, float | None, BallTruth | None]] = field(default_factory=list)

    def add(self, guesses: Sequence[BallGuess], truth: BallTruth | None, frame_height: int) -> None:
        self.frames += 1
        radius = radius_for(frame_height, self.radius_1080)
        scale = 1080.0 / frame_height
        order = sorted(guesses, key=lambda g: -g.score)
        matched = False
        for g in order:
            hit = (truth is not None and not matched
                   and np.hypot(g.x - truth.x, g.y - truth.y) <= radius)
            matched = matched or hit
            self._scores.append(g.score)
            self._hits.append(bool(hit))
        if truth is not None:
            self.balls += 1
        if order:
            top = order[0]
            error = None if truth is None else float(np.hypot(top.x - truth.x, top.y - truth.y)) * scale
            right = bool(error is not None and error <= self.radius_1080)
            self._top.append((top.score, right, error, truth))
        else:
            self._top.append((-1.0, False, None, truth))

    # All candidates.
    def average_precision(self) -> float | None:
        if self.balls == 0:
            return None
        order = np.argsort(-np.asarray(self._scores), kind="stable")
        hits = np.asarray(self._hits, dtype=float)[order]
        tp = np.cumsum(hits)
        fp = np.cumsum(1 - hits)
        recall = tp / self.balls
        precision = tp / np.maximum(tp + fp, 1e-9)
        # COCO 101-point interpolation.
        for i in range(len(precision) - 2, -1, -1):
            precision[i] = max(precision[i], precision[i + 1])
        points = np.linspace(0, 1, 101)
        idx = np.searchsorted(recall, points, side="left")
        return float(np.mean([precision[i] if i < len(precision) else 0.0 for i in idx]))

    def candidate_recall(self, threshold: float = 0.0) -> float | None:
        """Share of balls that some candidate scoring at least ``threshold``
        found (what a tracker has to choose from)."""
        if self.balls == 0:
            return None
        hits = sum(1 for s, h in zip(self._scores, self._hits) if h and s >= threshold)
        return hits / self.balls

    # Top-1.
    def top1(self, threshold: float) -> dict:
        shown = [(right, error) for score, right, error, _ in self._top if score >= threshold]
        right = int(sum(1 for r, _ in shown if r))
        precision = right / len(shown) if shown else None
        recall = right / self.balls if self.balls else None
        f1 = (2 * precision * recall / (precision + recall)
              if precision and recall else 0.0)
        errors = [e for r, e in shown if r and e is not None]
        no_ball_frames = [bool(score >= threshold) for score, _, _, truth in self._top if truth is None]
        return {
            "threshold": round(threshold, 4), "shown": len(shown), "right": right,
            "precision": _r(precision), "recall": _r(recall), "f1": _r(f1),
            "median_error_px": _r(float(np.median(errors)) if errors else None, 2),
            "shown_without_ball": int(sum(no_ball_frames)), "frames_without_ball": len(no_ball_frames),
        }

    def best_top1_threshold(self) -> float | None:
        candidates = sorted({round(s, 4) for s, *_ in self._top if s >= 0})
        if not candidates:
            return None
        best = max(candidates, key=lambda t: (self.top1(t)["f1"] or 0.0, -t))
        return float(best)

    def misses(self, threshold: float) -> dict:
        """Top-1 recall at ``threshold`` by the ball's size, speed and
        whether it is at a person."""
        def band_of(value: float | None, bands) -> str | None:
            if value is None:
                return None
            for name, lo, hi in bands:
                if lo <= value < hi:
                    return name
            return None

        groups: dict[str, dict[str, list[int]]] = {"size": {}, "speed": {}, "at_person": {}}
        for score, right, _, truth in self._top:
            if truth is None:
                continue
            hit = int(score >= threshold and right)
            size = band_of(truth.diagonal_1080, SIZE_BANDS)
            speed = band_of(truth.speed, SPEED_BANDS)
            for key, name in (("size", size), ("speed", speed),
                              ("at_person", "inside a person's box" if truth.near_person else "clear")):
                if name is not None:
                    groups[key].setdefault(name, [0, 0])
                    groups[key][name][0] += hit
                    groups[key][name][1] += 1
        return {key: {name: {"recall": _r(h / n), "balls": n} for name, (h, n) in sorted(g.items())}
                for key, g in groups.items()}

    def summary(self, threshold: float | None = None) -> dict:
        """Scores at ``threshold`` (the best-F1 top-1 threshold when not
        given: choose it on one split and pass it in on another)."""
        chosen = threshold if threshold is not None else self.best_top1_threshold()
        return {
            "frames": self.frames, "balls": self.balls, "radius_1080_px": self.radius_1080,
            "ap": _r(self.average_precision()),
            "candidate_recall": _r(self.candidate_recall()),
            "top1": self.top1(chosen) if chosen is not None else None,
            "misses": self.misses(chosen) if chosen is not None else None,
        }


def _r(value: float | None, digits: int = 4) -> float | None:
    return None if value is None else round(float(value), digits)


def truths_from_boxes(ball_boxes: Sequence[Sequence[float] | None], person_boxes: Sequence[np.ndarray],
                      frame_height: int) -> list[BallTruth | None]:
    """Each frame's ``BallTruth`` from consecutive frames' annotated ball
    boxes (``(x_min, y_min, x_max, y_max)`` or ``None``) and people boxes
    (``(N, 4)``): speed from the neighbouring frames' centres, and whether
    the centre is inside a person's box."""
    scale = 1080.0 / frame_height
    centres = [None if b is None else ((b[0] + b[2]) / 2, (b[1] + b[3]) / 2) for b in ball_boxes]
    out: list[BallTruth | None] = []
    for i, b in enumerate(ball_boxes):
        if b is None:
            out.append(None)
            continue
        steps = []
        for j in (i - 1, i + 1):
            if 0 <= j < len(centres) and centres[j] is not None:
                steps.append(np.hypot(centres[j][0] - centres[i][0], centres[j][1] - centres[i][1]) * scale)
        people = np.asarray(person_boxes[i]).reshape(-1, 4)
        cx, cy = centres[i]
        inside = bool(np.any((people[:, 0] <= cx) & (cx <= people[:, 2]) & (people[:, 1] <= cy) & (cy <= people[:, 3])))
        out.append(BallTruth(cx, cy, b[2] - b[0], b[3] - b[1], float(np.mean(steps)) if steps else None, inside,
                             float(np.hypot(b[2] - b[0], b[3] - b[1])) * scale))
    return out

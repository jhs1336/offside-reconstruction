"""The ball of a pass where the detector saw it only faintly.

A ball just played is a blur for its first frames. The detector still finds it,
but scores it too low for the tracker (0.4, or 0.3 at a kick), which loses it
until it is slower or bigger; a pass could then not be followed at all. A faint
candidate alone means little: a frame has about a dozen, most of them a sock, a
head or a line. One that lies where the ball's own path puts it is another
matter.

So every gap between detections is entered from both ends (``add_faint``):
backwards from the detections after it, forwards from those before it. A
straight path through the nearest few points, the camera's motion taken out,
says where the ball is next; the candidate nearest that spot joins the path,
and the next step starts from it. At a kick each side's path simply stops.

Only for a ball that is **moving**. Something still that looks like a ball is
found again and again in one place, and going on from there proves nothing.

**What this is for:** following a pass that the detections alone cannot follow
(``receiver.predict_receiver``), and nothing else. These points are wrong more often than detections are
(docs/experiments/pass-receiver.md), so the touches, the ball's track and its
place in an incident never use them.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, replace

import numpy as np

from .trajectory import BallObservations, shot_frames, to_reference


@dataclass(frozen=True)
class FaintSettings:
    #: Candidates from this score on.
    min_score: float = 0.1
    #: The points nearest the gap that the path is drawn through: at most and
    #: at least so many, and how far into the detections they may lie (frames).
    points: int = 5
    min_anchors: int = 3
    span: int = 8
    #: How far from the path a candidate may be (ball sizes, at least so many
    #: pixels), and the share of that each frame it was not seen adds.
    gate_sizes: float = 0.8
    gate_min_px: float = 8.0
    gate_growth: float = 0.5
    #: A path ends after this many frames in a row without a candidate.
    max_misses: int = 2
    #: The ball moves at least this fast (its own sizes per frame).
    min_speed: float = 0.25


def add_faint(observations: BallObservations, candidates: Sequence[np.ndarray],
              settings: FaintSettings = FaintSettings()) -> BallObservations:
    """``observations`` with the ball in more frames. ``candidates``: every
    ball candidate of each frame, ``(N, 5)`` ``x, y, width, height, score``."""
    s = settings
    known = np.isfinite(observations.positions[:, 0])
    if known.sum() < s.min_anchors:
        return observations
    reference, shots = to_reference(observations), shot_frames(observations)
    n = len(observations)
    size = float(np.nanmedian(observations.sizes)) if np.isfinite(observations.sizes).any() else 10.0
    at = {int(f): reference[f][:2, :2] @ observations.positions[f] + reference[f][:2, 2] for f in np.flatnonzero(known)}

    def follow(start: int, step: int) -> dict[int, np.ndarray]:
        path = [(f, at[f]) for f in range(start, start - step * (s.span + 1), -step)
                if f in at and shots[f] == shots[start]][:s.points]
        taken: dict[int, np.ndarray] = {}
        if len(path) < s.min_anchors:
            return taken
        f, missed = start, 0
        while missed <= s.max_misses:
            f += step
            if not 0 <= f < n or known[f] or shots[f] != shots[start]:
                break
            speed, there = np.polyfit(np.array([g for g, _ in path], float) - f, np.array([p for _, p in path]), 1)
            m = reference[f]
            scale = max(float(np.sqrt(abs(np.linalg.det(m[:2, :2])))), 1e-6)
            if np.hypot(*speed) / scale < s.min_speed * size:
                break
            rows = np.asarray(candidates[f], float).reshape(-1, 5)
            rows = rows[rows[:, 4] >= s.min_score]
            if len(rows):
                here = rows[:, :2] @ m[:2, :2].T + m[:2, 2]
                away = np.hypot(*(here - there).T) / scale
                i = int(np.argmin(away))
                if away[i] <= max(s.gate_sizes * size, s.gate_min_px) * (1 + s.gate_growth * missed):
                    taken[f] = rows[i]
                    path = [(f, here[i]), *path][:s.points]
                    missed = 0
                    continue
            missed += 1
        return taken

    found: dict[int, list[np.ndarray]] = {}
    for start in at:
        for step in (1, -1):
            if 0 <= start + step < n and not known[start + step]:
                for f, row in follow(start, step).items():
                    found.setdefault(f, []).append(row)
    positions, sizes = observations.positions.copy(), observations.sizes.copy()
    for f, ways in found.items():
        # Two different things reached from the two ends: neither is sure.
        if len(ways) == 1 or np.hypot(*(ways[0][:2] - ways[1][:2])) <= size:
            positions[f], sizes[f] = ways[0][:2], (ways[0][2] + ways[0][3]) / 2
    return replace(observations, positions=positions, sizes=sizes)

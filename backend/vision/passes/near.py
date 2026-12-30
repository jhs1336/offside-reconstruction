"""Whose keypoints a scan needs: the people near the ball.

Finding someone's feet and head takes longer than finding everyone's box, and
only those within reach of the ball can have touched it: anyone farther than
``InteractionSettings.max_distance`` body heights from it is never considered
(``interaction``, ``refine``). So the keypoints are looked for only of people
within that, and a wide margin, of everywhere the ball may have been near that
frame: where it was seen in the frames either side, and where the paths of the
breaks near it lead. That changes no number of any touch
(docs/experiments/pass-reliability.md).
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np

from .trajectory import BallObservations, TrajectoryEvent, _apply, shot_frames, to_reference

#: Body heights beyond ``max_distance``, for what the points here leave out:
#: the ball's own error, and a path fitted again with other detections.
MARGIN = 0.75
#: The ball seen up to this many frames before or after counts as near.
AROUND = 6


def ball_near(frames: Sequence[int], observations: BallObservations, events: Sequence[TrajectoryEvent],
              reach: int) -> dict[int, np.ndarray]:
    """Everywhere the ball may have been in each of ``frames``, ``(N, 2)`` in
    that frame's pixels. ``reach``: frames either side of a break that its
    paths are followed."""
    reference, shots = to_reference(observations), shot_frames(observations)
    n = len(observations)
    seen = np.flatnonzero(np.isfinite(observations.positions[:, 0]))
    in_reference = {int(k): _apply(reference[k], observations.positions[k]) for k in seen}
    out = {}
    for f in frames:
        back = np.linalg.inv(reference[f])
        points = []
        for k in range(max(f - AROUND, 0), min(f + AROUND + 1, n)):
            if k in in_reference and shots[k] == shots[f]:
                points += [_apply(back, in_reference[k]), observations.positions[k]]
        for e in events:
            if abs(f - e.time) > reach + 1 or shots[e.frame] != shots[f]:
                continue
            turn = reference[e.frame][:2, :2]
            start = _apply(reference[e.frame], np.asarray(e.point, float))
            velocity = np.asarray(e.velocity_in if f < e.time else e.velocity_out, float)
            # An onset has no path before it: it is taken back along the one after.
            if e.onset:
                velocity = np.asarray(e.velocity_out, float)
            points += [np.asarray(e.point, float), _apply(back, start + turn @ velocity * (f - e.time)),
                       _apply(back, start), np.asarray(e.point, float) + velocity * (f - e.time)]
        out[f] = np.array(points, float).reshape(-1, 2)
    return out


def within_reach(boxes: np.ndarray, points: np.ndarray, distance: float) -> np.ndarray:
    """Which of ``boxes`` ``(N, 4)`` lie within ``distance`` of their own
    heights of any of ``points``."""
    if not len(boxes) or not len(points):
        return np.zeros(len(boxes), bool)
    x, y = points[:, 0][None], points[:, 1][None]
    x0, y0, x1, y1 = (boxes[:, i][:, None] for i in range(4))
    dx = np.maximum(np.maximum(x0 - x, x - x1), 0.0)
    dy = np.maximum(np.maximum(y0 - y, y - y1), 0.0)
    return (np.hypot(dx, dy) <= distance * np.maximum(y1 - y0, 1.0)).any(axis=1)

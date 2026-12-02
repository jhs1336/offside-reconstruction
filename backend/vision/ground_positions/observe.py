"""Keypoints of tracked people, collected while a tracker reads the frames.

``tracking.track_frames`` hands each frame's image and detected people to
an observer while the image is at hand; :class:`TrackPoses` runs the pose
network on them then, so the frames need not be read twice. At the end,
:meth:`TrackPoses.of_tracks` gives each tracked observation its keypoints
(and :meth:`TrackPoses.of_untracked` the people on no track theirs).
"""

from __future__ import annotations

from collections.abc import Callable, Sequence

import numpy as np

from ..detection.models import Detection
from .frame import people_of
from .pose import PoseEstimator


class TrackPoses:
    def __init__(self, estimator: PoseEstimator, every: int = 1) -> None:
        self.estimator = estimator
        self.every = max(1, every)
        self._frames = 0
        self._points: dict[tuple[int, str], np.ndarray] = {}

    def observe(self, frame_index: int, image_rgb: np.ndarray, people: Sequence[Detection]) -> None:
        self._frames += 1
        if (self._frames - 1) % self.every:
            return
        people = people_of(people)
        if not people:
            return
        boxes = np.array([d.box.as_list() for d in people], np.float64)
        for d, p in zip(people, self.estimator.estimate(image_rgb, boxes)):
            self._points[(frame_index, d.id)] = p

    def get(self, frame_index: int, detection_id: str) -> np.ndarray | None:
        return self._points.get((frame_index, detection_id))

    def of_tracks(self, tracking) -> list[tuple[int, int, np.ndarray]]:
        """``(track_id, frame_index, points)`` for every tracked observation
        that has keypoints (``tracking``: ``tracking.PlayerTracking``)."""
        return [(t, f, p) for t, f, _, p in self.of_observations(tracking)]

    def of_observations(self, tracking) -> list[tuple[int, int, str, np.ndarray]]:
        """As ``of_tracks``, with each observation's detection ID."""
        out = []
        for o in tracking.observations:
            p = self._points.get((o.frame_index, o.detection.id))
            if p is not None:
                out.append((o.track_id, o.frame_index, o.detection.id, p))
        return out

    def of_untracked(self, tracking) -> list[tuple[int, str, np.ndarray]]:
        """``(frame_index, detection_id, points)`` for the people on no track."""
        out = []
        for u in getattr(tracking, "untracked", ()):
            p = self._points.get((u.frame_index, u.detection.id))
            if p is not None:
                out.append((u.frame_index, u.detection.id, p))
        return out


def both(*observers: Callable | None) -> Callable:
    """One observer that calls each given one in turn."""
    chosen = [o for o in observers if o is not None]

    def observe(frame_index: int, image_rgb: np.ndarray, people: Sequence[Detection]) -> None:
        for o in chosen:
            o(frame_index, image_rgb, people)

    return observe

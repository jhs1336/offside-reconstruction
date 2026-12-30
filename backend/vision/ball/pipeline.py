"""Detect and track the ball through a run of video frames.

For each frame, in order: the camera's motion since the previous frame is
measured (``tracking.gmc``, with the people's boxes left out when they are
known, e.g. from the player tracks), the ball detector finds the frame's
candidates (with the frames on either side, for a detector that uses
them), and the tracker (``path``) keeps every path the ball may have taken.
At the end the best one is chosen and smoothed, and every frame's point is
labelled with how it was obtained (``models.BallTrackPoint``).

Where the ball is not clearly seen at the incident, a second, slower detector
looks around it, and the path is chosen again with what both found
(``SecondLook``). Where it is, that changes next to nothing
(docs/experiments/ball-detection.md).

A frame listed in ``cuts`` (the first frame of a new shot) ends the
current segment; the camera's motion is not measured across it.
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from collections.abc import Callable, Iterable, Mapping, Sequence
from contextlib import closing
from datetime import datetime, timezone

import numpy as np

from ..ahead import ahead
from ..tracking.gmc import SparseFlowGmc
from ..tracking.models import FrameTime
from .detector import BallDetector, fuse
from .models import (
    BallDetection,
    BallDetectorInfo,
    BallFrameDetections,
    BallTrack,
    BallTrackPoint,
    BallTrackSegment,
)
from .path import PathSettings, PathTracker
from .tracker import BallTracker, BallTrackerSettings, TrackedPoint

Progress = Callable[[int, int], None]

#: How often a point of each kind was within 10 px of the annotated ball on
#: the held-out ``valid`` clips (ball heatmap detector, ``path``'s default
#: settings; docs/experiments/ball-tracking.md). A point's ``reliability``
#: is the share for its kind: a detection by its score, interpolated ones as a
#: whole. A weak detection is only taken where it lies on the ball's path, so it
#: is right about as often as a middling one.
DETECTED_RELIABILITY = ((0.7, 0.99), (0.6, 0.94), (0.5, 0.79), (0.4, 0.74), (0.0, 0.79))
#: Flow and predicted points come from the frame-by-frame tracker only, and are
#: by frames since the last detection.
FLOW_RELIABILITY = (0.80, 0.69)
INTERPOLATED_RELIABILITY = 0.78
PREDICTED_RELIABILITY = (0.54, 0.48, 0.43, 0.30, 0.25, 0.23, 0.17, 0.17)
#: The filter's standard deviation times this is the reported uncertainty:
#: on the same clips, two of these covered 86.5% of the errors (as two
#: standard deviations of a round Gaussian would). The filter alone is
#: overconfident, most of all when predicting: the ball is kicked. The two
#: trackers' filters differ, so each has its own.
UNCERTAINTY_SCALE = {"detected": 2.1, "interpolated": 3.0}
FRAME_BY_FRAME_SCALE = {"detected": 2.4, "flow": 3.2, "interpolated": 2.6, "predicted": 6.0}


@dataclass(frozen=True)
class SecondLook:
    """Another detector for the frames nearest the incident's, if they need it."""

    #: The detector, only loaded when it is needed (``None``: there is none).
    load: Callable[[], BallDetector | None]
    #: The incident's frame, and a frame's RGB image.
    frame_index: int
    image: Callable[[int], np.ndarray]
    #: It looks at this many frames either side.
    frames: int = 12
    #: Not needed when the ball was detected at least this surely in the
    #: incident's frame and this many either side.
    sure: float = 0.5
    sure_frames: int = 2

    def around(self, seen: Iterable[int], frames: int) -> list[int]:
        return [k for k in seen if abs(k - self.frame_index) <= frames]

    def needed(self, points: Iterable[BallTrackPoint], seen: Sequence[int]) -> bool:
        """``points``: the track without it; ``seen``: every frame there is."""
        clear = {p.frame_index for p in points
                 if p.source == "detected" and p.detection is not None and p.detection.confidence >= self.sure}
        return any(k not in clear for k in self.around(seen, self.sure_frames))


def reliability(point: TrackedPoint) -> float:
    if point.source == "detected":
        return next(value for floor, value in DETECTED_RELIABILITY if point.confidence >= floor)
    if point.source == "interpolated":
        return INTERPOLATED_RELIABILITY
    table = FLOW_RELIABILITY if point.source == "flow" else PREDICTED_RELIABILITY
    return table[min(max(point.frames_since_detection, 1), len(table)) - 1]


def uncertainty(point: TrackedPoint, settings: BallTrackerSettings | PathSettings | None = None) -> float:
    scale = FRAME_BY_FRAME_SCALE if isinstance(settings, BallTrackerSettings) else UNCERTAINTY_SCALE
    return point.state.position_std * scale[point.source]


def make_tracker(settings: BallTrackerSettings | PathSettings | None = None,
                 frame_size: tuple[int, int] | None = None) -> BallTracker | PathTracker:
    """The tracker these settings are for: the path over the whole clip
    (``path``, the default) or the frame-by-frame tracker (``tracker``)."""
    if isinstance(settings, BallTrackerSettings):
        return BallTracker(settings, frame_size)
    return PathTracker(settings)


def points_of(points: Iterable[TrackedPoint], times: Sequence[FrameTime],
              settings: BallTrackerSettings | PathSettings) -> list[BallTrackPoint]:
    """A tracker's points as they are stored, frame ``k`` being ``times[k]``."""
    out = []
    for p in points:
        when = times[p.k]
        cand = p.candidate
        out.append(BallTrackPoint(
            frame_index=when.frame_index, pts=when.pts, time_s=when.time_s,
            x=round(float(p.state.mean[0]), 2), y=round(float(p.state.mean[1]), 2), source=p.source,
            uncertainty_px=round(uncertainty(p, settings), 2), reliability=round(reliability(p), 4),
            velocity=(round(float(p.state.mean[2]), 3), round(float(p.state.mean[3]), 3)),
            size=None if p.size is None else round(p.size, 2),
            detection=_detection(cand, when) if cand is not None else None,
            frames_since_detection=p.frames_since_detection if p.source != "interpolated" else p.gap_distance,
            segment=p.segment, kick=p.kick))
    return out


def segments_of(points: Sequence[BallTrackPoint]) -> list[BallTrackSegment]:
    segments = []
    for index in sorted({p.segment for p in points}):
        rows = [p for p in points if p.segment == index]
        counts = {s: sum(1 for p in rows if p.source == s) for s in ("detected", "flow", "interpolated", "predicted")}
        segments.append(BallTrackSegment(segment=index, first_frame_index=rows[0].frame_index,
                                         last_frame_index=rows[-1].frame_index, detected=counts["detected"],
                                         flow=counts["flow"], interpolated=counts["interpolated"],
                                         predicted=counts["predicted"]))
    return segments


def track_ball(frames: Iterable[tuple[FrameTime, np.ndarray]], detector: BallDetector,
               settings: BallTrackerSettings | PathSettings | None = None, fps: float = 25.0, cuts: Iterable[int] = (),
               people: Mapping[int, np.ndarray] | None = None, total: int | None = None,
               progress: Progress | None = None, threshold: float | None = None,
               second: SecondLook | None = None) -> BallTrack:
    """Track the ball through ``frames`` (each its time and RGB image, in
    order). ``people``: frame index -> ``(N, 4)`` boxes of the people in
    it, left out of the camera-motion estimate. ``threshold``: the
    detector's display threshold, recorded with the result. ``second``:
    where another detector looks too, if the ball is not clear there; its
    frames count in the progress whether or not they are needed."""
    start = time.perf_counter()
    settings = settings or PathSettings()
    cut_frames = {int(c) for c in cuts}
    temporal = bool(getattr(detector, "temporal", False))
    gmc = SparseFlowGmc()
    tracker: BallTracker | PathTracker | None = None
    times: list[FrameTime] = []
    steps: list[tuple[np.ndarray, np.ndarray | None, bool]] = []
    found: list[BallFrameDetections] = []
    warnings: list[str] = []
    size = (0, 0)
    done = 0

    # Frame k is detected once frame k+1 has arrived (a temporal detector
    # looks at both neighbours), so keep three frames in hand.
    window: list[tuple[FrameTime, np.ndarray, np.ndarray | None, bool]] = []

    def process(i: int, following: np.ndarray | None) -> None:
        nonlocal tracker, done
        when, image, warp, cut = window[i]
        previous = window[i - 1][1] if i > 0 else None
        t0 = time.perf_counter()
        candidates = detector.detect(image, previous if not cut else None, following)
        elapsed = time.perf_counter() - t0
        if tracker is None:
            tracker = make_tracker(settings, (image.shape[1], image.shape[0]))
        tracker.step(candidates, warp, cut, image)
        times.append(when)
        steps.append((candidates, warp, cut))
        found.append(BallFrameDetections(
            frame_index=when.frame_index, pts=when.pts, time_s=when.time_s, image_size=(image.shape[1], image.shape[0]),
            detections=[_detection(c, when) for c in candidates], elapsed_s=round(elapsed, 4),
            camera=None if warp is None else tuple(round(float(v), 6) for v in np.asarray(warp, float).ravel()),
            cut=bool(cut)))
        done += 1
        if progress is not None:
            progress(done, (total or 0) + (2 * second.frames + 1 if second is not None and total else 0))

    def moved() -> Iterable[tuple[FrameTime, np.ndarray, np.ndarray | None, bool]]:
        """Each frame with the camera's motion since the one before."""
        for n, (when, image) in enumerate(frames):
            cut = when.frame_index in cut_frames and n > 0
            if cut:
                gmc.reset()
            boxes = np.asarray(people.get(when.frame_index, ()) if people else (), float).reshape(-1, 4)
            estimate = gmc.apply(image, boxes)
            yield when, image, estimate.affine if estimate.ok and not cut and n > 0 else None, cut

    with closing(ahead(moved())) as coming:
        for when, image, warp, cut in coming:
            size = (image.shape[1], image.shape[0])
            window.append((when, image, warp, cut))
            if len(window) >= 2:
                # The newest frame is the following frame of the one before it,
                # unless a cut lies between them.
                process(len(window) - 2, None if cut or not temporal else image)
            if len(window) > 2:
                window.pop(0)
    if not window:
        raise ValueError("No frames to track.")
    process(len(window) - 1, None)

    track_points = points_of(tracker.finish() if tracker is not None else [], times, settings)
    looked_again = 0
    if second is not None:
        seen = [t.frame_index for t in times]
        frames_again = second.around(seen, second.frames)
        other = second.load() if frames_again and second.needed(track_points, seen) else None
        if other is not None:
            for k in frames_again:
                i = seen.index(k)
                t0 = time.perf_counter()
                candidates = fuse(steps[i][0], other.detect(second.image(k)))
                steps[i] = (candidates, *steps[i][1:])
                found[i] = found[i].model_copy(update={
                    "detections": [_detection(c, times[i]) for c in candidates],
                    "elapsed_s": round((found[i].elapsed_s or 0.0) + time.perf_counter() - t0, 4)})
                looked_again += 1
                if progress is not None:
                    progress(done + looked_again, (total or 0) + 2 * second.frames + 1 if total else 0)
            tracker = make_tracker(settings, size)
            for step in steps:
                tracker.step(*step)
            track_points = points_of(tracker.finish(), times, settings)
    segments = segments_of(track_points)
    resets = sum(cut for _, _, cut in steps)
    if resets:
        warnings.append(f"The picture cut to another view {resets} time{'s' if resets > 1 else ''}; "
                        "the ball is not followed across a cut.")
    if not track_points:
        warnings.append("The ball was not found clearly enough to follow in these frames.")
    info = detector.info()
    return BallTrack(
        created_at=datetime.now(timezone.utc),
        detector=BallDetectorInfo(name=str(info.get("name")), weights=info.get("weights"),
                                  trained_on=info.get("trained_on"), device=info.get("device"),
                                  keep_threshold=float(info.get("keep_threshold", 0.0)),
                                  threshold=threshold if threshold is not None else info.get("threshold"),
                                  settings={**{k: v for k, v in info.items()
                                               if k not in ("name", "weights", "trained_on", "device",
                                                            "keep_threshold", "threshold")},
                                            **({"second_look_frames": looked_again} if second is not None else {})}),
        tracker={k: v for k, v in settings.as_dict().items()},
        first_frame_index=times[0].frame_index, last_frame_index=times[-1].frame_index, fps=fps,
        points=track_points, segments=segments, frames=found, warnings=warnings,
        elapsed_s=round(time.perf_counter() - start, 3),
    )


def _detection(c: np.ndarray, when: FrameTime) -> BallDetection:
    return BallDetection(x=round(float(c[0]), 2), y=round(float(c[1]), 2), width=round(max(float(c[2]), 0.0), 2),
                         height=round(max(float(c[3]), 0.0), 2), confidence=round(float(np.clip(c[4], 0, 1)), 4),
                         frame_index=when.frame_index, pts=when.pts, time_s=when.time_s)

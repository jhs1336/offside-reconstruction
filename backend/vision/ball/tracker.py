"""Following the ball from frame to frame.

The tracker takes each frame's ball candidates (``detector``), the
camera's motion since the previous frame (``tracking.gmc``) and,
optionally, the image, and keeps one estimate of where the ball is:

1. **Motion prediction.** The motion filter (``kalman``) moves the last
   estimate on by one frame, through the ball's own velocity and the
   camera's motion. Its uncertainty grows every frame without a
   measurement.
2. **Association.** Candidates scoring at least ``associate_threshold``
   whose distance from the prediction is plausible (squared Mahalanobis
   distance under ``gate_chi2``, or within ``gate_min_px``) are
   considered; the one with the best ``log(score) - d^2 / 2`` (likely
   both as a ball and as the next position) updates the filter. The frame
   is **detected**.
   **Kicks.** A kicked or deflected ball leaves the constant-velocity
   gate at once. With no candidate in the gate, the most confident one
   within ``kick_radius_px`` of the prediction that scores at least
   ``kick_threshold`` is taken, after the velocity's uncertainty is widened
   by ``kick_velocity_std`` (the ball may now be going anywhere). The
   frame is **detected**.
3. **Optical flow.** With no candidate in the gate, the ball's previous
   position is followed into this frame (``flow``); a result inside the
   gate updates the filter with a larger noise, at most
   ``max_flow_frames`` frames in a row. The frame is **flow**.
4. **Coasting.** Otherwise the prediction stands, unmeasured. The frame is
   **predicted**. After ``max_coast_frames`` such frames, or once the
   uncertainty passes ``max_uncertainty_px`` or the prediction leaves the
   picture, the ball is lost and the segment ends. While coasting, a
   candidate elsewhere scoring at least ``restart_threshold`` starts a new
   segment there (the ball was passed while unseen, or the old track was
   on something else).
5. **Starting.** With no segment running, the best candidate scoring at
   least ``start_threshold`` starts one. A segment that ends with fewer
   than ``min_detections`` detections is dropped: one or two confident
   frames of a sock or a head are not a ball's path.
6. **Smoothing.** When the run is over, each segment is smoothed
   backwards (``kalman.smooth``): a frame's position then uses the
   detections after it as well, which bridges a gap from both ends and
   takes the jitter out of the detections.

Every point says how it was obtained. Unmeasured frames between two
detections of a segment are **interpolated** (bridged by the smoother);
those after a segment's last detection, extrapolated by the motion model
alone, stay **predicted**. Only **detected** points are the ball seen in
that frame: the reliability and uncertainty of the others are lower and
higher, as measured in docs/experiments/ball-tracking.md.

A cut (the first frame of a new shot) ends the segment: the ball cannot be
followed across one.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import asdict, dataclass, field

import numpy as np

from .flow import DEFAULT_FLOW, FlowSettings, follow
from .kalman import BallKalman, Gaussian, smooth


@dataclass(frozen=True)
class BallTrackerSettings:
    """Defaults chosen on the held-out ``valid`` clips with the ball heatmap
    detector's candidates (docs/experiments/ball-tracking.md)."""

    #: Random acceleration of the ball (pixels per frame squared).
    acceleration_px: float = 6.0
    initial_velocity_std: float = 20.0
    #: Measurement noise of a detection and of optical flow (pixels).
    detection_std_px: float = 2.0
    flow_std_px: float = 8.0
    #: Gate: squared Mahalanobis distance (2 dof; 13.8 is 99.9%), or at
    #: least this many pixels.
    gate_chi2: float = 13.8
    gate_min_px: float = 10.0
    associate_threshold: float = 0.4
    #: A kick: a candidate this confident, this close to the prediction,
    #: restarts the velocity (``kick_radius_px`` 0: no kicks).
    kick_threshold: float = 0.3
    kick_radius_px: float = 80.0
    kick_velocity_std: float = 30.0
    start_threshold: float = 0.5
    restart_threshold: float = 0.8
    max_coast_frames: int = 8
    max_flow_frames: int = 2
    max_uncertainty_px: float = 80.0
    #: A prediction this far outside the picture (pixels) is lost.
    outside_margin_px: float = 20.0
    min_detections: int = 3
    use_flow: bool = True
    smooth: bool = True
    flow: FlowSettings = DEFAULT_FLOW

    def as_dict(self) -> dict:
        return asdict(self)


@dataclass
class TrackedPoint:
    """One frame of a segment (``k``: the frame's position in the run)."""

    k: int
    segment: int
    source: str  # detected | flow | interpolated | predicted
    state: Gaussian
    #: The associated candidate (``x, y, w, h, score``), for detected points.
    candidate: np.ndarray | None = None
    size: float | None = None
    frames_since_detection: int = 0
    #: Frames to the nearest detection on either side (interpolated points).
    gap_distance: int = 0
    confidence: float = 0.0
    #: Whether the kick rule took this frame's detection (see the module
    #: doc): the ball left the constant-velocity gate, kicked or deflected.
    kick: bool = False


@dataclass
class _Segment:
    index: int
    filtered: list[Gaussian] = field(default_factory=list)
    predicted: list[Gaussian] = field(default_factory=list)
    transitions: list[np.ndarray] = field(default_factory=list)
    points: list[TrackedPoint] = field(default_factory=list)

    @property
    def detections(self) -> int:
        return sum(1 for p in self.points if p.source == "detected")


Image = np.ndarray | Callable[[], np.ndarray] | None


def _get(image: Image) -> np.ndarray | None:
    return image() if callable(image) else image


class BallTracker:
    """Feed frames in order with ``step``; ``finish`` returns the points."""

    def __init__(self, settings: BallTrackerSettings | None = None, frame_size: tuple[int, int] | None = None) -> None:
        self.settings = settings or BallTrackerSettings()
        self.kf = BallKalman(self.settings.acceleration_px, self.settings.initial_velocity_std)
        self.frame_size = frame_size  # (width, height)
        self._segments: list[_Segment] = []
        self._current: _Segment | None = None
        self._k = -1
        self._coast = 0
        self._flow_run = 0
        self._size = 12.0
        self._last_confidence = 0.0
        self._previous_image: Image = None

    # --- the forward pass -------------------------------------------------
    def step(self, candidates: np.ndarray, warp: np.ndarray | None = None, cut: bool = False,
             image: Image = None) -> TrackedPoint | None:
        """One frame: its ``(N, 5)`` candidates, the camera's motion from
        the previous frame (``None``: unknown, taken as still), whether it
        starts a new shot, and its RGB image (or a function returning it;
        needed only for optical flow). Returns the frame's forward
        estimate (before smoothing), or ``None``."""
        s = self.settings
        self._k += 1
        k = self._k
        candidates = np.asarray(candidates, float).reshape(-1, 5)
        if cut:
            self._end()
        previous_image, self._previous_image = self._previous_image, image
        if self._current is None:
            return self._start(k, candidates)

        seg = self._current
        last = seg.filtered[-1]
        prior, f = self.kf.predict(last, warp)
        chosen = self._associate(prior, candidates)
        kicked = False
        if chosen is None:
            chosen = self._kick(prior, candidates)
            if chosen is not None:
                kicked = True
                prior = Gaussian(prior.mean.copy(), prior.cov.copy())
                prior.cov[2, 2] += s.kick_velocity_std ** 2
                prior.cov[3, 3] += s.kick_velocity_std ** 2
        if chosen is not None:
            c = candidates[chosen]
            post = self.kf.update(prior, c[:2], s.detection_std_px)
            self._size = float((c[2] + c[3]) / 2)
            self._last_confidence = float(c[4])
            self._coast = 0
            self._flow_run = 0
            return self._add(seg, k, "detected", prior, post, f, candidate=c, kick=kicked)

        # No detection: try to restart elsewhere, then flow, then coast.
        strong = candidates[candidates[:, 4] >= s.restart_threshold] if len(candidates) else candidates
        if len(strong):
            self._end()
            return self._start(k, candidates)
        self._coast += 1
        post, source = prior, "predicted"
        if s.use_flow and self._flow_run < s.max_flow_frames and previous_image is not None and image is not None:
            a, b = _get(previous_image), _get(image)
            found = None
            if a is not None and b is not None:
                found = follow(a, b, last.position, prior.position, self._size, s.flow)
            if found is not None and self._gated(prior, found, s.flow_std_px):
                post, source = self.kf.update(prior, found, s.flow_std_px), "flow"
                self._flow_run += 1
        if source == "predicted":
            self._flow_run = s.max_flow_frames  # flow does not resume until the next detection
        if self._lost(post):
            self._end()
            return None
        return self._add(seg, k, source, prior, post, f)

    def _associate(self, prior: Gaussian, candidates: np.ndarray) -> int | None:
        s = self.settings
        best, best_value = None, -np.inf
        for i, c in enumerate(candidates):
            if c[4] < s.associate_threshold:
                continue
            d2 = self.kf.mahalanobis2(prior, c[:2], s.detection_std_px)
            near = float(np.hypot(*(c[:2] - prior.position))) <= s.gate_min_px
            if d2 > s.gate_chi2 and not near:
                continue
            value = np.log(max(c[4], 1e-6)) - 0.5 * min(d2, s.gate_chi2)
            if value > best_value:
                best, best_value = i, value
        return best

    def _kick(self, prior: Gaussian, candidates: np.ndarray) -> int | None:
        s = self.settings
        if s.kick_radius_px <= 0 or not len(candidates):
            return None
        near = np.hypot(candidates[:, 0] - prior.position[0], candidates[:, 1] - prior.position[1])
        ok = (near <= s.kick_radius_px) & (candidates[:, 4] >= s.kick_threshold)
        if not ok.any():
            return None
        return int(np.flatnonzero(ok)[np.argmax(candidates[ok, 4])])

    def _gated(self, prior: Gaussian, z: np.ndarray, std: float) -> bool:
        s = self.settings
        return (self.kf.mahalanobis2(prior, z, std) <= s.gate_chi2
                or float(np.hypot(*(z - prior.position))) <= s.gate_min_px)

    def _lost(self, g: Gaussian) -> bool:
        s = self.settings
        if self._coast > s.max_coast_frames or g.position_std > s.max_uncertainty_px:
            return True
        if self.frame_size is not None:
            w, h = self.frame_size
            x, y = g.position
            m = s.outside_margin_px
            if x < -m or y < -m or x > w + m or y > h + m:
                return True
        return False

    def _start(self, k: int, candidates: np.ndarray) -> TrackedPoint | None:
        s = self.settings
        if not len(candidates):
            return None
        best = int(np.argmax(candidates[:, 4]))
        c = candidates[best]
        if c[4] < s.start_threshold:
            return None
        seg = _Segment(index=len(self._segments))
        self._segments.append(seg)
        self._current = seg
        self._coast = 0
        self._flow_run = 0
        self._size = float((c[2] + c[3]) / 2)
        self._last_confidence = float(c[4])
        g = self.kf.initiate(c[:2], s.detection_std_px)
        return self._add(seg, k, "detected", g, g, np.eye(4), candidate=c)

    def _add(self, seg: _Segment, k: int, source: str, prior: Gaussian, post: Gaussian, f: np.ndarray,
             candidate: np.ndarray | None = None, kick: bool = False) -> TrackedPoint:
        seg.predicted.append(prior)
        seg.filtered.append(post)
        seg.transitions.append(f)
        point = TrackedPoint(k=k, segment=seg.index, source=source, state=post, candidate=candidate,
                             size=self._size, frames_since_detection=self._coast,
                             confidence=float(candidate[4]) if candidate is not None else self._last_confidence,
                             kick=kick)
        seg.points.append(point)
        return point

    def _end(self) -> None:
        self._current = None
        self._coast = 0
        self._flow_run = 0

    # --- the backward pass ------------------------------------------------
    def finish(self) -> list[TrackedPoint]:
        """Every kept segment's points, smoothed, with their final sources."""
        self._end()
        out: list[TrackedPoint] = []
        kept = [seg for seg in self._segments if seg.detections >= self.settings.min_detections]
        for new_index, seg in enumerate(kept):
            states = (smooth(seg.filtered, seg.predicted, seg.transitions) if self.settings.smooth
                      else list(seg.filtered))
            detected = [i for i, p in enumerate(seg.points) if p.source == "detected"]
            last_detection = detected[-1] if detected else -1
            for i, (p, g) in enumerate(zip(seg.points, states)):
                p.segment = new_index
                p.state = g
                if p.source != "detected":
                    before = max((j for j in detected if j < i), default=None)
                    after = min((j for j in detected if j > i), default=None)
                    if p.source == "predicted" and i < last_detection:
                        p.source = "interpolated"
                    p.gap_distance = min(i - before if before is not None else 10 ** 6,
                                         after - i if after is not None else 10 ** 6)
                out.append(p)
        return out


def run_tracker(frames, settings: BallTrackerSettings | None = None,
                frame_size: tuple[int, int] | None = None) -> list[TrackedPoint]:
    """``frames``: ``(candidates, warp, cut, image)`` per frame, in order."""
    tracker = BallTracker(settings, frame_size)
    for candidates, warp, cut, image in frames:
        tracker.step(candidates, warp, cut, image)
    return tracker.finish()

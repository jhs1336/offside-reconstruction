"""Camera pose estimation at selected frames: the keyframes.

Optical flow follows the camera from frame to frame but drifts, and it
cannot say where the pitch is. Keyframes can: each is calibrated directly
(the hybrid automatic calibration and the camera behind it), or is the
incident's saved calibration, which the user has checked. The track
(``solve``) passes through the keyframes and follows the flow between them.

**Which frames** (:func:`select_keyframes`), in order of priority:

1. ``incident``: the incident frame, the one that matters most;
2. ``after_lost_tracking``: either side of a pair the features could not
   follow (fast motion, blur), since the flow cannot bridge it;
3. ``motion``: wherever the picture has moved by a quarter of its width,
   or zoomed by 15%, since the last keyframe, so new parts of the pitch
   are anchored before the flow's drift grows;
4. ``shot_end``: just inside both ends of the shot, so the track is never
   extrapolated far;
5. ``interval``: every ``interval_s`` seconds, counted from the incident.

A static camera needs only the incident frame (and the shot's ends, as a
check, unless the incident's calibration was saved by the user). A
keyframe that fails to calibrate is retried a few frames away (``retry``).

**Reliability.** Automatic calibrations rated high or medium are used;
low ones are reported but not used. Each keyframe's ground mapping is
given a noise level for the solve: tighter for a saved calibration than
for an automatic one, and for high than for medium.
"""

from __future__ import annotations

import math
import threading
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field, replace
from typing import TYPE_CHECKING, Literal, Protocol

import numpy as np

from ..camera_model.camera import Camera
from ..camera_model.models import CameraModel, camera_of
from ..hybrid_calibration.lens import undistort
from ..models import PitchDimensions
from .models import FrameMotion
from .source import WORKING_WIDTH

if TYPE_CHECKING:
    from ..hybrid_calibration.calibrator import PreparedFrame

#: Priority of the reasons for choosing a keyframe, highest first.
#: ``anchor`` stands in for ``incident`` in a shot with no incident.
REASONS = ("incident", "anchor", "after_lost_tracking", "motion", "shot_end", "interval", "retry")


@dataclass(frozen=True)
class KeyframeSettings:
    interval_s: float = 1.0
    #: A keyframe once the picture has moved by this share of its width, or
    #: the focal length changed by this much (relative, as ``|log|``).
    max_shift: float = 0.25
    max_zoom: float = 0.15
    #: Shot ends: this many frames inside them.
    end_margin: int = 2
    #: Keyframes at least this many frames apart.
    min_gap: int = 3
    max_keyframes: int = 40
    #: Offsets tried, in order, when a keyframe fails (frames).
    retry_offsets: tuple[int, ...] = (3, -3, 7, -7)
    #: Noise of the ground mapping by source (px at the working width).
    saved_sigma_px: float = 1.0
    high_sigma_px: float = 1.5
    medium_sigma_px: float = 3.0
    #: Automatic calibrations rated these are used.
    usable: tuple[str, ...] = ("high", "medium")
    #: Grid step for sampling the visible pitch (px at the working width),
    #: and how far outside the pitch a sample may be (m).
    grid_px: float = 48.0
    pitch_margin_m: float = 3.0


@dataclass(frozen=True)
class KeyframeCalibration:
    """One frame calibrated directly."""

    #: Pitch ``(x, z, 1)`` to undistorted image, positive depth on the
    #: visible pitch, and the lens (``hybrid_calibration.lens``).
    homography: np.ndarray
    lens_k: float
    width: int
    height: int
    dimensions: PitchDimensions
    source: Literal["saved", "automatic"]
    #: The hybrid's confidence (``saved`` for a stored calibration).
    confidence: str | None
    #: The camera fitted to this frame alone, its rating and the one-sigma
    #: uncertainty of its position (m); ``None`` without one.
    camera: Camera | None = None
    camera_rating: str | None = None
    position_sigma_m: np.ndarray | None = None
    reliable: bool = True
    #: Noise of the ground mapping (px at the working width).
    sigma_px: float = 2.0
    #: Manual calibrations fit no lens: their ``lens_k = 0`` is not measured.
    lens_measured: bool = True
    note: str | None = None

    def visible_pitch(self, step_px: float = 48.0, margin_m: float = 3.0, limit: int = 80) -> np.ndarray:
        """Pitch points (m) seen in the frame: an image grid mapped onto the
        pitch, kept on it or within ``margin_m`` of it, at most ``limit``."""
        w, h = self.width, self.height
        step = step_px * w / WORKING_WIDTH
        us, vs = np.meshgrid(np.arange(step / 2, w, step), np.arange(step / 2, h, step))
        grid = undistort(np.column_stack([us.ravel(), vs.ravel()]), self.lens_k, w, h)
        try:
            inv = np.linalg.inv(self.homography)
        except np.linalg.LinAlgError:
            return np.zeros((0, 2))
        q = np.column_stack([grid, np.ones(len(grid))]) @ inv.T
        with np.errstate(divide="ignore", invalid="ignore"):
            pitch = q[:, :2] / q[:, 2:3]
            depth = np.column_stack([pitch, np.ones(len(pitch))]) @ self.homography[2]
        d = self.dimensions
        keep = np.isfinite(depth) & (depth > 0) & np.all(np.isfinite(pitch), axis=1)
        keep &= (pitch[:, 0] >= -margin_m) & (pitch[:, 0] <= d.length + margin_m)
        keep &= (pitch[:, 1] >= -margin_m) & (pitch[:, 1] <= d.width + margin_m)
        pitch = pitch[keep]
        if len(pitch) > limit:
            pitch = pitch[np.linspace(0, len(pitch) - 1, limit).round().astype(int)]
        return pitch

    def to_image_undistorted(self, pitch: np.ndarray) -> np.ndarray:
        q = np.column_stack([pitch, np.ones(len(pitch))]) @ self.homography.T
        with np.errstate(divide="ignore", invalid="ignore"):
            return q[:, :2] / q[:, 2:3]


def _oriented(h: np.ndarray, width: int, height: int) -> np.ndarray:
    """``h`` scaled so the pitch seen at the frame centre has positive depth."""
    h = np.asarray(h, dtype=np.float64)
    try:
        q = np.linalg.solve(h, np.array([width / 2, height / 2, 1.0]))
    except np.linalg.LinAlgError:
        return h
    if abs(q[2]) > 1e-12 and (h[2] @ (q / q[2])) < 0:
        return -h
    return h


def _camera(model: CameraModel | None) -> tuple[Camera | None, str | None, np.ndarray | None]:
    if model is None or model.status != "ok":
        return None, None, None
    try:
        cam = camera_of(model)
    except ValueError:
        return None, None, None
    sigma = None if model.uncertainty is None else np.array(model.uncertainty.position_m, dtype=np.float64)
    return cam, None if model.quality is None else model.quality.rating, sigma


def keyframe_from_mapping(homography, lens_k: float, width: int, height: int, dims: PitchDimensions,
                          camera: CameraModel | None, *, source: Literal["saved", "automatic"] = "saved",
                          confidence: str | None = "saved", lens_measured: bool = True,
                          settings: KeyframeSettings = KeyframeSettings()) -> KeyframeCalibration:
    """A keyframe from a stored ground mapping (a saved calibration)."""
    cam, rating, sigma = _camera(camera)
    return KeyframeCalibration(
        homography=_oriented(homography, width, height), lens_k=float(lens_k), width=width, height=height,
        dimensions=dims, source=source, confidence=confidence, camera=cam, camera_rating=rating,
        position_sigma_m=sigma, reliable=True, sigma_px=settings.saved_sigma_px, lens_measured=lens_measured)


def keyframe_from_hybrid(result, settings: KeyframeSettings = KeyframeSettings()) -> KeyframeCalibration | None:
    """A keyframe from a ``HybridCalibration``; ``None`` when it failed."""
    if result.status != "ok" or result.homography_pitch_to_image is None or result.dimensions is None:
        return None
    cam, rating, sigma = _camera(result.camera)
    confidence = result.confidence
    reliable = confidence in settings.usable
    sigma_px = settings.high_sigma_px if confidence == "high" else settings.medium_sigma_px
    note = None if reliable else (" ".join(result.warnings[:2]) or f"Rated {confidence}.")
    return KeyframeCalibration(
        homography=_oriented(result.homography_pitch_to_image, result.image_width, result.image_height),
        lens_k=float(result.lens_k), width=result.image_width, height=result.image_height,
        dimensions=result.dimensions, source="automatic", confidence=confidence, camera=cam, camera_rating=rating,
        position_sigma_m=sigma, reliable=reliable, sigma_px=sigma_px, note=note)


class KeyframeCalibrator(Protocol):
    """Calibrates frames (RGB, source size). ``dims`` is the pitch size to
    use (``None``: the default, measured from the frame where it can be),
    held fixed when ``fixed_size``; ``position_m`` is where the camera is
    expected (a prior that also decides which end of the pitch is which).

    One that also has ``with_lines`` (see :class:`HybridKeyframes`) lets the
    shot be fitted to the frames' line pixels (``shot_lines``)."""

    def __call__(self, images: Sequence[np.ndarray], dims: PitchDimensions | None, fixed_size: bool,
                 position_m: tuple[float, float, float] | None) -> list[KeyframeCalibration | None]: ...


@dataclass
class HybridKeyframes:
    """:class:`KeyframeCalibrator` with the hybrid automatic calibration.
    ``lock`` serialises use of the calibrator with other callers;
    ``line_colours`` (a ``line_colours.LineColourFilter``) keeps only lines
    of the chosen colours. A pitch size known for the video holds the length
    and/or width of ``known`` (``known_size``) in every keyframe."""

    calibrator: object  # hybrid_calibration.HybridCalibrator
    lock: threading.Lock | None = None
    settings: KeyframeSettings = field(default_factory=KeyframeSettings)
    batch: int = 4
    line_colours: object | None = None
    known: PitchDimensions | None = None
    known_size: tuple[bool, bool] = (False, False)
    #: Runs the detectors on frames as they see them (BGR); default: the
    #: calibrator's ``prepare_batch``.
    prepare: Callable[[Sequence[np.ndarray]], list] | None = None

    def __call__(self, images: Sequence[np.ndarray], dims: PitchDimensions | None, fixed_size: bool,
                 position_m: tuple[float, float, float] | None) -> list[KeyframeCalibration | None]:
        return [c for c, _ in self.with_lines(images, dims, fixed_size, position_m)]

    def with_lines(self, images: Sequence[np.ndarray], dims: PitchDimensions | None, fixed_size: bool,
                   position_m: tuple[float, float, float] | None
                   ) -> list[tuple[KeyframeCalibration | None, PreparedFrame]]:
        """Each frame's calibration, if any, and what the detectors found in
        it: line pixels are of use to the shot also where one frame's are too
        few to calibrate it."""
        import cv2

        from ..camera_model.refine import CameraPrior
        from ..hybrid_calibration.calibrator import fit_prepared, known_size_settings
        from ..line_colours import apply_line_colours
        from ..pitch_model import DEFAULT_PITCH

        cal = self.calibrator
        hybrid = cal.settings
        if self.known is not None and any(self.known_size):
            base = dims or self.known
            dims = base.model_copy(update={k: getattr(self.known, k) for k, on in
                                           zip(("length", "width"), self.known_size) if on})
        if fixed_size:
            hybrid = replace(hybrid, fit=replace(hybrid.fit, pitch_size=False))
        else:
            hybrid = known_size_settings(hybrid, *self.known_size)
        prior = None if position_m is None else CameraPrior(tuple(float(v) for v in position_m), 5.0, ("track",))
        out: list[tuple[KeyframeCalibration | None, PreparedFrame]] = []
        for start in range(0, len(images), self.batch):
            chunk = [apply_line_colours(cv2.cvtColor(np.ascontiguousarray(im), cv2.COLOR_RGB2BGR), self.line_colours)
                     for im in images[start:start + self.batch]]
            with self.lock or _NoLock():
                for frame in (self.prepare or cal.prepare_batch)(chunk):
                    result = fit_prepared(frame, dims or DEFAULT_PITCH, hybrid, cal.rules, camera_prior=prior)
                    out.append((keyframe_from_hybrid(result, self.settings), frame))
        return out


class _NoLock:
    def __enter__(self) -> None:
        return None

    def __exit__(self, *exc: object) -> None:
        return None


def _better(a: str, b: str) -> bool:
    return REASONS.index(a) < REASONS.index(b)


def select_keyframes(first: int, last: int, anchor: int, times: Sequence[float], motions: Sequence[FrameMotion],
                     width: int, settings: KeyframeSettings = KeyframeSettings(), static: bool = False,
                     anchor_saved: bool = False, anchor_reason: str = "incident") -> dict[int, str]:
    """Keyframes for the shot ``first..last`` (positions in the clip, as are
    ``anchor``, ``times`` and ``motions``: the motion into each frame), each
    with the reason it was chosen."""
    s = settings
    chosen: dict[int, str] = {}

    def add(i: int, reason: str, force: bool = False) -> None:
        i = min(max(i, first), last)
        near = [j for j in chosen if abs(j - i) < s.min_gap and not force]
        if not near:
            chosen[i] = reason
            return
        for j in near:  # keep the stronger reason, at its own frame
            if _better(reason, chosen[j]) and chosen[j] != anchor_reason:
                del chosen[j]
                chosen[i] = reason
                return

    add(anchor, anchor_reason)
    if static:
        if not anchor_saved:
            add(first + s.end_margin, "shot_end")
            add(last - s.end_margin, "shot_end")
        return dict(sorted(chosen.items()))
    # Either side of a pair the features could not follow: the flow cannot
    # bridge it, so each side needs its own keyframe, however close.
    for i in range(first + 1, last + 1):
        if not motions[i].tracked:
            add(i - 1, "after_lost_tracking", force=i - 1 not in chosen)
            add(i, "after_lost_tracking", force=i not in chosen)
    # Walk out from the anchor, accumulating the picture's motion.
    for step in (1, -1):
        shift = np.zeros(2)
        zoom = 0.0
        i = anchor
        while first <= i + step <= last:
            j = i + step
            m = motions[max(i, j)]  # the pair between i and j
            if m.tracked:
                shift += np.array(m.shift_px) * (WORKING_WIDTH / width) * step
                zoom += math.log(m.scale) * step
            i = j
            if j in chosen:
                shift[:] = 0.0
                zoom = 0.0
                continue
            if np.hypot(*shift) >= s.max_shift * WORKING_WIDTH or abs(zoom) >= s.max_zoom:
                add(j, "motion")
                shift[:] = 0.0
                zoom = 0.0
    add(first + s.end_margin, "shot_end")
    add(last - s.end_margin, "shot_end")
    t0 = times[anchor]
    k = 1
    while True:
        added = False
        for t in (t0 + k * s.interval_s, t0 - k * s.interval_s):
            if times[first] - 1e-9 <= t <= times[last] + 1e-9:
                i = int(np.argmin(np.abs(np.asarray(times[first:last + 1]) - t))) + first
                add(i, "interval")
                added = True
        if not added:
            break
        k += 1
    if len(chosen) > s.max_keyframes:
        ranked = sorted(chosen, key=lambda i: (REASONS.index(chosen[i]), abs(i - anchor)))
        chosen = {i: chosen[i] for i in ranked[: s.max_keyframes]}
    return dict(sorted(chosen.items()))


def retry_frames(failed: int, first: int, last: int, taken: Sequence[int],
                 settings: KeyframeSettings = KeyframeSettings()) -> list[int]:
    """Frames to try instead of a keyframe that failed, nearest first."""
    out = []
    for off in settings.retry_offsets:
        j = failed + off
        if first <= j <= last and all(abs(j - t) >= settings.min_gap for t in taken if t != failed):
            out.append(j)
    return out


Progress = Callable[[str, int, int], None]

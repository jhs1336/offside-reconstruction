"""From video frames to the camera of every frame of a shot.

1. **Window.** The frames around the incident (``before_s`` and
   ``after_s`` seconds).
2. **Scan** (:func:`scan`), one pass in order: the broadcast graphics
   (``graphics``, from frames sampled across the window), then for each
   frame its colour histogram, the optical flow from the frame before
   (``flow``) and whether it repeats that frame.
3. **Shots** (``shots``): the cuts and transitions in the window. The
   analysis keeps to the one continuous shot that holds the incident.
4. **Movement** (``motion``): how the picture moved into each frame, and
   whether the camera moved at all.
5. **Keyframes** (``keyframes``): frames chosen by interval, motion and
   lost tracking, calibrated directly. The incident's saved calibration,
   if any, is the first and is never overruled; otherwise the incident
   frame is calibrated first, and fixes the pitch size and which end is
   which for the others.
6. **Solve** (``solve``): one camera centre for the shot and each frame's
   rotation, zoom and lens, fitted to the keyframes and the flow together.
7. **Lines** (``shot_lines``): the same camera, fitted to the painted lines of
   every keyframe at once, those too weak to be calibrated alone included.
   When no keyframe is reliable, this is what the shot rests on.

:func:`track_incident` does this for the incident's shot.
:func:`track_clip` does it for every shot of a clip in turn, calibrating
each afresh after a cut (the camera is never carried across one); the app
uses the incident's shot only, for now.
"""

from __future__ import annotations

import math
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

import numpy as np

from ..compare import marking_distances
from ..models import PitchDimensions
from .flow import FlowSettings, FlowTracker, PairMotion
from .graphics import GraphicsSettings, graphics_mask
from .keyframes import KeyframeCalibration, KeyframeCalibrator, KeyframeSettings, retry_frames, select_keyframes
from .models import (
    CameraTrack,
    FrameMotion,
    FrameUncertainty,
    MovementSummary,
    Shot,
    ShotBoundary,
    LineFrame,
    TrackedFrame,
    TrackKeyframe,
    TrackLines,
)
from .motion import MovementSettings, classify, is_static
from .shot_lines import RescueSettings, ShotLines, ShotLinesSettings, fit_shot_lines, rescue_shot
from .shots import ShotSettings, detect_boundaries, split_shots
from .solve import Anchor, ShotSolution, SolveSettings, solve_shot
from .source import WORKING_WIDTH, FrameSource, prepare

if TYPE_CHECKING:
    from ..hybrid_calibration.calibrator import PreparedFrame

Progress = Callable[[str, int, int], None]


@dataclass(frozen=True)
class TrackingSettings:
    #: Seconds examined before and after the incident frame.
    before_s: float = 4.0
    after_s: float = 4.0
    #: At most this many frames are examined.
    max_frames: int = 750
    #: Shots shorter than this are not tracked (frames).
    min_shot_frames: int = 5
    #: A frame whose mean grey difference from the one before is below this
    #: (0-255, small image) repeats it.
    repeat_difference: float = 0.25
    #: Uncertainty (px at the working width, near the frame corners) above
    #: which a frame is flagged.
    uncertain_px: float = 5.0
    graphics: GraphicsSettings = field(default_factory=GraphicsSettings)
    flow: FlowSettings = field(default_factory=FlowSettings)
    shots: ShotSettings = field(default_factory=ShotSettings)
    movement: MovementSettings = field(default_factory=MovementSettings)
    keyframes: KeyframeSettings = field(default_factory=KeyframeSettings)
    solve: SolveSettings = field(default_factory=SolveSettings)
    #: Fitting the shot's painted lines together; ``None``: not done.
    lines: ShotLinesSettings | None = field(default_factory=ShotLinesSettings)
    rescue: RescueSettings = field(default_factory=RescueSettings)


@dataclass
class Scan:
    """Everything the passes before calibration found, for frames
    ``first..last`` (video frame indices)."""

    first: int
    last: int
    pts: list[int]
    times: list[float]
    hists: list[np.ndarray]
    #: ``motions[i]``: the pair from frame ``i - 1`` to ``i`` (``None`` at 0).
    motions: list[PairMotion | None]
    repeated: list[int]
    graphics: np.ndarray | None
    boundaries: list[ShotBoundary]
    width: int
    height: int
    frame_rate: float | None
    timings_ms: dict[str, float]

    @property
    def indices(self) -> range:
        return range(self.first, self.last + 1)

    def position(self, index: int) -> int:
        return index - self.first


def _report(progress: Progress | None, stage: str, done: int, total: int) -> None:
    if progress is not None:
        progress(stage, done, total)


def window(source: FrameSource, centre: int, settings: TrackingSettings = TrackingSettings()) -> tuple[int, int]:
    """First and last frame within ``before_s`` / ``after_s`` of ``centre``,
    at most ``max_frames`` in all."""
    n = len(source)
    t0 = source.time_s(centre)
    first = centre
    while first > 0 and t0 - source.time_s(first - 1) <= settings.before_s + 1e-9:
        first -= 1
    last = centre
    while last + 1 < n and source.time_s(last + 1) - t0 <= settings.after_s + 1e-9:
        last += 1
    half = settings.max_frames // 2
    if last - first + 1 > settings.max_frames:
        first = max(first, centre - half)
        last = min(last, first + settings.max_frames - 1)
    return first, last


def scan(source: FrameSource, first: int, last: int, settings: TrackingSettings = TrackingSettings(),
         progress: Progress | None = None) -> Scan:
    """The passes before calibration (steps 2 and 3)."""
    w, h = source.width, source.height
    count = last - first + 1
    tick = time.perf_counter()
    picks = np.unique(np.linspace(first, last, min(count, settings.graphics.samples)).round().astype(int))
    smalls = []
    for i, index in enumerate(picks):
        smalls.append(prepare(source.image(int(index))).small)
        _report(progress, "graphics", i + 1, len(picks))
    work_shape = (round(h * min(1.0, WORKING_WIDTH / w)), round(w * min(1.0, WORKING_WIDTH / w)))
    mask = graphics_mask(smalls, work_shape, settings.graphics)
    graphics_ms = (time.perf_counter() - tick) * 1000

    tick = time.perf_counter()
    tracker = FlowTracker(w, h, mask, settings.flow)
    pts, times, hists, motions, repeated = [], [], [], [], []
    previous_small = None
    for i, index in enumerate(range(first, last + 1)):
        frame = prepare(source.image(index))
        pts.append(source.pts(index))
        times.append(source.time_s(index))
        hists.append(frame.hist)
        motions.append(tracker.step(frame.gray, frame.movers))
        if previous_small is not None:
            diff = float(np.mean(np.abs(frame.small.astype(np.int16) - previous_small.astype(np.int16))))
            if diff < settings.repeat_difference:
                repeated.append(index)
        previous_small = frame.small
        _report(progress, "flow", i + 1, count)
    flow_ms = (time.perf_counter() - tick) * 1000
    boundaries = detect_boundaries(list(range(first, last + 1)), hists, motions, settings.shots)
    rate = getattr(source, "frame_rate", None)
    return Scan(first, last, pts, times, hists, motions, repeated, mask, boundaries, w, h,
                None if rate is None else float(rate),
                {"graphics": round(graphics_ms, 1), "flow": round(flow_ms, 1)})


# --- keyframes ------------------------------------------------------------------


@dataclass
class _Calibrated:
    calibration: KeyframeCalibration | None
    reason: str
    #: What the detectors found in the frame, when the calibrator says.
    found: PreparedFrame | None = None


def _calibrate(source: FrameSource, shot_first: int, positions: Sequence[int], reasons: dict[int, str],
               calibrator: KeyframeCalibrator, dims: PitchDimensions | None, fixed: bool,
               position_m: tuple[float, float, float] | None, progress: Progress | None, done: list[int],
               total: int) -> dict[int, _Calibrated]:
    out = {}
    for start in range(0, len(positions), 4):
        chunk = list(positions[start:start + 4])
        images = [source.image(shot_first + t) for t in chunk]
        if hasattr(calibrator, "with_lines"):
            results = calibrator.with_lines(images, dims, fixed, position_m)
        else:
            results = [(r, None) for r in calibrator(images, dims, fixed, position_m)]
        for t, (r, found) in zip(chunk, results):
            out[t] = _Calibrated(r, reasons[t], found)
        done[0] += len(chunk)
        _report(progress, "keyframes", min(done[0], total), total)
    return out


def _calibrate_keyframes(source: FrameSource, scan_: Scan, shot: Shot, anchor: int, chosen: dict[int, str],
                         calibrator: KeyframeCalibrator, saved: KeyframeCalibration | None,
                         settings: KeyframeSettings, progress: Progress | None
                         ) -> tuple[dict[int, _Calibrated], PitchDimensions | None, list[str]]:
    """Calibrate the chosen frames (shot positions), anchor first, retrying
    failures nearby. Returns them, the pitch size used and warnings."""
    n = shot.last_frame - shot.first_frame + 1
    total = len(chosen) - (1 if saved is not None else 0)
    done = [0]
    results: dict[int, _Calibrated] = {}
    warnings: list[str] = []
    dims: PitchDimensions | None = None
    position: tuple[float, float, float] | None = None

    def usable(c: KeyframeCalibration | None) -> bool:
        return c is not None and c.reliable

    def first_estimate(order: list[int]) -> None:
        """Calibrate frames (pitch size free) until one is usable: it fixes
        the pitch size and the expected camera position."""
        nonlocal dims, position
        for t in order:
            got = _calibrate(source, shot.first_frame, [t], {t: chosen.get(t, "retry")}, calibrator, None,
                             False, None, progress, done, total)
            results.update(got)
            cal = got[t].calibration
            if usable(cal):
                dims = cal.dimensions
                if cal.camera is not None:
                    position = tuple(float(v) for v in cal.camera.centre)
                return

    if saved is not None:
        # Without its pixels: the user has settled this frame, and the network does not argue with them.
        results[anchor] = _Calibrated(saved, chosen.get(anchor, "incident"))
        dims = saved.dimensions
        if saved.camera is not None:
            position = tuple(float(v) for v in saved.camera.centre)
    else:
        tries = [anchor] + [j for j in retry_frames(anchor, 0, n - 1, list(chosen), settings) if j not in chosen]
        first_estimate(tries)
        if dims is None:
            others = sorted((t for t in chosen if t != anchor), key=lambda t: abs(t - anchor))
            first_estimate(others)
            if dims is None:
                return results, None, ["No frame of this shot could be calibrated: too few pitch markings are visible."]
            warnings.append("The incident frame itself could not be calibrated reliably; the track rests on other "
                            "frames of the shot.")
    rest = [t for t in chosen if t not in results]
    results.update(_calibrate(source, shot.first_frame, rest, chosen, calibrator, dims, True, position,
                              progress, done, total))
    # Retry failures a few frames away.
    for t in sorted(t for t, c in list(results.items()) if not usable(c.calibration)):
        if t == anchor and saved is not None:
            continue
        for j in retry_frames(t, 0, n - 1, list(results), settings):
            if j in results:
                continue
            got = _calibrate(source, shot.first_frame, [j], {j: "retry"}, calibrator, dims, True, position,
                             progress, done, total + 1)
            results.update(got)
            if usable(got[j].calibration):
                break
    return results, dims, warnings


# --- assembling the track ---------------------------------------------------------


def _sources(n: int, solution: ShotSolution, seen: set[int] = frozenset()) -> list[str]:
    """``keyframe`` / ``tracked`` / ``extrapolated`` / ``interpolated``
    for each frame, from which keyframes its stretch of linked flow holds.
    Frames whose own lines hold the camera (``seen``) check the flow like
    keyframes do."""
    comp = np.zeros(n, dtype=np.int64)
    for t in range(1, n):
        comp[t] = comp[t - 1] + (0 if solution.linked[t - 1] else 1)
    anchors = set(solution.anchors)
    out = []
    for t in range(n):
        if t in anchors:
            out.append("keyframe")
            continue
        if t in seen:
            out.append("tracked")
            continue
        same = [a for a in anchors | seen if comp[a] == comp[t]]
        left = any(a < t for a in same)
        right = any(a > t for a in same)
        out.append("tracked" if left and right else "extrapolated" if left or right else "interpolated")
    return out


def _rates(values: np.ndarray, times: np.ndarray) -> np.ndarray:
    if len(values) < 2:
        return np.zeros(len(values))
    return np.gradient(values, times)


def _round(m: np.ndarray, digits: int = 9) -> list[list[float]]:
    return [[round(float(v), digits) for v in row] for row in m]


def _frames(scan_: Scan, shot: Shot, solution: ShotSolution, motion: list[FrameMotion],
            settings: TrackingSettings, seen: set[int] = frozenset()) -> list[TrackedFrame]:
    w, h = scan_.width, scan_.height
    p0 = scan_.position(shot.first_frame)
    n = shot.last_frame - shot.first_frame + 1
    times = np.array(scan_.times[p0:p0 + n])
    cams = [solution.camera(t, w, h) for t in range(n)]
    pan = np.degrees(np.unwrap(np.radians([c.pan_deg for c in cams])))
    tilt = np.array([c.tilt_deg for c in cams])
    log_f = np.log(solution.focals)
    pan_rate, tilt_rate, zoom_rate = _rates(pan, times), _rates(tilt, times), _rates(log_f, times)
    kinds = _sources(n, solution, seen)
    out = []
    for t, cam in enumerate(cams):
        sr = solution.rotation_sigma[t]
        sl = float(solution.log_focal_sigma[t])
        f = cam.focal_px
        image_px = float(solution.image_sigma[t]) if np.isfinite(solution.image_sigma[t]) else 999.0
        out.append(TrackedFrame(
            index=shot.first_frame + t, pts=scan_.pts[p0 + t], time_s=float(times[t]), source=kinds[t],
            focal_px=round(float(f), 4), fov_deg=tuple(round(v, 4) for v in cam.fov_deg),
            rotation_world_to_camera=_round(cam.rotation), lens_k=round(float(cam.lens_k), 6),
            pan_deg=round(cam.pan_deg, 5), tilt_deg=round(cam.tilt_deg, 5), roll_deg=round(cam.roll_deg, 5),
            pan_rate_deg_s=round(float(pan_rate[t]), 4), tilt_rate_deg_s=round(float(tilt_rate[t]), 4),
            zoom_rate_s=round(float(zoom_rate[t]), 6), motion=motion[t],
            uncertainty=FrameUncertainty(focal_relative=round(sl, 6),
                                         rotation_deg=tuple(round(math.degrees(float(v)), 5) for v in sr),
                                         image_px=round(image_px, 3)),
        ))
    return out


def _movement(frames: list[TrackedFrame], motion: list[FrameMotion], static: bool) -> MovementSummary:
    pans = np.degrees(np.unwrap(np.radians([f.pan_deg for f in frames])))
    tilts = np.array([f.tilt_deg for f in frames])
    focals = np.array([f.focal_px for f in frames])
    fovs = np.array([f.fov_deg[0] for f in frames])
    counted = motion[1:] or motion
    kinds: dict[str, int] = {}
    for m in counted:
        for k in m.kinds:
            kinds[k] = kinds.get(k, 0) + 1
    return MovementSummary(
        label="static" if static else "moving",
        moving_share=round(sum(m.moving for m in counted) / max(len(counted), 1), 4),
        pan_range_deg=round(float(np.ptp(pans)), 4), tilt_range_deg=round(float(np.ptp(tilts)), 4),
        zoom_ratio=round(float(focals.max() / focals.min()), 5),
        fov_range_deg=(round(float(fovs.min()), 4), round(float(fovs.max()), 4)),
        max_pan_rate_deg_s=round(float(max(abs(f.pan_rate_deg_s) for f in frames)), 4),
        max_zoom_rate_s=round(float(max(abs(f.zoom_rate_s) for f in frames)), 6),
        kinds=kinds,
    )


#: A frame's own lines hold the camera when they lie on this many markings.
SEEN_MARKINGS = 3
#: A fit to the lines is kept when at least this share of the paint the
#: network named lies on its marking. Below it the names are wrong, as on
#: footage unlike what the network learned from (44% on the Veo clip; no
#: validation clip was under 80%), and the keyframes alone are better.
LINES_SUPPORT = 0.8
RESCUED = ("No frame of this shot could be calibrated reliably on its own: the camera comes from fitting the painted "
           "lines of all of them together. Check the pitch before relying on it.")


def _named(frame: PreparedFrame, probability: float = 0.5) -> int:
    """The line pixels the network gives a name."""
    probs = frame.evidence.probs
    return int((probs.max(axis=1) >= probability).sum()) if len(probs) else 0


def _fit_lines(solution: ShotSolution | None, calibrated: dict[int, _Calibrated], anchors: list[Anchor],
               motions: list[PairMotion | None], times: Sequence[float], dims: PitchDimensions | None, width: int,
               height: int, settings: TrackingSettings, known_size: tuple[bool, bool]
               ) -> tuple[ShotLines, list[Anchor], bool] | None:
    """The shot fitted to its frames' lines: from the track, or, without one,
    from the weak calibrations (``rescued``)."""
    found = {t: c.found for t, c in calibrated.items() if c.found is not None}
    if settings.lines is None or not found:
        return None
    n = len(times)
    enough = LINES_SUPPORT * max(sum(_named(f) for f in found.values()), 1)
    if solution is not None and dims is not None:
        fitted = fit_shot_lines(solution, found, anchors, motions, dims, width, height, settings.solve,
                                settings.lines, known_size)
        return None if fitted is None or fitted.total_support < enough else (fitted, anchors, False)
    weak = [Anchor(t, t, c.calibration) for t, c in calibrated.items() if c.calibration is not None]
    got = rescue_shot(n, width, height, times, weak, found, motions, dims or PitchDimensions(), settings.solve,
                      settings.lines, known_size, settings.rescue)
    if got is None or got[0].total_support < enough:
        return None
    return *got, True


def _apart_from_saved(saved: KeyframeCalibration, anchor: int, calibrated: dict[int, _Calibrated],
                      anchors: list[Anchor], motions: list[PairMotion | None], times: Sequence[float],
                      dims: PitchDimensions | None, width: int, height: int, settings: TrackingSettings) -> float | None:
    """How far the saved calibration lies from where the other frames put the
    pitch by themselves (``CameraTrack.saved_apart_px``): their keyframes and
    lines, fitted without it. ``None`` when they cannot say."""
    others = [a for a in anchors if a.t != anchor]
    alone = solve_shot(len(times), width, height, times, others, motions, settings.solve) if others else None
    got = None if alone is None else _fit_lines(alone, {t: c for t, c in calibrated.items() if t != anchor}, others,
                                                motions, times, dims, width, height, settings, (True, True))
    if got is None:
        return None
    camera = got[0].solution.camera(anchor, width, height)
    apart = marking_distances(saved.homography, saved.lens_k, saved.dimensions, camera.ground_homography(), width,
                              height, camera.lens_k, got[0].dimensions)
    return round(float(min(apart.max(), 1e6)) * WORKING_WIDTH / width, 2) if len(apart) else None


def track_shot(source: FrameSource, scan_: Scan, shot: Shot, anchor_index: int, calibrator: KeyframeCalibrator,
               settings: TrackingSettings = TrackingSettings(), saved: KeyframeCalibration | None = None,
               progress: Progress | None = None, anchor_reason: str = "incident") -> CameraTrack:
    """The camera through one shot of a scanned clip. ``anchor_index`` (a
    video frame index in the shot) is calibrated first; ``saved`` is its
    stored calibration, if any."""
    w, h = scan_.width, scan_.height
    n = shot.last_frame - shot.first_frame + 1
    p0 = scan_.position(shot.first_frame)
    base = dict(image_width=w, image_height=h, frame_rate=scan_.frame_rate, window=(scan_.first, scan_.last),
                incident_frame=anchor_index if anchor_reason == "incident" else None,
                boundaries=scan_.boundaries, repeated_frames=[i for i in scan_.repeated
                                                              if shot.first_frame <= i <= shot.last_frame])
    shot = shot.model_copy(update={"analysed": True})
    if n < settings.min_shot_frames:
        return CameraTrack(status="failed", shot=shot, warnings=[f"The shot is only {n} frames long."], **base)
    motions: list[PairMotion | None] = [None] + list(scan_.motions[p0 + 1:p0 + n])
    motion = classify(motions, w, h, settings.movement)
    static = is_static(motion, w, settings.movement)
    times = scan_.times[p0:p0 + n]
    anchor = anchor_index - shot.first_frame
    chosen = select_keyframes(0, n - 1, anchor, times, motion, w, settings.keyframes, static, saved is not None,
                              anchor_reason)
    tick = time.perf_counter()
    calibrated, dims, warnings = _calibrate_keyframes(source, scan_, shot, anchor, chosen, calibrator, saved,
                                                      settings.keyframes, progress)
    keyframes_ms = (time.perf_counter() - tick) * 1000
    keys = sorted(calibrated)
    anchors = [Anchor(t, t, c.calibration) for t, c in calibrated.items()
               if c.calibration is not None and c.calibration.reliable]

    def keyframe_list(solution: ShotSolution | None) -> list[TrackKeyframe]:
        out = []
        for t in keys:
            c = calibrated[t]
            cal = c.calibration
            if cal is None:
                status, note = "failed", "No calibration was found."
            elif not cal.reliable:
                status, note = "unreliable", cal.note
            elif solution is not None and t in solution.rejected:
                status, note = "rejected", "It disagrees with the rest of the shot."
            else:
                status, note = "used", cal.note
            miss = None if solution is None or cal is None else solution.disagreement.get(t)
            out.append(TrackKeyframe(
                index=shot.first_frame + t, pts=scan_.pts[p0 + t], source="automatic" if cal is None else cal.source,
                status=status, reason=c.reason, confidence=None if cal is None else cal.confidence,
                camera_rating=None if cal is None else cal.camera_rating,
                disagreement_px=None if miss is None or not np.isfinite(miss) else round(float(miss), 3), note=note))
        return out

    solution = fitted = None
    solve_ms = 0.0
    rescued = False
    keep = {anchor} if saved is not None else set()
    # One call with no steps inside it: ``total`` 0 says so.
    _report(progress, "solve", 0, 0)
    tick = time.perf_counter()
    if anchors:
        solution = solve_shot(n, w, h, times, anchors, motions, settings.solve, keep)
    if solution is not None or not anchors:
        # A saved calibration was made for its pitch size: it is not fitted again.
        known = (True, True) if saved is not None else getattr(calibrator, "known_size", (False, False))
        got = _fit_lines(solution, calibrated, anchors, motions, times, dims, w, h, settings, known)
        if got is not None:
            fitted, anchors, rescued = got
            solution, dims = fitted.solution, fitted.dimensions
            if rescued:
                solution.anchors = sorted(a.t for a in anchors)
                warnings = [RESCUED]
    apart = None
    if fitted is not None and saved is not None and saved.lens_measured:
        apart = _apart_from_saved(saved, anchor, calibrated, anchors, motions, times, dims, w, h, settings)
    solve_ms = (time.perf_counter() - tick) * 1000
    if not anchors and solution is None:
        return CameraTrack(status="failed", shot=shot, dimensions=dims, keyframes=keyframe_list(None),
                           warnings=warnings + ["No frame of this shot was calibrated reliably, so the camera cannot "
                                                "be tracked. Calibrate the incident frame and save it, then try again."],
                           timings_ms={**scan_.timings_ms, "keyframes": round(keyframes_ms, 1)}, **base)
    if solution is None:
        return CameraTrack(status="failed", shot=shot, dimensions=dims, keyframes=keyframe_list(None),
                           warnings=warnings + ["No camera could be recovered from the keyframes."],
                           timings_ms={**scan_.timings_ms, "keyframes": round(keyframes_ms, 1)}, **base)
    seen = set() if fitted is None else {t for t, s in fitted.support.items() if len(s.markings) >= SEEN_MARKINGS}
    frames = _frames(scan_, shot, solution, motion, settings, seen)
    movement = _movement(frames, motion, static)
    warnings += _warnings(frames, solution, static, base["repeated_frames"], w, settings)
    return CameraTrack(
        status="ok", shot=shot, dimensions=dims,
        position_m=tuple(round(float(v), 4) for v in solution.centre),
        position_sigma_m=tuple(round(float(v), 4) for v in solution.centre_sigma),
        movement=movement, keyframes=keyframe_list(solution), frames=frames, warnings=warnings,
        lines=None if fitted is None else TrackLines(rescued=rescued, frames=[
            LineFrame(index=shot.first_frame + t, points=s.points, markings=len(s.markings),
                      named=_named(calibrated[t].found),
                      rms_px=None if s.rms_px is None else round(s.rms_px, 3))
            for t, s in sorted(fitted.support.items())]),
        saved_apart_px=apart,
        timings_ms={**scan_.timings_ms, "keyframes": round(keyframes_ms, 1), "solve": round(solve_ms, 1)}, **base)


def _warnings(frames: list[TrackedFrame], solution: ShotSolution, static: bool, repeated: list[int], width: int,
              settings: TrackingSettings) -> list[str]:
    out = []
    if static:
        out.append("The camera did not move in this shot: one calibration holds for every frame.")
    if solution.rejected:
        out.append(f"{len(solution.rejected)} keyframe calibration(s) disagreed with the rest of the shot and were "
                   "left out.")
    lost = sum(f.source == "interpolated" for f in frames)
    if lost:
        out.append(f"The features were lost on {lost} frame(s); the camera there is interpolated between the "
                   "frames around them.")
    far = sum(f.source == "extrapolated" for f in frames)
    if far:
        out.append(f"{far} frame(s) are followed from keyframes on one side only, so drift there is not checked.")
    if repeated:
        out.append(f"{len(repeated)} frame(s) repeat the frame before; they show no new instant.")
    unit = WORKING_WIDTH / width
    loose = sum(f.uncertainty is not None and f.uncertainty.image_px * unit > settings.uncertain_px for f in frames)
    if loose:
        out.append(f"On {loose} frame(s) the camera is uncertain by more than {settings.uncertain_px:.0f} px (at "
                   f"{WORKING_WIDTH} px wide) near the frame corners.")
    return out


def _cut_warning(scan_: Scan, shot: Shot) -> list[str]:
    if not scan_.boundaries:
        return []
    changes = []
    for b in scan_.boundaries:
        if b.kind == "cut":
            changes.append(f"cuts to another shot at frame {b.first_frame}")
        else:
            changes.append(f"changes shot gradually between frames {b.last_frame} and {b.first_frame}")
    return [f"The broadcast {'; '.join(changes)}. Only the incident's continuous shot (frames {shot.first_frame}-"
            f"{shot.last_frame}) is analysed; following the camera across shot changes is planned."]


def track_incident(source: FrameSource, incident: int, calibrator: KeyframeCalibrator,
                   settings: TrackingSettings = TrackingSettings(), saved: KeyframeCalibration | None = None,
                   progress: Progress | None = None, scan_with: Callable[..., Scan] | None = None) -> CameraTrack:
    """The camera through the continuous shot around the incident frame.
    ``scan_with`` stands in for :func:`scan` (one that remembers, say)."""
    first, last = window(source, incident, settings)
    s = (scan_with or scan)(source, first, last, settings, progress)
    shots = split_shots(first, last, s.boundaries, incident)
    shot = next(sh for sh in shots if sh.contains_incident)
    track = track_shot(source, s, shot, incident, calibrator, settings, saved, progress)
    shots = [sh.model_copy(update={"analysed": sh.contains_incident}) for sh in shots]
    return track.model_copy(update={"shots": shots, "warnings": _cut_warning(s, shot) + track.warnings})


def track_clip(source: FrameSource, first: int, last: int, calibrator: KeyframeCalibrator,
               settings: TrackingSettings = TrackingSettings(), progress: Progress | None = None
               ) -> list[CameraTrack]:
    """The camera through every shot of frames ``first..last``, each shot
    calibrated afresh: after a cut nothing is carried over."""
    s = scan(source, first, last, settings, progress)
    shots = split_shots(first, last, s.boundaries)
    out = []
    for shot in shots:
        middle = (shot.first_frame + shot.last_frame) // 2
        track = track_shot(source, s, shot, middle, calibrator, settings, None, progress, anchor_reason="anchor")
        out.append(track.model_copy(update={"shots": shots}))
    return out

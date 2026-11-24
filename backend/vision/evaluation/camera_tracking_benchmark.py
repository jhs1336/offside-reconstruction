"""Benchmark of the camera tracker on broadcast clips.

There is no public ground truth for a broadcast camera through a clip, so
the tracker is checked against what the project already trusts: the
hybrid automatic calibration of single frames. Frames every few frames
through each shot are calibrated independently (*references*); those
rated high or medium that the tracker did not use as keyframes (nor any
frame within two of one) are where the methods are scored, and the
high-rated ones are also reported on their own. The score of a method at a
frame is how far it puts the reference's visible pitch from where the
reference puts it (90th percentile over that pitch, px at 960 wide). It
includes the reference's own error, so it is an upper bound on the
tracker's; and references of neighbouring frames share much of their
error with the keyframes (the same markings, seen alike), so it favours
following the keyframes. The synthetic tests measure against the truth.

The methods, all from the same keyframes:

- ``track``: the tracker (keyframes and optical flow fitted jointly);
- ``hold``: the incident frame's calibration for every frame, as if the
  camera never moved (what a single calibration gives);
- ``nearest``: the nearest keyframe's calibration;
- ``keyframes_only``: the keyframes interpolated, without the flow;
- ``flow_only``: the incident frame's keyframe followed by the flow alone.

The clip is cut into its true shots (given as ``cuts``), and through each
shot long enough, windows like the app's (``window_s`` either side of an
"incident" frame every ``spacing_s`` seconds) are tracked. Shot-boundary
detection is scored on the whole clip against the same cuts.

Every frame is calibrated at one fixed pitch size, without a camera prior,
and remembered in ``cache`` (JSON), so a rerun does not run the network
again. Calibrations here differ from the app's in those two ways only.
"""

from __future__ import annotations

import json
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from backend.vision.calibration.camera_model.camera import Camera
from backend.vision.calibration.camera_tracking.keyframes import KeyframeCalibration
from backend.vision.calibration.camera_tracking.models import CameraTrack, Shot, ShotBoundary, camera_at
from backend.vision.calibration.camera_tracking.pipeline import Scan, TrackingSettings, scan, track_shot
from backend.vision.calibration.camera_tracking.shots import split_shots
from backend.vision.calibration.camera_tracking.solve import Anchor, keyframes_only, solve_shot
from backend.vision.calibration.camera_tracking.source import WORKING_WIDTH, FrameSource
from backend.vision.calibration.hybrid_calibration.lens import distort
from backend.vision.calibration.models import PitchDimensions

METHODS = ("track", "hold", "nearest", "keyframes_only", "flow_only")
#: References rated these are scored.
REFERENCE_RATINGS = ("high", "medium")
#: Reference frames this close to a keyframe are not scored.
EXCLUDE_NEAR_KEYFRAME = 2


# --- frames by index, and a calibrator that remembers ----------------------------


class IndexedFrames:
    """A frame source that remembers which index each image it handed out
    came from, so a calibrator can name the frames it is given."""

    def __init__(self, source: FrameSource) -> None:
        self.source = source
        self.width, self.height = source.width, source.height
        self._ids: dict[int, int] = {}

    def __len__(self) -> int:
        return len(self.source)

    def pts(self, index: int) -> int:
        return self.source.pts(index)

    def time_s(self, index: int) -> float:
        return self.source.time_s(index)

    @property
    def frame_rate(self) -> float | None:
        return getattr(self.source, "frame_rate", None)

    def image(self, index: int) -> np.ndarray:
        image = self.source.image(index)
        if len(self._ids) > 256:
            self._ids.clear()
        self._ids[id(image)] = index
        return image

    def index_of(self, image: np.ndarray) -> int:
        return self._ids[id(image)]


def dump_calibration(c: KeyframeCalibration | None) -> dict | None:
    if c is None:
        return None
    cam = c.camera
    return {
        "homography": c.homography.tolist(), "lens_k": c.lens_k, "width": c.width, "height": c.height,
        "dimensions": c.dimensions.model_dump(), "source": c.source, "confidence": c.confidence,
        "camera": None if cam is None else {"focal_px": cam.focal_px, "rotation": cam.rotation.tolist(),
                                             "centre": cam.centre.tolist(), "lens_k": cam.lens_k},
        "camera_rating": c.camera_rating,
        "position_sigma_m": None if c.position_sigma_m is None else np.asarray(c.position_sigma_m).tolist(),
        "reliable": c.reliable, "sigma_px": c.sigma_px, "lens_measured": c.lens_measured, "note": c.note,
    }


def load_calibration(d: dict | None) -> KeyframeCalibration | None:
    if d is None:
        return None
    cam = d["camera"]
    camera = None if cam is None else Camera(cam["focal_px"], np.array(cam["rotation"]), np.array(cam["centre"]),
                                             d["width"], d["height"], cam["lens_k"])
    sigma = None if d["position_sigma_m"] is None else np.array(d["position_sigma_m"])
    return KeyframeCalibration(np.array(d["homography"]), d["lens_k"], d["width"], d["height"],
                               PitchDimensions(**d["dimensions"]), d["source"], d["confidence"], camera,
                               d["camera_rating"], sigma, d["reliable"], d["sigma_px"], d["lens_measured"], d["note"])


@dataclass
class CachedCalibrator:
    """Calibrates each frame once (``inner``, a ``KeyframeCalibrator``), at
    the fixed pitch size ``dims``, and remembers it by frame index."""

    inner: Callable
    frames: IndexedFrames
    dims: PitchDimensions
    path: Path | None = None
    cache: dict[int, dict | None] = field(default_factory=dict)
    calls: int = 0

    def __post_init__(self) -> None:
        if self.path is not None and self.path.is_file():
            raw = json.loads(self.path.read_text(encoding="utf-8"))
            self.cache = {int(k): v for k, v in raw.items()}

    def save(self) -> None:
        if self.path is not None:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            self.path.write_text(json.dumps({str(k): v for k, v in self.cache.items()}), encoding="utf-8")

    def get(self, index: int) -> KeyframeCalibration | None:
        if index not in self.cache:
            self.cache[index] = dump_calibration(self.inner([self.frames.image(index)], self.dims, True, None)[0])
            self.calls += 1
            if self.calls % 20 == 0:
                self.save()
        return load_calibration(self.cache[index])

    def __call__(self, images, dims, fixed, position) -> list[KeyframeCalibration | None]:
        return [self.get(self.frames.index_of(im)) for im in images]


# --- scoring ------------------------------------------------------------------------


def _seen(cal: KeyframeCalibration, pitch: np.ndarray) -> np.ndarray:
    return distort(cal.to_image_undistorted(pitch), cal.lens_k, cal.width, cal.height)


def miss(reference: KeyframeCalibration, predict: Callable[[np.ndarray], np.ndarray]) -> float:
    """90th percentile over the reference's visible pitch of how far
    ``predict`` (pitch metres -> image pixels as seen) puts it from where
    the reference does, px at the working width."""
    pitch = reference.visible_pitch(limit=60)
    if len(pitch) < 4:
        return float("nan")
    d = np.hypot(*(predict(pitch) - _seen(reference, pitch)).T)
    d = np.where(np.isfinite(d), d, 1e3)
    return float(np.percentile(d, 90)) * WORKING_WIDTH / reference.width


def _camera_predict(cam: Camera) -> Callable[[np.ndarray], np.ndarray]:
    return lambda pitch: cam.project(np.column_stack([pitch[:, 0], np.zeros(len(pitch)), pitch[:, 1]]))[0]


def _mapping_predict(cal: KeyframeCalibration) -> Callable[[np.ndarray], np.ndarray]:
    return lambda pitch: _seen(cal, pitch)


@dataclass
class WindowResult:
    shot: tuple[int, int]
    incident: int
    status: str
    keyframes_used: int
    errors: dict[str, list[float]]
    #: For each scored frame: the reference's rating, and the track's source
    #: and reported uncertainty (px at the working width).
    ratings: list[str]
    sources: list[str]
    uncertainty: list[float]
    seconds: dict[str, float]


def evaluate_window(frames: IndexedFrames, scan_: Scan, shot: Shot, incident: int, calibrator: CachedCalibrator,
                    settings: TrackingSettings, reference_step: int) -> WindowResult:
    tick = time.perf_counter()
    track = track_shot(frames, scan_, shot, incident, calibrator, settings)
    seconds = {"track": time.perf_counter() - tick}
    empty = {m: [] for m in METHODS}
    if track.status != "ok":
        return WindowResult((shot.first_frame, shot.last_frame), incident, track.status, 0, empty, [], [], [],
                            seconds)
    used = [k.index for k in track.keyframes if k.status == "used"]
    first = shot.first_frame
    n = shot.last_frame - first + 1
    times = [frames.time_s(i) for i in range(first, shot.last_frame + 1)]
    anchors = [Anchor(i - first, i - first, calibrator.get(i)) for i in used]
    anchor_index = incident if incident in used else min(used, key=lambda i: abs(i - incident))
    w, h = frames.width, frames.height
    tick = time.perf_counter()
    only_keyframes = keyframes_only(n, w, h, times, anchors, settings.solve)
    seconds["keyframes_only"] = time.perf_counter() - tick
    tick = time.perf_counter()
    motions = [None] + list(scan_.motions[scan_.position(first) + 1:scan_.position(first) + n])
    solo = [a for a in anchors if a.t == anchor_index - first]
    flow = solve_shot(n, w, h, times, solo, motions, settings.solve, keep={solo[0].key})
    seconds["flow_only"] = time.perf_counter() - tick
    hold = calibrator.get(anchor_index)
    errors = {m: [] for m in METHODS}
    ratings, sources, uncertainty = [], [], []
    start = first + (-first) % reference_step
    for i in range(start, shot.last_frame + 1, reference_step):
        if any(abs(i - k) <= EXCLUDE_NEAR_KEYFRAME for k in used):
            continue
        ref = calibrator.get(i)
        if ref is None or ref.confidence not in REFERENCE_RATINGS:
            continue
        frame = track.frame(i)
        nearest = calibrator.get(min(used, key=lambda k: abs(k - i)))
        t = i - first
        errors["track"].append(miss(ref, _camera_predict(camera_at(track, frame))))
        errors["hold"].append(miss(ref, _mapping_predict(hold)))
        errors["nearest"].append(miss(ref, _mapping_predict(nearest)))
        errors["keyframes_only"].append(miss(ref, _camera_predict(only_keyframes[t])) if only_keyframes
                                        else float("nan"))
        errors["flow_only"].append(miss(ref, _camera_predict(flow.camera(t, w, h))) if flow else float("nan"))
        ratings.append(ref.confidence)
        sources.append(frame.source)
        uncertainty.append(frame.uncertainty.image_px * WORKING_WIDTH / w if frame.uncertainty else float("nan"))
    return WindowResult((shot.first_frame, shot.last_frame), incident, "ok", len(used), errors, ratings, sources,
                        uncertainty, seconds)


# --- shot boundaries ------------------------------------------------------------------


def score_boundaries(found: Sequence[ShotBoundary], truth: Sequence[tuple[int, int]], tolerance: int = 2) -> dict:
    """Found boundaries against true ones (``(last_frame, first_frame)`` of
    each): a match when the found boundary falls within the true one,
    widened by ``tolerance`` frames."""
    matched_truth, matched_found = set(), set()
    for j, (last, first) in enumerate(truth):
        for i, b in enumerate(found):
            if i in matched_found:
                continue
            if last - tolerance <= b.first_frame <= first + tolerance or last - tolerance <= b.last_frame <= first + tolerance:
                matched_truth.add(j)
                matched_found.add(i)
                break
    tp = len(matched_truth)
    return {
        "true": len(truth), "found": len(found), "matched": tp,
        "precision": tp / len(found) if found else 1.0, "recall": tp / len(truth) if truth else 1.0,
        "missed": [truth[j] for j in range(len(truth)) if j not in matched_truth],
        "spurious": [(b.last_frame, b.first_frame, b.kind) for i, b in enumerate(found) if i not in matched_found],
        "found_list": [(b.last_frame, b.first_frame, b.kind, b.histogram_distance) for b in found],
    }


# --- the run ------------------------------------------------------------------------------


def _stats(values: Sequence[float]) -> dict:
    v = np.asarray([x for x in values if np.isfinite(x)], dtype=np.float64)
    if not len(v):
        return {"frames": 0}
    return {"frames": int(len(v)), "median_px": round(float(np.median(v)), 2), "mean_px": round(float(v.mean()), 2),
            "p90_px": round(float(np.percentile(v, 90)), 2), "within_5px": round(float(np.mean(v <= 5)), 3),
            "within_10px": round(float(np.mean(v <= 10)), 3)}


def run_tracking_benchmark(frames: IndexedFrames, cuts: Sequence[tuple[int, int]], calibrator: CachedCalibrator,
                           settings: TrackingSettings = TrackingSettings(), spacing_s: float = 4.0,
                           reference_step: int = 5, min_shot_s: float = 4.0,
                           progress: Callable[[str], None] | None = None) -> dict:
    n = len(frames)
    say = progress or (lambda message: None)
    say(f"scanning {n} frames")
    tick = time.perf_counter()
    whole = scan(frames, 0, n - 1, settings)
    scan_s = time.perf_counter() - tick
    detection = score_boundaries(whole.boundaries, cuts)
    truth = [ShotBoundary(kind="cut", last_frame=a, first_frame=b, histogram_distance=0.0) for a, b in cuts]
    windows: list[WindowResult] = []
    half = settings.before_s
    for shot in split_shots(0, n - 1, truth):
        t0, t1 = frames.time_s(shot.first_frame), frames.time_s(shot.last_frame)
        if t1 - t0 < min_shot_s:
            continue
        centre_t = t0 + min(spacing_s, (t1 - t0)) / 2
        while centre_t <= t1:
            incident = min(range(shot.first_frame, shot.last_frame + 1), key=lambda i: abs(frames.time_s(i) - centre_t))
            lo = max(shot.first_frame, min(range(shot.first_frame, incident + 1),
                                           key=lambda i: abs(frames.time_s(i) - (centre_t - half))))
            hi = min(shot.last_frame, min(range(incident, shot.last_frame + 1),
                                          key=lambda i: abs(frames.time_s(i) - (centre_t + settings.after_s))))
            say(f"window {lo}-{hi} around {incident}")
            windows.append(evaluate_window(frames, whole, Shot(first_frame=lo, last_frame=hi), incident, calibrator,
                                           settings, reference_step))
            calibrator.save()
            centre_t += spacing_s
    calibrator.save()
    merged = {m: [e for w in windows for e in w.errors[m]] for m in METHODS}
    high = np.array([r == "high" for w in windows for r in w.ratings], dtype=bool)
    sources = [s for w in windows for s in w.sources]
    sigma = np.array([u for w in windows for u in w.uncertainty])
    track_err = np.array(merged["track"])
    by_source = {s: _stats(track_err[np.array(sources) == s]) for s in sorted(set(sources))}
    ok = np.isfinite(track_err) & np.isfinite(sigma) & (sigma > 0)
    return {
        "frames": n, "width": frames.width, "height": frames.height,
        "shot_detection": detection,
        "scan_ms_per_frame": round(1000 * scan_s / n, 1),
        "windows": len(windows), "windows_failed": sum(w.status != "ok" for w in windows),
        "methods": {m: _stats(merged[m]) for m in METHODS},
        "methods_high_references": {m: _stats(np.asarray(merged[m])[high]) for m in METHODS},
        "track_by_source": by_source,
        "uncertainty": {
            "median_reported_px": round(float(np.median(sigma[ok])), 2) if ok.any() else None,
            "median_error_over_reported": round(float(np.median(track_err[ok] / sigma[ok])), 2) if ok.any() else None,
        },
        "seconds_per_window": {k: round(float(np.mean([w.seconds.get(k, np.nan) for w in windows])), 2)
                               for k in ("track", "keyframes_only", "flow_only")} if windows else {},
        "keyframes_per_window": round(float(np.mean([w.keyframes_used for w in windows])), 1) if windows else 0,
        "per_window": [{"shot": w.shot, "incident": w.incident, "status": w.status, "keyframes": w.keyframes_used,
                        **{m: _stats(w.errors[m]).get("median_px") for m in METHODS}} for w in windows],
    }

"""Does fitting a shot's line pixels together calibrate more of its frames?

The camera track rests on keyframes: frames whose own calibration was rated
high or medium. ``camera_tracking.shot_lines`` then fits one camera to the
line pixels of many frames of the shot at once, the frames too weak to be
calibrated alone included. This measures what that gains, against ground
truth: SoccerNet GSR annotates the pitch lines in every frame of its 30 s
clips.

Two steps, since the detectors and the flow are slow and the fit is not:

1. ``--build``: per clip, windows as the app makes them (4 s either side of
   an "incident"). Everything the fit needs is kept in ``--cache``: the
   flow, every keyframe's calibration, the detectors' output on the
   keyframes and on every ``every``-th frame, and that frame's own
   calibration.
2. Scoring, from the cache alone: each evaluated frame by itself (``own``),
   by the track (``track``), started from the track where it is weak
   (``track_start``, what the app did before), and by the camera fitted to
   the shot's lines (``shot``), with what the frame and the shot say of it.
   An evaluated frame's own pixels are not in the shot's fit unless it
   happens to be a keyframe; in the app the incident frame always is one.

A frame's score is its worst annotated marking (px at 960 wide), over the
markings whose annotation is consistent (:func:`judging`); a frame with fewer
than two is left out. The annotations are read only to score.
"""

from __future__ import annotations

import json
import os
import pickle
import time
import zlib
from collections.abc import Sequence
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from pathlib import Path

import numpy as np

from backend.vision.calibration.compare import marking_distances
from backend.vision.calibration.camera_tracking import TrackingSettings, camera_at, track_incident
from backend.vision.calibration.camera_tracking.keyframes import KeyframeSettings
from backend.vision.calibration.camera_tracking.pipeline import _Calibrated, _fit_lines, _named, scan
from backend.vision.calibration.camera_tracking.shot_lines import frame_support
from backend.vision.calibration.camera_tracking.solve import Anchor, ShotSolution, solve_shot
from backend.vision.calibration.hybrid_calibration.calibrator import fit_prepared
from backend.vision.calibration.hybrid_calibration.lens import distort
from backend.vision.calibration.models import PitchDimensions
from backend.vision.calibration.pitch_model import DEFAULT_PITCH
from backend.vision.calibration.semantic_markings.labels import from_soccernet

from .acceptance import JUDGE_PX, MIN_JUDGED
from .reference_calibration import annotation_fit
from .semantic_metrics import marking_errors, rotated_half_turn
from .soccernet_gsr import DEFAULT_GSR
from .track_start_benchmark import FPS, GsrClipFrames, clip_lines

INCIDENTS_S = (8.0, 22.0)
EVERY = 10
#: Ratings of a frame's own calibration with which the app turns to the shot.
WEAK = ("low", "failed")
#: The error of a frame without a calibration.
MISSING_PX = 1e6


def save(path: Path, value) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    part = path.with_suffix(".part")
    part.write_bytes(zlib.compress(pickle.dumps(value, protocol=5), 1))
    part.replace(path)


def load(path: Path):
    """A cache entry this module wrote itself (pickle: never another file)."""
    return pickle.loads(zlib.decompress(path.read_bytes()))


class _Frames(GsrClipFrames):
    """Remembers which frame each decoded image is."""

    def image(self, index: int) -> np.ndarray:
        out = super().image(index)
        self.index_of = {id(v): k for k, v in self._cache.items()}
        return out


class _Recorder:
    """The app's keyframe calibrator, keeping what it found per frame."""

    def __init__(self, inner, frames: _Frames) -> None:
        self.inner, self.frames = inner, frames
        self.prepared: dict[int, object] = {}
        self.calibrations: dict[int, object] = {}

    def __call__(self, images, dims, fixed_size, position_m):
        indices = [self.frames.index_of[id(im)] for im in images]
        todo = iter(indices)
        run = self.inner.calibrator.prepare_batch

        def prepare(chunk):
            found = run(chunk)
            for f in found:
                self.prepared[next(todo)] = f
            return found

        out = replace(self.inner, prepare=prepare)(images, dims, fixed_size, position_m)
        self.calibrations.update(zip(indices, out))
        return out


def build_window(folder: Path, incident: int, service, every: int) -> dict:
    """Everything the fit and its scoring need for one window."""
    tick = time.perf_counter()
    frames = _Frames(folder)
    calibrator = _Recorder(service.keyframe_calibrator(), frames)
    settings = TrackingSettings(before_s=4.0, after_s=4.0, keyframes=replace(KeyframeSettings(), interval_s=1.0))
    kept = {}

    def scan_with(*args):
        kept["scan"] = scan(*args)
        return kept["scan"]

    track = track_incident(frames, incident, calibrator, settings, None, None, scan_with)
    s, cal = kept["scan"], service._load()
    truth = clip_lines(folder)
    first, last = track.shot.first_frame, track.shot.last_frame
    evaluated = {}
    todo = [i for i in range(first, last + 1) if i % every == 0 and i in truth]
    for start in range(0, len(todo), 4):
        chunk = [i for i in todo[start:start + 4]]
        for i, frame in zip(chunk, cal.prepare_batch([frames.bgr(i) for i in chunk])):
            evaluated[i] = (frame, fit_prepared(frame, DEFAULT_PITCH, cal.settings, cal.rules, camera=False))
    p0 = s.position(first)
    n = last - first + 1
    return {"clip": folder.name, "incident": incident, "width": frames.width, "height": frames.height,
            "first": first, "last": last, "times": s.times[p0:p0 + n],
            "motions": [None, *s.motions[p0 + 1:p0 + n]], "track": track,
            "calibrations": calibrator.calibrations, "prepared": calibrator.prepared, "evaluated": evaluated,
            "truth": {i: truth[i] for i in todo}, "seconds": round(time.perf_counter() - tick, 1)}


def build(split: str, cache: Path, clips: int, every: int, part: tuple[int, int], root: Path = DEFAULT_GSR,
          incidents_s=INCIDENTS_S) -> None:
    from backend.api.automatic_calibration import AutomaticCalibrationService

    folders = sorted(p for p in (root / split).iterdir() if (p / "Labels-GameState.json").is_file())[:clips]
    jobs = [(f, int(round(t * FPS))) for t in incidents_s for f in folders][part[0]::part[1]]
    service = AutomaticCalibrationService()
    for k, (folder, incident) in enumerate(jobs, 1):
        out = cache / split / f"{folder.name}-{incident}.bin"
        if out.is_file():
            continue
        window = build_window(folder, incident, service, every)
        save(out, window)
        print(f"[{k}/{len(jobs)}] {out.stem}: {window['track'].status}, {len(window['evaluated'])} frames, "
              f"{window['seconds']:.0f} s", flush=True)


def judging(path: Path, w: dict) -> dict[int, tuple[str, ...]]:
    """Which annotated markings of each evaluated frame may judge a
    calibration, as in the acceptance experiment: those that a fit to the
    annotations themselves meets within ``JUDGE_PX``. The others are misnamed
    or off the paint. That fit starts from the annotated crossings, or where
    there are too few from the frame's own calibration and from the track,
    whichever ends up meeting more markings: starting from its own alone would
    leave out the frames that have none. Kept beside the windows, being slow."""
    out = path.parent.with_name(f"{path.parent.name}-judging") / path.name
    if out.is_file():
        return load(out)
    width, height = w["width"], w["height"]
    kept = {}
    for i, (_, own) in w["evaluated"].items():
        truth = from_soccernet(w["truth"][i], width, height)
        starts = [np.array(own.homography_pitch_to_image)] if own.status == "ok" else []
        tracked = w["track"].frame(i)
        if tracked is not None:
            starts.append(camera_at(w["track"], tracked).ground_homography())
        kept[i] = ()
        for start in starts or [None]:
            fit = annotation_fit(truth, width, height, start) if truth.lines else None
            if fit is None:
                continue
            met = tuple(m for m, e in marking_errors(fit.homography, truth, fit.dimensions,
                                                     fit.distortion(width, height)).items()
                        if e * 960 / width <= JUDGE_PX)
            if len(met) > len(kept[i]):
                kept[i] = met
    save(out, kept)
    return kept


def worst_marking_px(h: np.ndarray | None, k: float, dims: PitchDimensions | None, truth, judges: Sequence[str],
                     width: int, height: int) -> float | None:
    """The worst of the frame's judging markings (px at 960 wide), with the
    pitch whichever way round fits them better."""
    if h is None or dims is None:
        return None
    worst = []
    for m in (h, rotated_half_turn(h, dims)):
        errors = marking_errors(m, truth, dims, lambda p: distort(p, k, width, height))
        worst.append(max(errors.get(j, np.inf) for j in judges))
    return float(min(min(worst), 1e6)) * 960 / width


def _camera_px(solution: ShotSolution, t: int, dims: PitchDimensions, truth, judges: Sequence[str], width: int,
               height: int) -> float | None:
    c = solution.camera(t, width, height)
    return worst_marking_px(c.ground_homography(), c.lens_k, dims, truth, judges, width, height)


def score_window(path: Path) -> list[dict]:
    """One row per evaluated frame that its annotations can judge."""
    w = load(path)
    judges = judging(path, w)
    width, height, f0 = w["width"], w["height"], w["first"]
    n = w["last"] - f0 + 1
    calibrated = {i - f0: _Calibrated(c, "", w["prepared"].get(i)) for i, c in w["calibrations"].items()
                  if f0 <= i <= w["last"]}
    anchors = [Anchor(t, t, c.calibration) for t, c in calibrated.items()
               if c.calibration is not None and c.calibration.reliable]
    dims, motions = w["track"].dimensions, w["motions"]
    track = solve_shot(n, width, height, w["times"], anchors, motions) if anchors else None
    fitted = _fit_lines(track, calibrated, anchors, motions, w["times"], dims, width, height, TrackingSettings(),
                        (False, False))
    out = []
    for i, (frame, own) in sorted(w["evaluated"].items()):
        truth = from_soccernet(w["truth"][i], width, height)
        if len(judges[i]) < MIN_JUDGED:
            continue
        t = i - f0

        def of(result) -> float | None:
            return None if result.status != "ok" else worst_marking_px(
                np.array(result.homography_pitch_to_image), result.lens_k, result.dimensions, truth, judges[i], width,
                height)

        row = {"clip": w["clip"], "window": path.stem, "frame": i,
               "confidence": own.confidence if own.status == "ok" else "failed", "own": of(own),
               "track": None if track is None else _camera_px(track, t, dims, truth, judges[i], width, height),
               "rescued": False, "fitted": fitted is not None}
        weak = row["confidence"] in WEAK
        if weak:
            row["track_start"] = row["own"]
            if track is not None:
                cam = track.camera(t, width, height)
                h = cam.ground_homography() @ np.diag([dims.length / DEFAULT_PITCH.length,
                                                       dims.width / DEFAULT_PITCH.width, 1.0])
                started = fit_prepared(frame, DEFAULT_PITCH, camera=False, track_start=h)
                if started.hypothesis == "track":
                    row["track_start"] = of(started)
        # Without a fit to the lines the app goes on as before.
        row["shot"] = row["track_start"] if weak else row["track"]
        if fitted is not None:
            shot, used, rescued = fitted
            own_lines = frame_support(frame, shot.solution.camera(t, width, height), shot.dimensions)
            row |= {"shot": _camera_px(shot.solution, t, shot.dimensions, truth, judges[i], width, height), "rescued": rescued,
                    "sigma_px": float(shot.solution.image_sigma[t]) * 960 / width, "points": own_lines.points,
                    "markings": len(own_lines.markings), "named": _named(frame), "anchors": len(used),
                    "seen_frames": sum(len(s.markings) >= 3 for s in shot.support.values()),
                    "shot_support": shot.total_support / max(sum(_named(c.found) for c in calibrated.values()
                                                                 if c.found is not None), 1)}
            if own.status == "ok":
                c = shot.solution.camera(t, width, height)
                apart = marking_distances(np.array(own.homography_pitch_to_image), own.lens_k, own.dimensions,
                                           c.ground_homography(), width, height, c.lens_k, shot.dimensions)
                for q in (50, 90, 100):
                    row[f"apart_p{q}_px"] = (float(np.percentile(np.minimum(apart, 1e6), q)) * 960 / width
                                             if len(apart) else None)
        out.append(row)
    return out


def _errors(rows: list[dict], method: str) -> np.ndarray:
    return np.array([MISSING_PX if r.get(method) is None else r[method] for r in rows])


def summarise(rows: list[dict]) -> dict:
    """The frames too weak to be calibrated alone, where the app uses the
    shot; and the others."""
    out = {"frames": len(rows), "clips": len({r["clip"] for r in rows})}
    for name, group in (("weak", [r for r in rows if r["confidence"] in WEAK]),
                        ("strong", [r for r in rows if r["confidence"] not in WEAK])):
        own = _errors(group, "own")
        methods = {}
        for m in ("own", "track", "track_start", "shot") if name == "weak" else ("own", "track", "shot"):
            e = _errors(group, m)
            methods[m] = {"calibrated": float(np.mean(e < MISSING_PX)),
                          "within_px": {f"{t:g}": float(np.mean(e <= t)) for t in (5.0, 10.0, 20.0, 50.0)},
                          "median_px": float(np.median(e)), "p90_px": float(np.percentile(e, 90)),
                          "better_by_2px": int(np.sum(e < own - 2)), "worse_by_2px": int(np.sum(e > own + 2))}
        out[name] = {"frames": len(group), "clips": len({r["clip"] for r in group}), "methods": methods}
    return out


def add_arguments(parser) -> None:
    parser.add_argument("--split", choices=["valid", "test"], default="valid")
    parser.add_argument("--clips", type=int, default=30, help="Use the first this many clips.")
    parser.add_argument("--every", type=int, default=EVERY, help="Evaluate every this-many-th frame.")
    parser.add_argument("--cache", type=Path, required=True, help="Folder of the cached windows.")
    parser.add_argument("--build", action="store_true", help="Fill the cache (slow), then stop.")
    parser.add_argument("--part", default="0/1", help="Build only every n-th window: i/n, to share the work.")
    parser.add_argument("--workers", type=int, default=2, help="Processes scoring at once (about 0.5 GB each).")
    parser.add_argument("--report", type=Path, default=None, help="Write the summary and the rows as JSON.")


def main(args) -> int:
    if args.build:
        i, n = (int(v) for v in args.part.split("/"))
        build(args.split, args.cache, args.clips, args.every, (i, n))
        return 0
    paths = sorted((args.cache / args.split).glob("*.bin"))
    # One thread each: the matrices are small, and more only get in each other's way.
    os.environ.update(OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1")
    with ProcessPoolExecutor(args.workers) as pool:
        rows = [r for part in pool.map(score_window, paths) for r in part]
    report = summarise(rows)
    print(f"{args.split}: {report['frames']} frames of {report['clips']} clips, {len(paths)} windows")
    for name in ("weak", "strong"):
        g = report[name]
        print(f"{name}: {g['frames']} frames of {g['clips']} clips")
        for m, s in g["methods"].items():
            v = s["within_px"]
            print(f"  {m:12s} calibrated {s['calibrated']:6.1%}  within 5/10/20/50 px {v['5']:6.1%} {v['10']:6.1%} "
                  f"{v['20']:6.1%} {v['50']:6.1%}  median {s['median_px']:5.1f}  p90 {s['p90_px']:9.1f}  "
                  f"better {s['better_by_2px']:3d}  worse {s['worse_by_2px']:3d}")
    if args.report is not None:
        args.report.parent.mkdir(parents=True, exist_ok=True)
        args.report.write_text(json.dumps({"summary": report, "rows": rows}, indent=1), encoding="utf-8")
    return 0

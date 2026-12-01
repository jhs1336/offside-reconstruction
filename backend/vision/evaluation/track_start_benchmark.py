"""Does starting a frame's calibration from the camera track help?

The Calibration tab calibrates one frame on its own. Where that frame shows
too little of the pitch, the fit is rated low and can be far off, while the
camera track (keyframes elsewhere in the shot, followed by optical flow)
still knows roughly where the camera points. ``fit_prepared(...,
track_start=...)`` adds the track's prediction as one more start, which wins
only when the frame's own evidence agrees with it best.

This benchmark measures that against ground truth: SoccerNet GSR annotates
the pitch lines in every frame of its 30 s clips. Per clip, the camera is
tracked as the app does it (``track_incident``, a window either side of an
"incident" frame, no saved calibration), at several incident times. Every
``every``-th frame of each window is then calibrated three ways:

- ``own``: the frame alone (what the Calibration tab does today);
- ``track``: the track's prediction for the frame, as it stands;
- ``seeded``: the frame calibrated with the track's prediction as an extra
  start.

Each is scored by the largest distance of any annotated marking point from
its projected template marking (strict names, and symmetric: the pitch
turned end for end when that fits the names better, as the hybrid benchmark
reports both). Nothing here reads the annotations before scoring, and the
track's keyframes are the hybrid's own calibrations, so the evaluation is
held out from both. Per-frame records (with the track's source and
uncertainty at the frame) are written as JSON lines, so a gate on when to use
the track can be chosen on ``valid`` and checked on ``test`` without
recomputing anything.
"""

from __future__ import annotations

import json
import time
from collections import OrderedDict
from dataclasses import replace
from pathlib import Path

import cv2
import numpy as np

from backend.vision.calibration.camera_tracking import TrackingSettings, camera_at, ground_start, track_incident
from backend.vision.calibration.camera_tracking.keyframes import KeyframeSettings
from backend.vision.calibration.hybrid_calibration.calibrator import fit_prepared
from backend.vision.calibration.hybrid_calibration.lens import distort
from backend.vision.calibration.hybrid_calibration.pipeline import moved_px
from backend.vision.calibration.models import PitchDimensions
from backend.vision.calibration.pitch_model import DEFAULT_PITCH
from backend.vision.calibration.semantic_markings.labels import from_soccernet

from .semantic_metrics import marking_errors, rotated_half_turn
from .soccernet_gsr import DEFAULT_GSR

FPS = 25.0
#: Incident times through each 30 s clip; with 4 s either side the windows
#: cover nearly the whole clip.
INCIDENTS_S = (4.0, 12.0, 20.0, 26.0)
EVERY = 5


class GsrClipFrames:
    """A GSR clip's JPEG frames as a camera-tracking ``FrameSource`` (RGB),
    with a few decoded frames kept."""

    def __init__(self, folder: Path, fps: float = FPS, keep: int = 16) -> None:
        self.paths = sorted((folder / "img1").glob("*.jpg"))
        if not self.paths:
            raise FileNotFoundError(f"No frames in {folder / 'img1'}")
        self.fps = fps
        self._keep = keep
        self._cache: OrderedDict[int, np.ndarray] = OrderedDict()
        self.height, self.width = self.image(0).shape[:2]

    def __len__(self) -> int:
        return len(self.paths)

    def pts(self, index: int) -> int:
        return index

    def time_s(self, index: int) -> float:
        return index / self.fps

    @property
    def frame_rate(self) -> float:
        return self.fps

    def bgr(self, index: int) -> np.ndarray:
        return cv2.cvtColor(self.image(index), cv2.COLOR_RGB2BGR)

    def image(self, index: int) -> np.ndarray:
        if index in self._cache:
            self._cache.move_to_end(index)
            return self._cache[index]
        bgr = cv2.imread(str(self.paths[index]), cv2.IMREAD_COLOR)
        if bgr is None:
            raise OSError(f"Could not read {self.paths[index]}")
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        self._cache[index] = rgb
        while len(self._cache) > self._keep:
            self._cache.popitem(last=False)
        return rgb


def clip_lines(folder: Path) -> dict[int, dict[str, np.ndarray]]:
    """Frame index -> annotated pitch polylines (class name -> image px)."""
    labels = json.loads((folder / "Labels-GameState.json").read_text(encoding="utf-8"))
    index_of = {str(im["image_id"]): i for i, im in enumerate(labels["images"])}
    size = {str(im["image_id"]): (im["width"], im["height"]) for im in labels["images"]}
    out = {}
    for a in labels["annotations"]:
        if a.get("supercategory") != "pitch" or not a.get("lines"):
            continue
        w, h = size[str(a["image_id"])]
        out[index_of[str(a["image_id"])]] = {
            name: np.array([(p["x"] * w, p["y"] * h) for p in pts], np.float64)
            for name, pts in a["lines"].items() if len(pts) >= 2}
    return out


def worst_px(h: np.ndarray | None, k: float, dims: PitchDimensions | None, truth, width: int, height: int
             ) -> dict[str, float | None]:
    """The frame's worst marking error (px), strict and symmetric."""
    if h is None or dims is None or not truth.lines:
        return {"strict": None, "symmetric": None}
    dist = (lambda p: distort(p, k, width, height)) if k else None
    strict = marking_errors(h, truth, dims, dist)
    turned = marking_errors(rotated_half_turn(h, dims), truth, dims, dist)
    worst = max(strict.values()) if strict else None
    worst_turned = max(turned.values()) if turned else None
    symmetric = worst
    if strict and np.median(np.minimum(list(turned.values()), 1e6)) < np.median(np.minimum(list(strict.values()), 1e6)):
        symmetric = worst_turned
    return {"strict": _finite(worst), "symmetric": _finite(symmetric)}


def _finite(v: float | None) -> float | None:
    return None if v is None else (float(v) if np.isfinite(v) else 1e9)


def evaluate_clip(folder: Path, service, every: int = EVERY, incidents_s=INCIDENTS_S,
                  done: set[tuple[str, int]] | None = None):
    """Yield one record per evaluated frame of the clip."""
    frames = GsrClipFrames(folder)
    lines = clip_lines(folder)
    calibrator = service.keyframe_calibrator()
    cal = service._load()
    settings = TrackingSettings(before_s=4.0, after_s=4.0, keyframes=replace(KeyframeSettings(), interval_s=1.0))
    seen: set[int] = set()
    for t in incidents_s:
        incident = min(len(frames) - 1, int(round(t * FPS)))
        tick = time.perf_counter()
        try:
            track = track_incident(frames, incident, calibrator, settings, None)
        except Exception as exc:  # report and go on with the next window
            yield {"clip": folder.name, "incident": incident, "error": f"track failed: {exc}"}
            continue
        track_s = time.perf_counter() - tick
        if track.status != "ok" or track.position_m is None:
            yield {"clip": folder.name, "incident": incident, "track_status": track.status,
                   "error": "no track"}
            continue
        kf = {k.index: k for k in track.keyframes}
        for tf in track.frames:
            i = tf.index
            if i % every or i in seen or i not in lines:
                continue
            seen.add(i)
            if done is not None and (folder.name, i) in done:
                continue
            truth = from_soccernet(lines[i], frames.width, frames.height)
            if not truth.lines:
                continue
            prepared = cal.prepare(frames.bgr(i))
            own = fit_prepared(prepared, DEFAULT_PITCH, cal.settings, cal.rules, camera=False)
            start = ground_start(track, tf, DEFAULT_PITCH)
            # No movement limit here: how far each fit moved is recorded, so
            # the limit can be chosen afterwards (a fit over it falls back on
            # ``own``, which is exactly what the limit does in the app).
            seeded = fit_prepared(prepared, DEFAULT_PITCH, cal.settings, cal.rules, camera=False, track_start=start,
                                  track_max_move_px=None)
            moved = None
            if seeded.status == "ok":
                moved = _finite(moved_px(start, np.array(seeded.homography_pitch_to_image), frames.width,
                                         frames.height, DEFAULT_PITCH, seeded.dimensions))
            cam = camera_at(track, tf)

            def score(result):
                if result.status != "ok":
                    return {"strict": None, "symmetric": None}
                return worst_px(np.array(result.homography_pitch_to_image), result.lens_k, result.dimensions, truth,
                                frames.width, frames.height)

            def fit(result) -> dict:
                """What another guard would need, chosen after the run."""
                if result.status != "ok":
                    return {}
                q = result.quality
                return {"h": result.homography_pitch_to_image, "k": result.lens_k,
                        "dims": [result.dimensions.length, result.dimensions.width],
                        "support_points": None if q is None else q.support_points,
                        "markings_seen": None if q is None else q.markings_seen,
                        "keypoint_agreement": None if q is None else q.keypoint_agreement,
                        "keypoints_contradicting": None if q is None else q.keypoints_contradicting}

            k = kf.get(i)
            yield {
                "image_size": [frames.width, frames.height],
                "start": {"h": start.tolist(), "k": tf.lens_k},
                "own_fit": fit(own), "seeded_fit": fit(seeded),
                "clip": folder.name, "frame": i, "incident": incident, "track_s": round(track_s, 1),
                "track_source": tf.source,
                "track_uncertainty_px": None if tf.uncertainty is None else tf.uncertainty.image_px,
                "keyframe_status": None if k is None else k.status,
                "frames_from_incident": i - incident,
                "own": {"status": own.status, "confidence": own.confidence, "hypothesis": own.hypothesis,
                        "uncertainty_p90_px": None if own.quality is None else own.quality.uncertainty_p90_px,
                        "worst_px": score(own)},
                "seeded": {"status": seeded.status, "confidence": seeded.confidence,
                           "hypothesis": seeded.hypothesis, "moved_px": moved,
                           "uncertainty_p90_px": None if seeded.quality is None else seeded.quality.uncertainty_p90_px,
                           "worst_px": score(seeded)},
                "track": {"worst_px": worst_px(cam.ground_homography(), tf.lens_k, track.dimensions, truth,
                                               frames.width, frames.height)},
            }


def run(split: str, out: Path, clips: int | None = None, every: int = EVERY, root: Path = DEFAULT_GSR,
        incidents_s: tuple[float, ...] = INCIDENTS_S) -> None:
    """Evaluate the split's clips, appending records to ``out`` (JSON lines);
    frames already in ``out`` are skipped, so a run can be resumed."""
    from backend.api.automatic_calibration import AutomaticCalibrationService

    folders = sorted(p for p in (root / split).iterdir() if (p / "Labels-GameState.json").is_file())[:clips]
    done: set[tuple[str, int]] = set()
    finished: set[str] = set()
    if out.is_file():
        for line in out.read_text(encoding="utf-8").splitlines():
            r = json.loads(line)
            if "frame" in r:
                done.add((r["clip"], r["frame"]))
            if r.get("clip_done"):
                finished.add(r["clip"])
    service = AutomaticCalibrationService()
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("a", encoding="utf-8") as f:
        for n, folder in enumerate(folders, 1):
            if folder.name in finished:
                continue
            tick = time.perf_counter()
            count = 0
            for record in evaluate_clip(folder, service, every, incidents_s, done=done):
                f.write(json.dumps(record) + "\n")
                f.flush()
                count += "frame" in record
            f.write(json.dumps({"clip": folder.name, "clip_done": True}) + "\n")
            f.flush()
            print(f"[{n}/{len(folders)}] {folder.name}: {count} frames in {time.perf_counter() - tick:.0f} s",
                  flush=True)


#: Errors of frames without a calibration, for the statistics.
MISSING_PX = 1e6
#: Movement limits compared in the summary (px at 960 wide).
LIMITS_PX = (20.0, 40.0, 60.0, 100.0, 200.0)


def load(path: Path) -> list[dict]:
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    return [r for r in rows if "frame" in r]


def _stats(chosen: np.ndarray, own: np.ndarray) -> dict:
    d = chosen - own
    return {
        "calibrated": float(np.mean(chosen < MISSING_PX)),
        "within_px": {f"{t:g}": float(np.mean(chosen <= t)) for t in (5.0, 10.0, 20.0, 50.0)},
        "median_px": float(np.median(chosen)),
        "changed": int(np.sum(np.abs(d) > 1e-6)),
        "better_by_2px": int(np.sum(d < -2)),
        "worse_by_2px": int(np.sum(d > 2)),
        "worse_by_20px": int(np.sum(d > 20)),
    }


def summarise(records: list[dict], key: str = "symmetric", limit_px: float | None = None) -> dict:
    """The frames where the app would use the track (own fit low or
    failed): each method's worst-marking error (px at 960 wide), and how it
    compares with the frame's own fit. ``limit_px`` is the app's movement
    limit (default ``calibrator.TRACK_MAX_MOVE_PX``)."""
    from backend.vision.calibration.hybrid_calibration.calibrator import TRACK_MAX_MOVE_PX

    limit_px = TRACK_MAX_MOVE_PX if limit_px is None else limit_px
    pop = [r for r in records if r["own"]["status"] != "ok" or r["own"]["confidence"] == "low"]

    def errors(method: str) -> np.ndarray:
        return np.array([MISSING_PX if r[method]["worst_px"][key] is None
                         else r[method]["worst_px"][key] * 960 / r["image_size"][0] for r in pop])

    own, seeded, track = errors("own"), errors("seeded"), errors("track")
    won = np.array([r["seeded"]["hypothesis"] == "track" for r in pop])
    moved = np.array([MISSING_PX if r["seeded"]["moved_px"] is None else r["seeded"]["moved_px"] for r in pop])

    def guarded(limit: float) -> np.ndarray:
        return np.where(won & (moved > limit), own, seeded)

    return {
        "frames": len(records),
        "trigger_frames": len(pop),
        "own_failed": int(sum(r["own"]["status"] != "ok" for r in pop)),
        "track_start_won": int(won.sum()),
        "limit_px": limit_px,
        "methods": {
            "own": _stats(own, own),
            "track_alone": _stats(track, own),
            "track_start_no_limit": _stats(seeded, own),
            "track_start": _stats(guarded(limit_px), own),
        },
        "limits": {f"{lim:g}": _stats(guarded(lim), own) for lim in LIMITS_PX},
    }


def add_arguments(parser) -> None:
    parser.add_argument("--split", choices=["valid", "test"], default="valid")
    parser.add_argument("--clips", type=int, default=30, help="Use the first this many clips.")
    parser.add_argument("--every", type=int, default=10, help="Evaluate every this-many-th frame.")
    parser.add_argument("--incidents", default="8,22", help="Incident times (s), comma-separated.")
    parser.add_argument("--records", type=Path, required=True, help="JSON lines written (and resumed).")
    parser.add_argument("--summarise", action="store_true", help="Only summarise existing records.")
    parser.add_argument("--report", type=Path, default=None, help="Write the summary as JSON.")


def main(args) -> int:
    if not args.summarise:
        run(args.split, args.records, args.clips, args.every,
            incidents_s=tuple(float(t) for t in args.incidents.split(",")))
    records = load(args.records)
    report = {key: summarise(records, key) for key in ("symmetric", "strict")}
    for key, s in report.items():
        print(f"{key}: {s['frames']} frames, {s['trigger_frames']} where the own fit is low or failed "
              f"({s['own_failed']} failed), the track's start won {s['track_start_won']}")
        for name, m in {**s["methods"], **{f"limit {k} px": v for k, v in s["limits"].items()}}.items():
            w = m["within_px"]
            print(f"  {name:22s} calibrated {m['calibrated']:6.1%}  within 5/10/20/50 px {w['5']:6.1%} {w['10']:6.1%} "
                  f"{w['20']:6.1%} {w['50']:6.1%}  median {m['median_px']:6.1f}  better {m['better_by_2px']:3d}  "
                  f"worse {m['worse_by_2px']:3d}  worse by 20 px {m['worse_by_20px']:3d}")
    if args.report is not None:
        args.report.parent.mkdir(parents=True, exist_ok=True)
        args.report.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return 0

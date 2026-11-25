"""Benchmark the hybrid automatic calibration on SoccerNet calibration frames.

For the same frames it scores (``semantic_metrics.CalibrationScore``):

- the hybrid calibration, overall and by confidence level, so the rating
  can be judged by how accurate each level really is;
- the semantic network on its own: its landmarks and line crossings
  through the manual-calibration solver, the best calibration of step 2;
- a ceiling: the hybrid's calibration model fitted directly to the frame's
  annotations (``reference_calibration``).

It also scores the camera model (``camera_model``) in 3D, on the annotated
goal posts and crossbars (``camera_metrics``), against its own ceiling (the
camera fitted to the annotations, ``camera_ceiling``), and by the camera's
rating; and the ground accuracy of the camera's own view of the ground.

Each is scored strictly and with the pitch's end-for-end symmetry allowed
(``CalibrationScore.symmetric``), as SoccerNet's own benchmark does.

The network runs in the calling process, in batches; everything after it
(classical detection, fitting, scoring) runs in worker processes.
"""

from __future__ import annotations

import platform
import time
from collections.abc import Callable
from concurrent.futures import Future, ProcessPoolExecutor
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np
import torch

from backend.vision.calibration.camera_model.models import camera_of
from backend.vision.calibration.hybrid_calibration.calibrator import fit_prepared, prepare_from
from backend.vision.calibration.hybrid_calibration.lens import distort
from backend.vision.calibration.hybrid_calibration.pipeline import HybridSettings
from backend.vision.calibration.semantic_markings.decode import DecodeSettings, decode
from backend.vision.calibration.semantic_markings.detector import SemanticMarkingDetector, calibrate
from backend.vision.calibration.semantic_markings.labels import from_soccernet
from backend.vision.calibration.semantic_markings.models import SemanticDetection
from backend.vision.calibration.validation.acceptance import features_of
from backend.vision.calibration.validation.measure import measure
from backend.vision.calibration.validation.validate import detections_of, mapping_of

from .camera_ceiling import annotation_camera
from .camera_metrics import GoalFrameScore, goal_count, half_turned, structure_errors
from .reference_calibration import annotation_fit
from .semantic_metrics import CalibrationScore, marking_errors, rotated_half_turn
from .soccernet_calibration import SoccerNetCalibrationSet, Split

LEVELS = ("high", "medium", "low")
VARIANTS = ("hybrid", "network", "ceiling", "camera_ground")
CAMERA_VARIANTS = ("camera", "camera_ceiling")
RATINGS = ("good", "usable", "poor")


def _pair() -> tuple[CalibrationScore, CalibrationScore]:
    return CalibrationScore(), CalibrationScore(symmetric=True)


def _goal_pair() -> tuple[GoalFrameScore, GoalFrameScore]:
    return GoalFrameScore(), GoalFrameScore()


@dataclass
class HybridBenchmarkResult:
    split: str
    frames: list[str]
    checkpoint: str
    #: Variant -> (strict, symmetric) scores.
    scores: dict[str, tuple[CalibrationScore, CalibrationScore]] = field(
        default_factory=lambda: {v: _pair() for v in VARIANTS})
    #: Confidence level -> (strict, symmetric) scores of the hybrid.
    by_confidence: dict[str, tuple[CalibrationScore, CalibrationScore]] = field(
        default_factory=lambda: {level: _pair() for level in LEVELS})
    #: Camera variant -> (strict, symmetric) goal-frame scores, and the
    #: camera's goal-frame scores by its rating.
    goals: dict[str, tuple[GoalFrameScore, GoalFrameScore]] = field(
        default_factory=lambda: {v: _goal_pair() for v in CAMERA_VARIANTS})
    goals_by_rating: dict[str, tuple[GoalFrameScore, GoalFrameScore]] = field(
        default_factory=lambda: {r: _goal_pair() for r in RATINGS})
    records: list[dict] = field(default_factory=list)
    network_seconds: float = 0.0
    settings: dict = field(default_factory=dict)

    def to_dict(self) -> dict:
        n = max(len(self.frames), 1)

        def both(pair: tuple[CalibrationScore, CalibrationScore]) -> dict:
            return {"strict": pair[0].summary(), "symmetric": pair[1].summary()}

        levels = {}
        for level, pair in self.by_confidence.items():
            levels[level] = {"share_of_frames": pair[0].frames / n, **both(pair)}
        timings = {k: float(np.median([r["timings_ms"][k] for r in self.records if k in r["timings_ms"]]))
                   for k in ("classical", "fit", "camera")
                   if any(k in r["timings_ms"] for r in self.records)} if self.records else {}
        timings["network"] = 1000 * self.network_seconds / n
        def goals(pair: tuple[GoalFrameScore, GoalFrameScore]) -> dict:
            return {"strict": pair[0].summary(), "symmetric": pair[1].summary()}

        cams = [r["camera"] for r in self.records if r.get("camera")]
        sources = [c["focal_source"] for c in cams]
        return {
            "split": self.split,
            "frame_count": len(self.frames),
            "checkpoint": self.checkpoint,
            "calibration": {v: both(p) for v, p in self.scores.items()},
            "camera": {
                "goal_frames": {v: goals(p) for v, p in self.goals.items()},
                "goal_frames_by_rating": {
                    r: {"share_of_cameras": sum(c["rating"] == r for c in cams) / max(len(cams), 1), **goals(p)}
                    for r, p in self.goals_by_rating.items()},
                "focal_measured_share": sources.count("measured") / max(len(sources), 1),
                "median_fov_deg": float(np.median([c["fov_deg"] for c in cams])) if cams else None,
            },
            "by_confidence": levels,
            "no_calibration_share": sum(r["status"] != "ok" for r in self.records) / n,
            "median_ms": timings,
            "settings": self.settings,
            "versions": {"python": platform.python_version(), "torch": str(torch.__version__),
                         "numpy": np.__version__},
            "frames": self.records,
        }


def _score(h: np.ndarray | None, truth, dims=None, k: float = 0.0, width: int = 0, height: int = 0
           ) -> tuple[CalibrationScore, CalibrationScore]:
    pair = _pair()
    dist = (lambda p: distort(p, k, width, height)) if h is not None and k else None
    for s in pair:
        if dims is None:
            s.add(h, truth, distortion=dist)
        else:
            s.add(h, truth, dims, distortion=dist)
    return pair


@dataclass(frozen=True)
class _Job:
    folder: str
    name: str
    probs: np.ndarray  # float16
    scale: tuple[float, float]
    decode: DecodeSettings
    model: str
    input_size: tuple[int, int]
    settings: HybridSettings


def _work(job: _Job) -> dict:
    dataset = SoccerNetCalibrationSet(Path(job.folder))
    frame = dataset.load(job.name)
    image = frame.read_image()
    probs = job.probs.astype(np.float32)
    keypoints, lines = decode(probs, job.scale, job.decode, frame=(frame.width, frame.height))
    detection = SemanticDetection(model=job.model, image_width=frame.width, image_height=frame.height,
                                  input_width=job.input_size[0], input_height=job.input_size[1],
                                  keypoints=keypoints, lines=lines)
    prepared = prepare_from(image, probs, job.scale, detection)
    cal = fit_prepared(prepared, settings=job.settings)
    truth = from_soccernet(frame.polylines, frame.width, frame.height)
    h = np.array(cal.homography_pitch_to_image) if cal.status == "ok" else None
    validation = None
    if cal.status == "ok":
        mapping = mapping_of(cal)
        validation = features_of(measure(mapping, detections_of(prepared)), cal, mapping)
    hybrid = _score(h, truth, cal.dimensions, cal.lens_k, frame.width, frame.height)
    network_fit = calibrate(detection, use_lines=True)
    h_net = np.array(network_fit.homography_pitch_to_image) if network_fit.status == "ok" else None
    network = _score(h_net, truth)
    ref = annotation_fit(truth, frame.width, frame.height, start=h if h is not None else h_net)
    ceiling = _score(None if ref is None else ref.homography, truth, None if ref is None else ref.dimensions,
                     0.0 if ref is None else ref.k, frame.width, frame.height)
    goals = _goal_pair()
    goals_ceiling = _goal_pair()
    camera_ground = _pair()
    n_goals = goal_count(truth)
    camera_record = None
    if cal.camera is not None and cal.camera.status == "ok":
        cam = camera_of(cal.camera)
        dims = cal.dimensions
        camera_ground = _score(cam.ground_homography(), truth, dims, cam.lens_k, frame.width, frame.height)
        _goal_scores(goals, cam, truth, dims, n_goals, frame.width, frame.height)
        camera_record = {"rating": cal.camera.quality.rating, "focal_source": cal.camera.focal_source,
                         "fov_deg": cal.camera.intrinsics.fov_deg[0], "position_m": cal.camera.pose.position_m,
                         "height_px": cal.camera.uncertainty.height_px}
    else:
        for s in goals:
            s.add(None, n_goals)
        for s in camera_ground:
            s.add(None, truth)
    ceiling_cam, ceiling_dims = annotation_camera(truth, frame.width, frame.height,
                                                  start=h if h is not None else h_net)
    if ceiling_cam is not None:
        _goal_scores(goals_ceiling, ceiling_cam, truth, ceiling_dims, n_goals, frame.width, frame.height)
    else:
        for s in goals_ceiling:
            s.add(None, n_goals)
    errors = {}
    if h is not None:
        dist = (lambda p: distort(p, cal.lens_k, frame.width, frame.height)) if cal.lens_k else None
        errors["hybrid"] = _finite(marking_errors(h, truth, cal.dimensions, dist))
        errors["hybrid_turned"] = _finite(marking_errors(rotated_half_turn(h, cal.dimensions), truth,
                                                         cal.dimensions, dist))
    if ref is not None:
        errors["ceiling"] = _finite(marking_errors(ref.homography, truth, ref.dimensions,
                                                   ref.distortion(frame.width, frame.height)))
    q = cal.quality
    record = {
        "name": job.name, "status": cal.status, "confidence": cal.confidence, "hypothesis": cal.hypothesis,
        "timings_ms": cal.timings_ms, "lens_k": cal.lens_k,
        "dimensions": None if cal.dimensions is None else [cal.dimensions.length, cal.dimensions.width],
        "dimensions_measured": cal.dimensions_measured,
        "quality": None if q is None else q.model_dump(),
        "worst_px": {v: {"strict": p[0].frame_worst_px[0] if p[0].frame_worst_px else None,
                         "symmetric": p[1].frame_worst_px[0] if p[1].frame_worst_px else None}
                     for v, p in (("hybrid", hybrid), ("network", network), ("ceiling", ceiling))},
        "warnings": cal.warnings,
        "names_from": cal.names_from,
        "camera": camera_record,
        "ends": cal.ends,
        "validation": validation,
        "marking_errors_px": errors,
    }
    return {"record": record,
            "scores": {"hybrid": hybrid, "network": network, "ceiling": ceiling, "camera_ground": camera_ground},
            "goals": {"camera": goals, "camera_ceiling": goals_ceiling}}


def _finite(errors: dict[str, float]) -> dict[str, float]:
    """Per-marking errors with ``inf`` (behind the camera) as 1e9, for JSON."""
    return {k: (round(float(v), 3) if np.isfinite(v) else 1e9) for k, v in errors.items()}


def _goal_scores(pair: tuple[GoalFrameScore, GoalFrameScore], cam, truth, dims, n_goals: int, width: int,
                 height: int) -> None:
    """Strict and symmetric goal-frame scores of one camera. The symmetric
    end is the one its ground markings fit better."""
    errors = structure_errors(cam, truth, dims)
    pair[0].add(errors, n_goals)
    turned = half_turned(cam, dims)

    def distortion(p, k=cam.lens_k):
        return distort(p, k, width, height)

    mine = marking_errors(cam.ground_homography(), truth, dims, distortion)
    theirs = marking_errors(turned.ground_homography(), truth, dims, distortion)
    if mine and np.median(np.minimum(list(theirs.values()), 1e6)) < np.median(np.minimum(list(mine.values()), 1e6)):
        errors = structure_errors(turned, truth, dims)
    pair[1].add(errors, n_goals)


def run_hybrid_benchmark(
    dataset: SoccerNetCalibrationSet,
    detector: SemanticMarkingDetector,
    split: Split,
    per_match: int | None = None,
    limit: int | None = None,
    seed: int = 0,
    workers: int = 4,
    batch_size: int = 8,
    settings: HybridSettings = HybridSettings(),
    progress: Callable[[int, int], None] | None = None,
    names: list[str] | None = None,
) -> HybridBenchmarkResult:
    """``per_match=None`` uses every frame of the split; ``names`` picks the
    frames explicitly instead (``split`` is then only a label)."""
    if names is None:
        names = dataset.names(split) if per_match is None else dataset.sample(split, per_match, seed)
    if limit is not None:
        names = names[:limit]
    result = HybridBenchmarkResult(split=split, frames=names, checkpoint=detector.checkpoint.name,
                                   settings=asdict(settings))
    done = 0

    def collect(out: dict) -> None:
        nonlocal done
        record = out["record"]
        result.records.append(record)
        for variant, pair in out["scores"].items():
            for mine, theirs in zip(result.scores[variant], pair):
                mine.merge(theirs)
        for variant, pair in out["goals"].items():
            for mine, theirs in zip(result.goals[variant], pair):
                mine.merge(theirs)
        if record["camera"] is not None:
            for mine, theirs in zip(result.goals_by_rating[record["camera"]["rating"]], out["goals"]["camera"]):
                mine.merge(theirs)
        level = record["confidence"]
        if level is not None:
            for mine, theirs in zip(result.by_confidence[level], out["scores"]["hybrid"]):
                mine.merge(theirs)
        done += 1
        if progress is not None:
            progress(done, len(names))

    with ProcessPoolExecutor(max_workers=workers) as pool:
        pending: list[Future] = []
        for start in range(0, len(names), batch_size):
            batch = names[start:start + batch_size]
            images = [dataset.load(n).read_image() for n in batch]
            tick = time.perf_counter()
            if len({im.shape for im in images}) == 1:
                heat = detector.heatmaps(images)
            else:
                heat = [detector.heatmaps([im])[0] for im in images]
            result.network_seconds += time.perf_counter() - tick
            for name, image, (probs, scale) in zip(batch, images, heat):
                h, w = image.shape[:2]
                job = _Job(str(dataset.folder), name, probs.astype(np.float16), scale, detector.settings,
                           detector.checkpoint.name, detector.geometry.input_size(w, h), settings)
                pending.append(pool.submit(_work, job))
            # Keep the queue short so heatmaps do not pile up in memory.
            while len(pending) > 4 * workers:
                collect(pending.pop(0).result())
        for future in pending:
            collect(future.result())
    result.records.sort(key=lambda r: r["name"])
    return result

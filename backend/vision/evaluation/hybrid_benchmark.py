"""Benchmark the hybrid automatic calibration on SoccerNet calibration frames.

For the same frames it scores (``semantic_metrics.CalibrationScore``):

- the hybrid calibration, overall and by confidence level, so the rating
  can be judged by how accurate each level really is;
- the semantic network on its own: its landmarks and line crossings
  through the manual-calibration solver, the best calibration of step 2;
- a ceiling: the hybrid's calibration model fitted directly to the frame's
  annotations (``reference_calibration``).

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

from backend.vision.calibration.hybrid_calibration.calibrator import calibrate_from
from backend.vision.calibration.hybrid_calibration.lens import distort
from backend.vision.calibration.hybrid_calibration.pipeline import HybridSettings
from backend.vision.calibration.semantic_markings.decode import DecodeSettings, decode
from backend.vision.calibration.semantic_markings.detector import SemanticMarkingDetector, calibrate
from backend.vision.calibration.semantic_markings.labels import from_soccernet
from backend.vision.calibration.semantic_markings.models import SemanticDetection

from .reference_calibration import annotation_fit
from .semantic_metrics import CalibrationScore
from .soccernet_calibration import SoccerNetCalibrationSet, Split

LEVELS = ("high", "medium", "low")
VARIANTS = ("hybrid", "network", "ceiling")


def _pair() -> tuple[CalibrationScore, CalibrationScore]:
    return CalibrationScore(), CalibrationScore(symmetric=True)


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
        timings = {k: float(np.median([r["timings_ms"][k] for r in self.records if r["timings_ms"]]))
                   for k in ("classical", "fit")} if self.records else {}
        timings["network"] = 1000 * self.network_seconds / n
        return {
            "split": self.split,
            "frame_count": len(self.frames),
            "checkpoint": self.checkpoint,
            "calibration": {v: both(p) for v, p in self.scores.items()},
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
    cal = calibrate_from(image, probs, job.scale, detection, settings=job.settings)
    truth = from_soccernet(frame.polylines, frame.width, frame.height)
    h = np.array(cal.homography_pitch_to_image) if cal.status == "ok" else None
    hybrid = _score(h, truth, cal.dimensions, cal.lens_k, frame.width, frame.height)
    network_fit = calibrate(detection, use_lines=True)
    h_net = np.array(network_fit.homography_pitch_to_image) if network_fit.status == "ok" else None
    network = _score(h_net, truth)
    ref = annotation_fit(truth, frame.width, frame.height, start=h if h is not None else h_net)
    ceiling = _score(None if ref is None else ref.homography, truth, None if ref is None else ref.dimensions,
                     0.0 if ref is None else ref.k, frame.width, frame.height)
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
    }
    return {"record": record, "scores": {"hybrid": hybrid, "network": network, "ceiling": ceiling}}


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

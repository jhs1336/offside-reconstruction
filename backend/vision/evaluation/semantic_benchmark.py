"""Benchmark the learned semantic marking detector on SoccerNet calibration frames.

Reports, per tolerance (see ``semantic_metrics``):

- keypoints by name, and how many misses were naming confusions;
- lines by class (pixel precision and recall against the same class);
- calibration: a homography fitted with the manual-calibration solver,
  checked against every annotated marking, once from the detected
  landmarks alone and once adding the crossings of detected lines
  (``detector.line_crossings``);
- the same class-agnostic segment and junction scores as the classical
  benchmark (``marking_benchmark``), so the two detectors can be compared
  on equal terms.
"""

from __future__ import annotations

import platform
import time
from collections.abc import Callable
from dataclasses import asdict, dataclass, field

import numpy as np
import torch

from backend.vision.calibration.semantic_markings.classes import KEYPOINT_BY_ID, LINE_BY_ID
from backend.vision.calibration.semantic_markings.detector import SemanticMarkingDetector, calibrate
from backend.vision.calibration.semantic_markings.labels import from_soccernet

from .marking_metrics import FrameTruth, Score, rasterize, score_mask, score_points
from .semantic_metrics import CalibrationScore, KeypointScore, LineScore
from .soccernet_calibration import SoccerNetCalibrationSet, Split

TOLERANCES_PX = (5.0, 10.0)


def _is_straight_junction(landmark_id: str) -> bool:
    """Crossings of two painted straight lines: what the classical junction
    ground truth contains (no circles, no goal posts)."""
    kp = KEYPOINT_BY_ID[landmark_id]
    return kp.crossing is None and all(LINE_BY_ID[c].kind == "straight" for c in kp.lines)


@dataclass
class SemanticBenchmarkResult:
    split: str
    frames: list[str]
    checkpoint: str
    keypoints: dict[float, KeypointScore] = field(default_factory=dict)
    lines: dict[float, LineScore] = field(default_factory=dict)
    calibration: CalibrationScore = field(default_factory=CalibrationScore)
    calibration_with_lines: CalibrationScore = field(default_factory=CalibrationScore)
    agnostic_lines: dict[float, Score] = field(default_factory=dict)
    agnostic_junctions: dict[float, Score] = field(default_factory=dict)
    fit_ratings: dict[str, int] = field(default_factory=dict)
    seconds: float = 0.0
    settings: dict = field(default_factory=dict)
    training: dict = field(default_factory=dict)

    def to_dict(self) -> dict:
        n = max(len(self.frames), 1)

        def score(s: Score) -> dict[str, float]:
            return {"precision": s.precision, "recall": s.recall, "f1": s.f1}

        return {
            "split": self.split,
            "frame_count": len(self.frames),
            "checkpoint": self.checkpoint,
            "keypoints": {f"{t:g}px": s.totals() for t, s in self.keypoints.items()},
            "keypoints_per_class_5px": self.keypoints[5.0].per_class() if 5.0 in self.keypoints else {},
            "lines": {f"{t:g}px": {kind: score(s.total(kinds)) for kind, kinds in
                                   (("all", ("straight", "curve", "goal_frame")), ("straight", ("straight",)),
                                    ("curve", ("curve",)), ("goal_frame", ("goal_frame",)))}
                      for t, s in self.lines.items()},
            "lines_per_class_5px": {k: score(v) for k, v in sorted(self.lines[5.0].per_class.items())}
            if 5.0 in self.lines else {},
            "calibration": self.calibration.summary(),
            "calibration_with_lines": self.calibration_with_lines.summary(),
            "fit_ratings": self.fit_ratings,
            "class_agnostic": {
                "segments": {f"{t:g}px": score(s) for t, s in self.agnostic_lines.items()},
                "junctions": {f"{t:g}px": score(s) for t, s in self.agnostic_junctions.items()},
            },
            "ms_per_frame": 1000 * self.seconds / n,
            "decode_settings": self.settings,
            "frames": self.frames,
            "versions": {"python": platform.python_version(), "torch": str(torch.__version__),
                         "numpy": np.__version__},
        }


def run_semantic_benchmark(
    dataset: SoccerNetCalibrationSet,
    detector: SemanticMarkingDetector,
    split: Split,
    per_match: int | None = None,
    limit: int | None = None,
    seed: int = 0,
    batch_size: int = 8,
    progress: Callable[[int, int], None] | None = None,
    names: list[str] | None = None,
) -> SemanticBenchmarkResult:
    """``per_match=None`` uses every frame of the split; ``names`` picks the
    frames explicitly instead (``split`` is then only a label)."""
    if names is None:
        names = dataset.names(split) if per_match is None else dataset.sample(split, per_match, seed)
    if limit is not None:
        names = names[:limit]
    result = SemanticBenchmarkResult(split=split, frames=names, checkpoint=detector.checkpoint.name,
                                     settings=asdict(detector.settings), training=detector.training)
    for t in TOLERANCES_PX:
        result.keypoints[t], result.lines[t] = KeypointScore(t), LineScore(t)
        result.agnostic_lines[t], result.agnostic_junctions[t] = Score(), Score()
    done = 0
    for start in range(0, len(names), batch_size):
        frames = [dataset.load(n) for n in names[start:start + batch_size]]
        images = [f.read_image() for f in frames]
        tick = time.perf_counter()
        detections = detector.detect_batch(images) if len({im.shape for im in images}) == 1 else [
            detector.detect(im) for im in images]
        result.seconds += time.perf_counter() - tick
        for frame, det in zip(frames, detections):
            truth = from_soccernet(frame.polylines, frame.width, frame.height)
            shape = (frame.height, frame.width)
            points = {k.landmark_id: (k.u, k.v) for k in det.keypoints}
            lines = {ln.class_id: np.array(ln.points) for ln in det.lines}
            classical_truth = FrameTruth.of(frame)
            ground = rasterize([v for k, v in lines.items() if LINE_BY_ID[k].kind != "goal_frame"], shape)
            junctions = np.array([p for k, p in points.items() if _is_straight_junction(k)]).reshape(-1, 2)
            for t in TOLERANCES_PX:
                result.keypoints[t].add(points, truth.keypoints)
                result.lines[t].add(lines, truth.lines, shape)
                result.agnostic_lines[t] += score_mask(ground, classical_truth, t)
                result.agnostic_junctions[t] += score_points(junctions, classical_truth, t)
            for use_lines, table in ((False, result.calibration), (True, result.calibration_with_lines)):
                fit = calibrate(det, use_lines=use_lines)
                if not use_lines:
                    rating = fit.quality.rating if fit.quality is not None else fit.status
                    result.fit_ratings[rating] = result.fit_ratings.get(rating, 0) + 1
                table.add(np.array(fit.homography_pitch_to_image) if fit.status == "ok" else None, truth)
            done += 1
            if progress is not None:
                progress(done, len(names))
    return result

"""Benchmark pitch-marking detection on SoccerNet calibration frames.

Detected segments are scored by their drawn pixels against the annotated
markings, and junctions against the annotated line junctions (see
``marking_metrics``), at 5 and 10 pixels. Frames are taken per match from
one split, so tuning on ``dev`` and reporting on ``test`` never share a
match.
"""

from __future__ import annotations

import platform
import time
from collections.abc import Callable
from dataclasses import dataclass, field

import cv2
import numpy as np

from backend.vision.calibration.marking_detection import (
    DEFAULT_SETTINGS,
    DetectionSettings,
    MarkingDetection,
    detect_markings,
)

from .marking_metrics import FrameTruth, Score, score_points, score_segments
from .soccernet_calibration import SoccerNetCalibrationSet, Split

TOLERANCES_PX = (5.0, 10.0)


@dataclass
class BenchmarkResult:
    split: str
    frames: list[str]
    settings: DetectionSettings
    segments: dict[float, Score] = field(default_factory=dict)
    junctions: dict[float, Score] = field(default_factory=dict)
    segment_count: int = 0
    junction_count: int = 0
    field_fallbacks: int = 0
    seconds: float = 0.0

    def to_dict(self) -> dict:
        n = max(len(self.frames), 1)

        def scores(table: dict[float, Score]) -> dict[str, dict[str, float]]:
            return {
                f"{tol:g}px": {"precision": s.precision, "recall": s.recall, "f1": s.f1}
                for tol, s in table.items()
            }

        return {
            "split": self.split,
            "frame_count": len(self.frames),
            "frames": self.frames,
            "segments": scores(self.segments),
            "junctions": scores(self.junctions),
            "segments_per_frame": self.segment_count / n,
            "junctions_per_frame": self.junction_count / n,
            "field_fallbacks": self.field_fallbacks,
            "ms_per_frame": 1000 * self.seconds / n,
            "settings": self.settings.model_dump(mode="json"),
            "versions": {
                "python": platform.python_version(),
                "opencv": cv2.__version__,
                "numpy": np.__version__,
            },
        }


def run_benchmark(
    dataset: SoccerNetCalibrationSet,
    split: Split,
    per_match: int,
    settings: DetectionSettings = DEFAULT_SETTINGS,
    limit: int | None = None,
    seed: int = 0,
    progress: Callable[[int, int], None] | None = None,
) -> BenchmarkResult:
    names = dataset.sample(split, per_match, seed)
    if limit is not None:
        names = names[:limit]
    result = BenchmarkResult(split=split, frames=names, settings=settings)
    for tol in TOLERANCES_PX:
        result.segments[tol], result.junctions[tol] = Score(), Score()
    for k, frame in enumerate(dataset.frames(names)):
        image = frame.read_image()
        truth = FrameTruth.of(frame)
        start = time.perf_counter()
        detection: MarkingDetection = detect_markings(image, settings)
        result.seconds += time.perf_counter() - start
        segs = np.array([(s.u1, s.v1, s.u2, s.v2) for s in detection.segments]).reshape(-1, 4)
        points = np.array([(j.u, j.v) for j in detection.junctions]).reshape(-1, 2)
        for tol in TOLERANCES_PX:
            result.segments[tol] += score_segments(segs, truth, tol)
            result.junctions[tol] += score_points(points, truth, tol)
        result.segment_count += len(detection.segments)
        result.junction_count += len(detection.junctions)
        result.field_fallbacks += detection.field_fallback
        if progress is not None:
            progress(k + 1, len(names))
    return result

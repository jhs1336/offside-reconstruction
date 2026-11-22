"""Metrics for semantic pitch-marking detection against SoccerNet annotations.

Three questions, each scored on its own:

- Keypoints: is each predicted landmark within ``tol`` pixels of the
  landmark of the same name (derived from the annotated lines)? A predicted
  point that misses its own landmark but lands on another one counts as
  *confused*, which separates naming mistakes from localisation mistakes.
- Lines: tolerance-based pixel precision and recall per line class, as in
  ``marking_metrics`` but against the annotation of the same class only.
- Calibration: a homography fitted to the predicted keypoints projects the
  pitch template into the frame. Each annotated ground marking counts as
  correct at ``t`` when all of its annotated points lie within ``t`` pixels
  of the projected template marking of the same name, in the spirit of the
  SoccerNet calibration benchmark's accuracy at 5, 10 and 20 pixels.

Ground truth comes from ``semantic_markings.labels``. Tolerances are in
pixels at the source size (960x540 for SoccerNet).
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass, field

import numpy as np

from backend.vision.calibration import homography as hg
from backend.vision.calibration.models import PitchDimensions
from backend.vision.calibration.pitch_model import DEFAULT_PITCH
from backend.vision.calibration.semantic_markings.classes import (
    LINE_BY_ID,
    keypoint_pitch_position,
    line_pitch_points,
)
from backend.vision.calibration.semantic_markings.labels import SemanticLabels, distance_to_polyline

from .marking_metrics import Score, distance_to, rasterize


@dataclass
class KeypointScore:
    tolerance_px: float
    #: Per class: predicted, correct, annotated, confused.
    predicted: dict[str, int] = field(default_factory=lambda: defaultdict(int))
    correct: dict[str, int] = field(default_factory=lambda: defaultdict(int))
    annotated: dict[str, int] = field(default_factory=lambda: defaultdict(int))
    confused: dict[str, int] = field(default_factory=lambda: defaultdict(int))
    errors_px: list[float] = field(default_factory=list)

    def add(self, predicted: dict[str, tuple[float, float]], truth: dict[str, np.ndarray]) -> None:
        for name in truth:
            self.annotated[name] += 1
        for name, (u, v) in predicted.items():
            self.predicted[name] += 1
            p = np.array([u, v])
            if name in truth:
                err = float(np.hypot(*(truth[name] - p)))
                if err <= self.tolerance_px:
                    self.correct[name] += 1
                    self.errors_px.append(err)
                    continue
            if any(np.hypot(*(q - p)) <= self.tolerance_px for k, q in truth.items() if k != name):
                self.confused[name] += 1

    def totals(self) -> dict[str, float]:
        p, c, a = sum(self.predicted.values()), sum(self.correct.values()), sum(self.annotated.values())
        precision, recall = (c / p if p else 0.0), (c / a if a else 0.0)
        f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
        return {
            "precision": precision, "recall": recall, "f1": f1,
            "predicted": p, "annotated": a, "correct": c,
            "confused_share_of_predicted": sum(self.confused.values()) / p if p else 0.0,
            "median_error_px": float(np.median(self.errors_px)) if self.errors_px else float("nan"),
            "mean_error_px": float(np.mean(self.errors_px)) if self.errors_px else float("nan"),
        }

    def per_class(self) -> dict[str, dict[str, float]]:
        out = {}
        for name in sorted(set(self.predicted) | set(self.annotated)):
            p, c, a = self.predicted[name], self.correct[name], self.annotated[name]
            out[name] = {"precision": c / p if p else 0.0, "recall": c / a if a else 0.0,
                         "predicted": p, "annotated": a, "confused": self.confused[name]}
        return out


@dataclass
class LineScore:
    tolerance_px: float
    per_class: dict[str, Score] = field(default_factory=lambda: defaultdict(Score))

    def add(self, predicted: dict[str, np.ndarray], truth: dict[str, np.ndarray], shape: tuple[int, int]) -> None:
        for name in set(predicted) | set(truth):
            pred = rasterize([predicted[name]], shape) if name in predicted else np.zeros(shape, np.uint8)
            true = rasterize([truth[name]], shape) if name in truth else np.zeros(shape, np.uint8)
            s = Score(frames=1)
            s.predicted = int(np.count_nonzero(pred))
            s.annotated = int(np.count_nonzero(true))
            if s.predicted and s.annotated:
                s.predicted_matched = int(np.count_nonzero(distance_to(true)[pred > 0] <= self.tolerance_px))
                s.annotated_matched = int(np.count_nonzero(distance_to(pred)[true > 0] <= self.tolerance_px))
            self.per_class[name] += s

    def total(self, kinds: tuple[str, ...] = ("straight", "curve", "goal_frame")) -> Score:
        out = Score()
        for name, s in self.per_class.items():
            if LINE_BY_ID[name].kind in kinds:
                out += s
        return out


def _project_class(h: np.ndarray, class_id: str, dims: PitchDimensions) -> np.ndarray | None:
    points = line_pitch_points(LINE_BY_ID[class_id], dims)
    if points is None:
        return None
    # Sample densely so the projected polyline follows the projective curve.
    dense = []
    for a, b in zip(points[:-1], points[1:]):
        a, b = np.asarray(a, float), np.asarray(b, float)
        steps = max(1, int(np.ceil(np.hypot(*(b - a)) / 0.25)))
        dense += [a + (b - a) * t for t in np.linspace(0, 1, steps + 1)]
    dense = np.array(dense)
    front = hg.depths(h, dense) > 1e-6
    if front.sum() < 2:
        return None
    return hg.apply(h, dense[front])


@dataclass
class CalibrationScore:
    tolerances_px: tuple[float, ...] = (5.0, 10.0, 20.0)
    frames: int = 0
    fitted: int = 0
    #: Per tolerance: correct (frame, class) pairs and frames with every class correct.
    correct_lines: dict[float, int] = field(default_factory=lambda: defaultdict(int))
    perfect_frames: dict[float, int] = field(default_factory=lambda: defaultdict(int))
    lines: int = 0
    lines_in_fitted: int = 0
    keypoint_errors_px: list[float] = field(default_factory=list)

    def add(self, h_pitch_to_image: np.ndarray | None, truth: SemanticLabels,
            dims: PitchDimensions = DEFAULT_PITCH) -> None:
        self.frames += 1
        ground = {k: v for k, v in truth.lines.items() if LINE_BY_ID[k].kind != "goal_frame"}
        self.lines += len(ground)
        if h_pitch_to_image is None:
            return
        self.fitted += 1
        self.lines_in_fitted += len(ground)
        worst = []
        for name, pts in ground.items():
            projected = _project_class(h_pitch_to_image, name, dims)
            worst.append(np.inf if projected is None else max(distance_to_polyline(projected, p) for p in pts))
        for t in self.tolerances_px:
            ok = [w <= t for w in worst]
            self.correct_lines[t] += sum(ok)
            self.perfect_frames[t] += all(ok)
        for name, p in truth.keypoints.items():
            q = hg.apply(h_pitch_to_image, np.array([keypoint_pitch_position(name, dims)]))[0]
            self.keypoint_errors_px.append(float(np.hypot(*(q - p))) if np.all(np.isfinite(q)) else float("inf"))

    def summary(self) -> dict[str, float | dict[str, float]]:
        errors = np.array(self.keypoint_errors_px)
        return {
            "frames": self.frames,
            "completeness": self.fitted / self.frames if self.frames else 0.0,
            # Share of annotated markings within t, over all frames (a frame
            # without a fit gets none right) and over fitted frames only.
            "line_accuracy": {f"{t:g}px": self.correct_lines[t] / self.lines if self.lines else 0.0
                              for t in self.tolerances_px},
            "line_accuracy_when_fitted": {f"{t:g}px": self.correct_lines[t] / self.lines_in_fitted
                                          if self.lines_in_fitted else 0.0 for t in self.tolerances_px},
            "frames_all_lines_within": {f"{t:g}px": self.perfect_frames[t] / self.frames if self.frames else 0.0
                                        for t in self.tolerances_px},
            "keypoint_reprojection_median_px": float(np.median(errors)) if len(errors) else float("nan"),
            "keypoint_reprojection_within_5px": float(np.mean(errors <= 5)) if len(errors) else 0.0,
        }

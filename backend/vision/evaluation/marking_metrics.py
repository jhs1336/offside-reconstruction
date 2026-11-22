"""Metrics for pitch-marking detection against annotated line polylines.

All scores are tolerance based: a detected pixel is correct when it lies
within ``tol_px`` of an annotated marking, and an annotated pixel is found
when a detection lies within ``tol_px`` of it. Annotations are only accurate
to a few pixels and run through players that hide the line, so recall
cannot reach 1 and small tolerances understate both scores.

Detections near a goal frame are ignored: posts and crossbars are white and
legitimately look like lines, but they are not ground markings, so they
count neither for nor against a detector.
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass, field
from itertools import combinations

import cv2
import numpy as np

from .soccernet_calibration import AnnotatedFrame, is_circle_class

#: Default tolerance, in pixels at 960x540. SoccerNet's calibration
#: benchmark reports accuracy at 5, 10 and 20 pixels at this size.
DEFAULT_TOL_PX = 5.0
#: Lines meeting at less than this angle do not make a usable junction.
MIN_JUNCTION_ANGLE_DEG = 15.0
#: A line intersection counts as a visible junction only when both
#: annotated polylines reach within this distance of it.
JUNCTION_GAP_PX = 10.0


def rasterize(polylines: Iterable[np.ndarray], shape: tuple[int, int], thickness: int = 1) -> np.ndarray:
    """Draw ``(n, 2)`` pixel polylines into a uint8 mask of ``shape`` (h, w)."""
    mask = np.zeros(shape, dtype=np.uint8)
    for line in polylines:
        if len(line) >= 2:
            # Fixed-point drawing keeps sub-pixel positions.
            pts = np.round(np.asarray(line) * 16).astype(np.int32).reshape(-1, 1, 2)
            cv2.polylines(mask, [pts], False, 255, thickness, cv2.LINE_8, shift=4)
    return mask


def distance_to(mask: np.ndarray) -> np.ndarray:
    """Distance from every pixel to the nearest non-zero pixel of ``mask``."""
    if not mask.any():
        return np.full(mask.shape, np.inf, dtype=np.float32)
    return cv2.distanceTransform(np.where(mask > 0, 0, 255).astype(np.uint8), cv2.DIST_L2, 5)


@dataclass
class Score:
    """Matched and total counts, summed over frames (micro-averaged)."""

    predicted: int = 0
    predicted_matched: int = 0
    annotated: int = 0
    annotated_matched: int = 0
    frames: int = 0

    @property
    def precision(self) -> float:
        return self.predicted_matched / self.predicted if self.predicted else 0.0

    @property
    def recall(self) -> float:
        return self.annotated_matched / self.annotated if self.annotated else 0.0

    @property
    def f1(self) -> float:
        p, r = self.precision, self.recall
        return 2 * p * r / (p + r) if p + r else 0.0

    def __iadd__(self, other: Score) -> Score:
        self.predicted += other.predicted
        self.predicted_matched += other.predicted_matched
        self.annotated += other.annotated
        self.annotated_matched += other.annotated_matched
        self.frames += other.frames
        return self

    def summary(self) -> str:
        return f"P={self.precision:.3f} R={self.recall:.3f} F1={self.f1:.3f}"


@dataclass
class FrameTruth:
    """Distance maps for one annotated frame, built once and reused."""

    shape: tuple[int, int]
    marking_mask: np.ndarray
    to_marking: np.ndarray
    to_goal: np.ndarray
    junctions: np.ndarray = field(default_factory=lambda: np.zeros((0, 2)))

    @classmethod
    def of(cls, frame: AnnotatedFrame) -> FrameTruth:
        shape = (frame.height, frame.width)
        marking_mask = rasterize(frame.markings.values(), shape)
        return cls(
            shape=shape,
            marking_mask=marking_mask,
            to_marking=distance_to(marking_mask),
            to_goal=distance_to(rasterize(frame.goals.values(), shape)),
            junctions=junctions(frame),
        )


def score_mask(pred: np.ndarray, truth: FrameTruth, tol_px: float = DEFAULT_TOL_PX) -> Score:
    """Score a binary mask of detected marking pixels."""
    on = pred > 0
    considered = on & (truth.to_goal > tol_px)
    near_pred = distance_to(on.astype(np.uint8))
    gt = truth.marking_mask > 0
    return Score(
        predicted=int(considered.sum()),
        predicted_matched=int((considered & (truth.to_marking <= tol_px)).sum()),
        annotated=int(gt.sum()),
        annotated_matched=int((gt & (near_pred <= tol_px)).sum()),
        frames=1,
    )


def score_segments(segments: np.ndarray, truth: FrameTruth, tol_px: float = DEFAULT_TOL_PX) -> Score:
    """Score ``(n, 4)`` segments ``x1, y1, x2, y2`` by their drawn pixels."""
    polylines = [np.asarray(s, dtype=np.float64).reshape(2, 2) for s in np.asarray(segments).reshape(-1, 4)]
    return score_mask(rasterize(polylines, truth.shape), truth, tol_px)


def score_points(pred: np.ndarray, truth: FrameTruth, tol_px: float = DEFAULT_TOL_PX) -> Score:
    """Score candidate keypoints against annotated line junctions.

    Points near a goal frame are ignored, as for pixels.
    """
    pred = np.asarray(pred, dtype=np.float64).reshape(-1, 2)
    gt = truth.junctions
    h, w = truth.shape
    if len(pred):
        cols = np.clip(np.round(pred[:, 0]).astype(int), 0, w - 1)
        rows = np.clip(np.round(pred[:, 1]).astype(int), 0, h - 1)
        pred = pred[truth.to_goal[rows, cols] > tol_px]
    if len(pred) and len(gt):
        d = np.linalg.norm(pred[:, None, :] - gt[None, :, :], axis=2)
        pred_ok, gt_ok = int((d.min(axis=1) <= tol_px).sum()), int((d.min(axis=0) <= tol_px).sum())
    else:
        pred_ok = gt_ok = 0
    return Score(len(pred), pred_ok, len(gt), gt_ok, 1)


def _fit_line(points: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Least-squares line through points: (centroid, unit direction)."""
    centre = points.mean(axis=0)
    _, _, vt = np.linalg.svd(points - centre)
    return centre, vt[0]


def _distance_to_polyline(p: np.ndarray, line: np.ndarray) -> float:
    a, b = line[:-1], line[1:]
    ab = b - a
    t = np.clip(np.einsum("ij,ij->i", p - a, ab) / np.maximum(np.einsum("ij,ij->i", ab, ab), 1e-12), 0, 1)
    return float(np.min(np.linalg.norm(a + t[:, None] * ab - p, axis=1)))


def junctions(frame: AnnotatedFrame) -> np.ndarray:
    """Visible junctions of straight annotated markings, in pixels.

    Each straight polyline is fitted with a line. A pair of lines gives a
    junction when they cross at a usable angle, inside the image, and both
    annotated polylines actually reach the crossing point. Circles are left
    out: their coarse polylines do not give a reliable crossing.
    """
    lines = {k: v for k, v in frame.markings.items() if not is_circle_class(k) and len(v) >= 2}
    fitted = {k: _fit_line(v) for k, v in lines.items()}
    min_sin = np.sin(np.radians(MIN_JUNCTION_ANGLE_DEG))
    out = []
    for a, b in combinations(sorted(lines), 2):
        (pa, da), (pb, db) = fitted[a], fitted[b]
        cross = da[0] * db[1] - da[1] * db[0]
        if abs(cross) < min_sin:
            continue
        t = ((pb - pa)[0] * db[1] - (pb - pa)[1] * db[0]) / cross
        p = pa + t * da
        if not (0 <= p[0] < frame.width and 0 <= p[1] < frame.height):
            continue
        if max(_distance_to_polyline(p, lines[a]), _distance_to_polyline(p, lines[b])) <= JUNCTION_GAP_PX:
            out.append(p)
    return np.array(out, dtype=np.float64).reshape(-1, 2)

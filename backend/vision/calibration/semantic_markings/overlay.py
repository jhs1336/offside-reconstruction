"""Debug drawing of semantic detections, optionally with a fitted template."""

from __future__ import annotations

import colorsys

import cv2
import numpy as np

from ..models import CalibrationFit
from .classes import LINE_IDS
from .models import SemanticDetection


def _colour(index: int) -> tuple[int, int, int]:
    """Well-separated BGR colours by golden-ratio hue steps."""
    r, g, b = colorsys.hsv_to_rgb((index * 0.61803) % 1.0, 0.85, 1.0)
    return int(b * 255), int(g * 255), int(r * 255)


_LINE_COLOURS = {name: _colour(i) for i, name in enumerate(LINE_IDS)}


def _short(name: str) -> str:
    return (name.replace("penalty_area", "PA").replace("goal_area", "GA").replace("goal_line", "GL")
            .replace("touchline", "TL").replace("penalty_arc", "arc").replace("_", " "))


def _pts(points) -> np.ndarray:
    return np.round(np.asarray(points, dtype=np.float64) * 16).astype(np.int32).reshape(-1, 1, 2)


def draw_detection(bgr: np.ndarray, detection: SemanticDetection, fit: CalibrationFit | None = None,
                   dim: float = 0.6) -> np.ndarray:
    """The frame, dimmed, with named lines, keypoints and (if given) the
    template projected through the fitted homography in white."""
    out = (bgr.astype(np.float32) * dim).astype(np.uint8)
    scale = max(1, round(bgr.shape[1] / 960))
    if fit is not None and fit.status == "ok":
        for marking in fit.projected_markings:
            for line in marking.polylines:
                cv2.polylines(out, [_pts(line)], False, (255, 255, 255), scale, cv2.LINE_AA, shift=4)
    for line in detection.lines:
        colour = _LINE_COLOURS[line.class_id]
        cv2.polylines(out, [_pts(line.points)], False, colour, 2 * scale, cv2.LINE_AA, shift=4)
        mid = np.asarray(line.points[len(line.points) // 2], dtype=float)
        cv2.putText(out, _short(line.class_id), (int(mid[0]) + 4, int(mid[1]) - 4), cv2.FONT_HERSHEY_SIMPLEX,
                    0.4 * scale, colour, scale, cv2.LINE_AA)
    for k in detection.keypoints:
        centre = (int(round(k.u)), int(round(k.v)))
        cv2.circle(out, centre, 4 * scale, (0, 0, 0), -1, cv2.LINE_AA)
        cv2.circle(out, centre, 3 * scale, (0, 255, 255), -1, cv2.LINE_AA)
        cv2.putText(out, _short(k.landmark_id), (centre[0] + 5, centre[1] + 12), cv2.FONT_HERSHEY_SIMPLEX,
                    0.38 * scale, (0, 255, 255), scale, cv2.LINE_AA)
    return out


def draw_heatmaps(probs: np.ndarray, n_lines: int, size: tuple[int, int]) -> np.ndarray:
    """Line heatmaps in class colours beside the summed keypoint heatmaps."""
    h, w = probs.shape[1:]
    lines = np.zeros((h, w, 3), np.float32)
    for c, name in enumerate(LINE_IDS[:n_lines]):
        lines = np.maximum(lines, probs[c][..., None] * np.array(_LINE_COLOURS[name], np.float32))
    points = np.clip(probs[n_lines:].max(axis=0), 0, 1)[..., None] * np.array([0, 255, 255], np.float32)
    panel = np.concatenate([lines, points], axis=1).astype(np.uint8)
    return cv2.resize(panel, (2 * size[0], size[1]), interpolation=cv2.INTER_NEAREST)

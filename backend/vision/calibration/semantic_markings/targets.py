"""Training targets: one heatmap per line class and per keypoint class.

A line class's heatmap is ``exp(-d^2 / 2 sigma^2)`` of the distance ``d``
from each pixel centre to the annotated polyline, and a keypoint's is a
Gaussian round the point. Distances are computed exactly rather than from a
rasterised line, so targets keep sub-pixel positions, which matter at the
network's reduced output resolution. Values beyond ``3 sigma`` are zero.
"""

from __future__ import annotations

import numpy as np

from .classes import KEYPOINT_IDS, LINE_IDS
from .labels import SemanticLabels

_CUTOFF = 3.0


def _segment_distance(px: np.ndarray, py: np.ndarray, a: np.ndarray, b: np.ndarray) -> np.ndarray:
    d = b - a
    length2 = float(d @ d)
    if length2 < 1e-12:
        return np.hypot(px - a[0], py - a[1])
    t = np.clip(((px - a[0]) * d[0] + (py - a[1]) * d[1]) / length2, 0.0, 1.0)
    return np.hypot(px - (a[0] + t * d[0]), py - (a[1] + t * d[1]))


def draw_polyline(heat: np.ndarray, points: np.ndarray, sigma: float) -> None:
    """Max-blend the distance heatmap of ``points`` into ``heat`` (h, w)."""
    h, w = heat.shape
    reach = _CUTOFF * sigma
    for a, b in zip(points[:-1], points[1:]):
        x0 = int(np.floor(max(min(a[0], b[0]) - reach, 0)))
        x1 = int(np.ceil(min(max(a[0], b[0]) + reach, w)))
        y0 = int(np.floor(max(min(a[1], b[1]) - reach, 0)))
        y1 = int(np.ceil(min(max(a[1], b[1]) + reach, h)))
        if x1 <= x0 or y1 <= y0:
            continue
        px, py = np.meshgrid(np.arange(x0, x1) + 0.5, np.arange(y0, y1) + 0.5)
        d = _segment_distance(px, py, a, b)
        value = np.where(d <= reach, np.exp(-(d**2) / (2 * sigma**2)), 0.0)
        np.maximum(heat[y0:y1, x0:x1], value, out=heat[y0:y1, x0:x1])


def draw_point(heat: np.ndarray, point: np.ndarray, sigma: float) -> None:
    h, w = heat.shape
    reach = _CUTOFF * sigma
    x0, x1 = int(np.floor(max(point[0] - reach, 0))), int(np.ceil(min(point[0] + reach, w)))
    y0, y1 = int(np.floor(max(point[1] - reach, 0))), int(np.ceil(min(point[1] + reach, h)))
    if x1 <= x0 or y1 <= y0:
        return
    px, py = np.meshgrid(np.arange(x0, x1) + 0.5, np.arange(y0, y1) + 0.5)
    d2 = (px - point[0]) ** 2 + (py - point[1]) ** 2
    value = np.where(d2 <= reach**2, np.exp(-d2 / (2 * sigma**2)), 0.0)
    np.maximum(heat[y0:y1, x0:x1], value, out=heat[y0:y1, x0:x1])


def render(labels: SemanticLabels, width: int, height: int, line_sigma: float, point_sigma: float) -> np.ndarray:
    """``(lines + keypoints, height, width)`` float32 heatmaps. ``labels``
    must already be in output-pixel coordinates."""
    out = np.zeros((len(LINE_IDS) + len(KEYPOINT_IDS), height, width), dtype=np.float32)
    for c, name in enumerate(LINE_IDS):
        if name in labels.lines:
            draw_polyline(out[c], labels.lines[name], line_sigma)
    for c, name in enumerate(KEYPOINT_IDS):
        if name in labels.keypoints:
            draw_point(out[len(LINE_IDS) + c], labels.keypoints[name], point_sigma)
    return out

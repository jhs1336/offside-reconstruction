"""Classical line pixels named by the learned heatmaps.

The classical detector's sub-pixel centreline points (after texture
suppression) are where painted lines are; the semantic network's line
heatmaps say which marking is where. Each centreline point is given the
heatmap values of every line class at its position, so the fit can use the
classical positions, which are far more precise than the network's stride-3
heatmaps, with the network's names.

Points are first merged on a small grid: neighbouring centreline points on
one line carry nearly the same information, and merging keeps the fit fast
and stops long lines from outweighing everything else.

Coordinates are source-image pixels, continuous, with the frame spanning
``[0, width] x [0, height]`` (the semantic detector's convention).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ..marking_detection.pipeline import Stages
from ..semantic_markings.classes import LINE_IDS

#: Grid cell for merging centreline points, in pixels at 960 px wide.
CELL_PX = 3.0
REFERENCE_WIDTH = 960.0


@dataclass(frozen=True)
class Evidence:
    #: ``(n, 2)`` positions, source pixels.
    points: np.ndarray
    #: ``(n, 2)`` unit normals across the line at each point.
    normals: np.ndarray
    #: ``(n, lines)`` line-class heatmap values at each point, 0..1.
    probs: np.ndarray
    #: ``(n,)`` centreline pixels merged into each point.
    counts: np.ndarray

    def __len__(self) -> int:
        return len(self.points)

    def subset(self, mask: np.ndarray) -> Evidence:
        return Evidence(self.points[mask], self.normals[mask], self.probs[mask], self.counts[mask])


def centreline_points(stages: Stages, scale: float) -> tuple[np.ndarray, np.ndarray]:
    """Kept centreline points in source pixels (continuous convention) and
    their doubled-angle orientations ``(cos 2a, sin 2a)``."""
    rows, cols = np.nonzero(stages.kept)
    pts = stages.centreline.points[rows, cols].astype(np.float64)
    orient = stages.centreline.orientation[rows, cols].astype(np.float64)
    # Working pixel centres sit at integer coordinates; in the continuous
    # convention working pixel x covers [x, x + 1), times the scale.
    return (pts + 0.5) * scale, orient


def merge_cells(points: np.ndarray, orient: np.ndarray, cell: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Average points (and doubled-angle orientations) per ``cell``-sized
    grid square. Returns positions, unit normals and counts."""
    if not len(points):
        return np.zeros((0, 2)), np.zeros((0, 2)), np.zeros(0, dtype=np.int64)
    key = np.floor(points / cell).astype(np.int64)
    _, inverse, counts = np.unique(key[:, 0] * 1_000_003 + key[:, 1], return_inverse=True, return_counts=True)
    n = len(counts)
    pos = np.zeros((n, 2))
    ori = np.zeros((n, 2))
    np.add.at(pos, inverse, points)
    np.add.at(ori, inverse, orient)
    pos /= counts[:, None]
    angle = 0.5 * np.arctan2(ori[:, 1], ori[:, 0])
    return pos, np.column_stack([np.cos(angle), np.sin(angle)]), counts


def sample(heat: np.ndarray, scale: tuple[float, float], points: np.ndarray) -> np.ndarray:
    """Bilinear samples ``(n, channels)`` of ``(channels, h, w)`` heatmaps at
    source-pixel ``points``; ``scale`` is source pixels per heatmap pixel."""
    channels, h, w = heat.shape
    if not len(points):
        return np.zeros((0, channels), dtype=np.float32)
    # Heatmap pixel j covers [j, j + 1), so its value sits at j + 0.5.
    x = np.clip(points[:, 0] / scale[0] - 0.5, 0, w - 1)
    y = np.clip(points[:, 1] / scale[1] - 0.5, 0, h - 1)
    x0, y0 = np.minimum(x.astype(int), w - 2), np.minimum(y.astype(int), h - 2)
    fx, fy = (x - x0)[:, None], (y - y0)[:, None]
    flat = heat.reshape(channels, -1)

    def at(yy: np.ndarray, xx: np.ndarray) -> np.ndarray:
        return flat[:, yy * w + xx].T.astype(np.float32)

    top = at(y0, x0) * (1 - fx) + at(y0, x0 + 1) * fx
    bottom = at(y0 + 1, x0) * (1 - fx) + at(y0 + 1, x0 + 1) * fx
    return (top * (1 - fy) + bottom * fy).astype(np.float32)


def build(points: np.ndarray, orient: np.ndarray, line_heat: np.ndarray, heat_scale: tuple[float, float],
          image_width: int) -> Evidence:
    """Merged, named evidence from centreline points and the ``(lines, h, w)``
    line heatmaps."""
    if line_heat.shape[0] != len(LINE_IDS):
        raise ValueError(f"Expected {len(LINE_IDS)} line heatmaps, got {line_heat.shape[0]}")
    pos, normals, counts = merge_cells(points, orient, CELL_PX * image_width / REFERENCE_WIDTH)
    return Evidence(pos, normals, sample(line_heat, heat_scale, pos), counts)

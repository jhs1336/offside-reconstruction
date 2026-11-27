"""Costs between predicted tracks and detections, and the assignment.

A cost of 0 is a perfect match and 1 none. ``assign`` solves the
assignment that minimises the total cost, where leaving a track or a
detection unmatched costs half the limit, so no pair costing more than
the limit is ever matched (as ``lap.lapjv`` with ``cost_limit`` does in the
published ByteTrack and BoT-SORT code).
"""

from __future__ import annotations

import numpy as np
from scipy.optimize import linear_sum_assignment


def iou(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Pairwise IoU of ``(N, 4)`` and ``(M, 4)`` boxes (``x_min, y_min,
    x_max, y_max``)."""
    a = np.asarray(a, np.float64).reshape(-1, 4)
    b = np.asarray(b, np.float64).reshape(-1, 4)
    if not len(a) or not len(b):
        return np.zeros((len(a), len(b)))
    x0 = np.maximum(a[:, None, 0], b[None, :, 0])
    y0 = np.maximum(a[:, None, 1], b[None, :, 1])
    x1 = np.minimum(a[:, None, 2], b[None, :, 2])
    y1 = np.minimum(a[:, None, 3], b[None, :, 3])
    inter = np.clip(x1 - x0, 0, None) * np.clip(y1 - y0, 0, None)
    area_a = (a[:, 2] - a[:, 0]) * (a[:, 3] - a[:, 1])
    area_b = (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])
    union = area_a[:, None] + area_b[None, :] - inter
    return np.where(union > 0, inter / np.maximum(union, 1e-12), 0.0)


def iou_cost(tracks: np.ndarray, detections: np.ndarray) -> np.ndarray:
    return 1.0 - iou(tracks, detections)


def fuse_score(cost: np.ndarray, scores: np.ndarray) -> np.ndarray:
    """ByteTrack's score fusion: the IoU similarity times each detection's
    score, so a confident detection wins over an unsure one that overlaps
    the prediction as well."""
    if cost.size == 0:
        return cost
    return 1.0 - (1.0 - cost) * np.asarray(scores, np.float64)[None, :]


def appearance_cost(track_features: np.ndarray, track_valid: np.ndarray, features: np.ndarray,
                    valid: np.ndarray) -> np.ndarray:
    """Kit distance (``detection.kit``: weighted Hellinger, 0 to 1) between
    each track's smoothed kit and each detection's; 1 where either has none."""
    t = np.asarray(track_features, np.float64)
    d = np.asarray(features, np.float64)
    if not len(t) or not len(d):
        return np.ones((len(t), len(d)))
    cost = np.sqrt(np.clip(((t[:, None, :] - d[None, :, :]) ** 2).sum(-1), 0, None)) / np.sqrt(2)
    cost = np.clip(cost, 0.0, 1.0)
    cost[~np.asarray(track_valid, bool), :] = 1.0
    cost[:, ~np.asarray(valid, bool)] = 1.0
    return cost


def assign(cost: np.ndarray, limit: float) -> tuple[list[tuple[int, int]], list[int], list[int]]:
    """Minimum-cost matching with no pair above ``limit``: the matched
    ``(row, column)`` pairs, the unmatched rows and the unmatched columns."""
    rows, cols = cost.shape
    if rows == 0 or cols == 0:
        return [], list(range(rows)), list(range(cols))
    # Square problem with a dummy partner for every row and column: being
    # left unmatched costs limit / 2 on each side.
    big = limit + 1.0 + float(np.nanmax(cost, initial=0.0))
    full = np.full((rows + cols, rows + cols), big)
    full[:rows, :cols] = np.where(cost <= limit, cost, big)
    full[:rows, cols:] = np.where(np.eye(rows, dtype=bool), limit / 2, big)
    full[rows:, :cols] = np.where(np.eye(cols, dtype=bool), limit / 2, big)
    full[rows:, cols:] = 0.0
    r, c = linear_sum_assignment(full)
    matches = [(int(i), int(j)) for i, j in zip(r, c) if i < rows and j < cols and cost[i, j] <= limit]
    matched_rows = {i for i, _ in matches}
    matched_cols = {j for _, j in matches}
    return (matches, [i for i in range(rows) if i not in matched_rows],
            [j for j in range(cols) if j not in matched_cols])

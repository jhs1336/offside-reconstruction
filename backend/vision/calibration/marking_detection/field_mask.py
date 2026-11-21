"""Playing-field mask from grass colour.

Pitch markings lie on the grass, so restricting the search to the grass
removes most of the crowd, advertising and broadcast graphics. The mask is
the large grass regions with their holes (players, the markings themselves)
filled. A convex hull was tried and kept slightly more of the markings, but
it also swept in crowd and boards beside the field, which cost more
precision than it gained.
"""

from __future__ import annotations

import cv2
import numpy as np

from .models import DetectionSettings


def _ellipse(size: int) -> np.ndarray:
    size = max(3, size | 1)
    return cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (size, size))


def grass_mask(bgr: np.ndarray, s: DetectionSettings) -> np.ndarray:
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    lo = (s.grass_hue[0], s.grass_min_saturation, s.grass_min_value)
    hi = (s.grass_hue[1], 255, 255)
    return cv2.inRange(hsv, lo, hi) > 0


def _fill_holes(mask: np.ndarray) -> np.ndarray:
    """Fill background regions that do not touch the frame border."""
    background = (~mask).astype(np.uint8)
    _, labels = cv2.connectedComponents(background, connectivity=4)
    border = np.unique(np.concatenate([labels[0], labels[-1], labels[:, 0], labels[:, -1]]))
    return mask | ((background > 0) & ~np.isin(labels, border))


def field_mask(bgr: np.ndarray, s: DetectionSettings) -> tuple[np.ndarray, bool]:
    """Boolean field mask, and whether the whole frame was used instead."""
    height, width = bgr.shape[:2]
    grass = grass_mask(bgr, s).astype(np.uint8)
    grass = cv2.morphologyEx(grass, cv2.MORPH_OPEN, _ellipse(5))
    # Close across the markings so a line from edge to edge does not cut
    # the grass into separate regions.
    grass = cv2.morphologyEx(grass, cv2.MORPH_CLOSE, _ellipse(int(0.02 * width)))
    count, labels, stats, _ = cv2.connectedComponentsWithStats(grass, connectivity=8)
    if count > 1:
        areas = stats[1:, cv2.CC_STAT_AREA]
        keep = 1 + np.flatnonzero(areas >= s.field_keep_fraction * areas.max())
        mask = _fill_holes(np.isin(labels, keep))
        if s.field_dilate_fraction > 0:
            grow = _ellipse(int(s.field_dilate_fraction * width))
            mask = cv2.dilate(mask.astype(np.uint8), grow) > 0
        if mask.mean() >= s.field_min_fraction:
            return mask, False
    return np.ones((height, width), dtype=bool), True

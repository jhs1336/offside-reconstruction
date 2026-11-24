"""Find the broadcast's on-screen graphics, which do not move with the camera.

The score and clock box, the channel's name and the competition's logo sit
still on the screen while the camera pans. Their corners are strong
features, so a feature tracker follows them happily, and a robust fit of
the camera's motion can lock onto them: on the sample broadcast, frames
mid-pan came out as "no motion", and a cut between two shots still found
35 features that agreed (all on the graphics).

Graphics are what stays sharp and still while the rest of the picture
changes. Over frames sampled across the clip, a pixel of a graphic has
almost the same value every time (a small temporal spread), and the
average picture keeps its edges there; elsewhere the camera's motion and
the cuts blur the average. :func:`graphics_mask` marks compact regions
that are both still and sharp in the average, and boxes them in. When the
picture barely changes over the clip (a still camera and no cut), graphics
cannot be told apart from the scene, but then they do no harm, and no
mask is returned.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import cv2
import numpy as np


@dataclass(frozen=True)
class GraphicsSettings:
    #: Frames sampled across the clip.
    samples: int = 40
    min_samples: int = 8
    #: The picture must change by at least this much (median temporal
    #: standard deviation, grey levels) for graphics to be told apart.
    scene_change: float = 5.0
    #: A pixel is still when its temporal spread is below this (grey levels),
    #: or below this share of the scene's.
    still: float = 4.0
    still_share: float = 0.2
    #: ... and sharp when the average picture's gradient there exceeds this.
    sharp: float = 12.0
    #: Regions larger than this share of the frame are scenery, not
    #: graphics; at most this share of the frame is masked in all.
    max_region: float = 0.06
    max_total: float = 0.2
    #: Margin added around each region (share of the frame width).
    margin: float = 0.01


def graphics_mask(smalls: Sequence[np.ndarray], shape: tuple[int, int],
                  settings: GraphicsSettings = GraphicsSettings()) -> np.ndarray | None:
    """``(h, w)`` bool mask of graphics, at ``shape``, from small grey frames
    sampled across the clip; ``None`` when nothing can be told apart."""
    if len(smalls) < settings.min_samples:
        return None
    stack = np.stack([s.astype(np.float32) for s in smalls])
    spread = stack.std(axis=0)
    scene = float(np.median(spread))
    if scene < settings.scene_change:
        return None
    mean = stack.mean(axis=0)
    gx = cv2.Sobel(mean, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(mean, cv2.CV_32F, 0, 1, ksize=3)
    sharp = np.hypot(gx, gy) / 4.0 > settings.sharp
    still = spread < max(settings.still, settings.still_share * scene)
    candidate = (still & sharp).astype(np.uint8)
    h, w = candidate.shape
    k = max(3, int(round(w * 0.02)) | 1)
    grown = cv2.morphologyEx(candidate, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_RECT, (k, k)))
    count, labels, stats, _ = cv2.connectedComponentsWithStats(grown, connectivity=8)
    out = np.zeros((h, w), dtype=np.uint8)
    margin = max(1, int(round(settings.margin * w)))
    area_limit = settings.max_region * h * w
    for i in range(1, count):
        x, y, bw, bh, _area = stats[i]
        if bw * bh > area_limit:
            continue
        # A graphic has several sharp, still pixels, not a stray one.
        if int(candidate[labels == i].sum()) < max(4, 0.0005 * h * w):
            continue
        out[max(0, y - margin):min(h, y + bh + margin), max(0, x - margin):min(w, x + bw + margin)] = 1
    if not out.any() or out.mean() > settings.max_total:
        return None
    return cv2.resize(out, (shape[1], shape[0]), interpolation=cv2.INTER_NEAREST).astype(bool)

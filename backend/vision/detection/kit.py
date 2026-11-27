"""Kit colour: a colour descriptor of each person's shirt and shorts.

Who is a referee is a question about the frame, not about one person: the
referee wears the one kit that neither team wears, whatever its colour.
These descriptors let role resolution (``roles``) compare each person's kit
with everyone else's in the frame.

For each person box:

- the **shirt** is the box's rows from 15% to 50% of its height, the
  **shorts** from 50% to 72%, each over the middle 60% of its width;
- **grass** pixels are left out: those within 10 hue steps (of OpenCV's
  180) of the frame's grass hue, with saturation above 50 and value above
  30. The grass hue is the peak of the hue histogram of the saturated
  pixels in the lower 60% of the frame;
- each region's remaining pixels make a **histogram**: 12 hues for
  coloured pixels (saturation at least 50 and value at least 50), and 4
  value levels (black to white) for the rest. Coloured pixels are binned
  by hue only, so the same shirt in sunshine and in shadow stays one kit;
- the **descriptor** is the square roots of the two histograms, weighted
  0.65 (shirt) and 0.35 (shorts), so the Euclidean distance between two
  descriptors divided by sqrt 2 is the weighted Hellinger distance between
  the kits: 0 for identical colour distributions, 1 for disjoint ones.

These choices were compared on SoccerNet GSR ``train`` annotations (not
the splits used to measure the detector): same-team pairs of players
against cross-team pairs give an AUC of 0.97, and the distance to the
third most similar kit in the frame tells referees from players with an
AUC of 0.95. See docs/experiments/player-detection.md.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import cv2
import numpy as np


@dataclass(frozen=True)
class KitSettings:
    #: (top, bottom) of each region as fractions of the box height, and the
    #: region's weight in the distance.
    regions: tuple[tuple[float, float, float], ...] = ((0.15, 0.50, 0.65), (0.50, 0.72, 0.35))
    #: Horizontal extent of the regions as fractions of the box width.
    columns: tuple[float, float] = (0.2, 0.8)
    hue_bins: int = 12
    achromatic_bins: int = 4
    #: A pixel is coloured when its saturation and value reach these.
    min_saturation: int = 50
    min_value: int = 50
    grass_hue_tolerance: int = 10
    grass_min_saturation: int = 50
    grass_min_value: int = 30
    #: Fewer pixels than this left in a region: no descriptor.
    min_pixels: int = 4


DEFAULT_KIT = KitSettings()


def grass_hue(hsv: np.ndarray) -> int:
    """OpenCV hue (0-179) of the pitch: the peak of the (circularly
    smoothed) hue histogram of the saturated pixels in the lower 60% of
    the frame."""
    height = hsv.shape[0]
    lower = hsv[int(height * 0.4):].reshape(-1, 3)
    saturated = (lower[:, 1] > 60) & (lower[:, 2] > 40)
    hist = np.bincount(lower[saturated, 0].astype(np.int64), minlength=180)[:180].astype(np.float64)
    if hist.sum() == 0:
        return 45  # a typical grass green
    padded = np.concatenate([hist[-5:], hist, hist[:5]])
    smooth = np.convolve(padded, np.ones(11) / 11, mode="valid")
    return int(np.argmax(smooth))


def descriptor_size(settings: KitSettings = DEFAULT_KIT) -> int:
    return len(settings.regions) * (settings.hue_bins + settings.achromatic_bins)


def describe(image_rgb: np.ndarray, boxes: Sequence[Sequence[float]],
             settings: KitSettings = DEFAULT_KIT) -> tuple[np.ndarray, np.ndarray]:
    """Kit descriptors of ``boxes`` (``x_min, y_min, x_max, y_max`` in the
    image's pixels): ``(N, D)`` descriptors and an ``(N,)`` mask of the
    boxes that have one (a box too small or all grass has none; its row
    is zeros)."""
    hsv = cv2.cvtColor(np.ascontiguousarray(image_rgb), cv2.COLOR_RGB2HSV)
    hue = grass_hue(hsv)
    size = descriptor_size(settings)
    out = np.zeros((len(boxes), size), np.float32)
    valid = np.zeros(len(boxes), bool)
    for i, box in enumerate(boxes):
        parts = []
        for top, bottom, weight in settings.regions:
            patch = _patch(hsv, box, top, bottom, settings.columns)
            hist = None if patch is None else _histogram(patch, hue, settings)
            if hist is None:
                break
            parts.append(np.sqrt(hist * weight))
        else:
            out[i] = np.concatenate(parts)
            valid[i] = True
    return out, valid


def region_slices(settings: KitSettings = DEFAULT_KIT) -> list[tuple[slice, float]]:
    """Each region's columns in a descriptor, and its weight. Dividing those
    columns by the square root of the weight gives the region's own
    square-root histogram (Hellinger distances within the region)."""
    size = settings.hue_bins + settings.achromatic_bins
    return [(slice(k * size, (k + 1) * size), weight) for k, (_, _, weight) in enumerate(settings.regions)]


def distance_to(descriptors: np.ndarray, centre: np.ndarray, valid: np.ndarray | None = None) -> np.ndarray:
    """Distance of each descriptor to one point (e.g. a group's mean kit),
    on the same scale as ``distances``; ``nan`` where there is no descriptor."""
    x = np.asarray(descriptors, np.float64)
    d = np.clip(np.sqrt(((x - np.asarray(centre, np.float64)) ** 2).sum(-1)) / np.sqrt(2), 0.0, 1.0)
    if valid is not None:
        d = np.where(np.asarray(valid, bool), d, np.nan)
    return d


def distances(descriptors: np.ndarray, valid: np.ndarray | None = None) -> np.ndarray:
    """Pairwise kit distances (weighted Hellinger, 0 to 1), ``(N, N)``;
    ``nan`` where either box has no descriptor."""
    x = np.asarray(descriptors, np.float64)
    d = np.sqrt(np.clip(((x[:, None, :] - x[None, :, :]) ** 2).sum(-1), 0, None)) / np.sqrt(2)
    d = np.clip(d, 0.0, 1.0)
    if valid is not None:
        bad = ~np.asarray(valid, bool)
        d[bad, :] = np.nan
        d[:, bad] = np.nan
    return d


def _patch(hsv: np.ndarray, box: Sequence[float], top: float, bottom: float,
           columns: tuple[float, float]) -> np.ndarray | None:
    height, width = hsv.shape[:2]
    x0, y0, x1, y1 = (float(v) for v in box)
    bw, bh = x1 - x0, y1 - y0
    xa = max(int(round(x0 + columns[0] * bw)), 0)
    xb = min(int(round(x0 + columns[1] * bw)), width)
    ya = max(int(round(y0 + top * bh)), 0)
    yb = min(int(round(y0 + bottom * bh)), height)
    if xb - xa < 2 or yb - ya < 2:
        return None
    return hsv[ya:yb, xa:xb].reshape(-1, 3)


def _histogram(pixels: np.ndarray, grass: int, s: KitSettings) -> np.ndarray | None:
    h = pixels[:, 0].astype(np.int64)
    sat = pixels[:, 1]
    val = pixels[:, 2]
    dh = np.abs(h - grass)
    dh = np.minimum(dh, 180 - dh)
    keep = ~((dh < s.grass_hue_tolerance) & (sat > s.grass_min_saturation) & (val > s.grass_min_value))
    if int(keep.sum()) < s.min_pixels:
        return None
    h, sat, val = h[keep], sat[keep], val[keep]
    out = np.zeros(s.hue_bins + s.achromatic_bins, np.float64)
    coloured = (sat >= s.min_saturation) & (val >= s.min_value)
    width = 180 / s.hue_bins
    hue_bin = ((h[coloured] + width / 2) // width).astype(np.int64) % s.hue_bins
    np.add.at(out, hue_bin, 1)
    grey = np.clip((val[~coloured].astype(np.int64) * s.achromatic_bins) // 256, 0, s.achromatic_bins - 1)
    np.add.at(out, s.hue_bins + grey, 1)
    return out / out.sum()

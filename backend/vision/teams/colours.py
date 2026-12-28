"""Clothing colour of each person: a colour histogram of their shirt and shorts.

For each person box:

- the **clothing region** is the shirt (rows 15% to 50% of the box height)
  and the shorts (50% to 72%), over the middle 60% of the box width. With a
  segmentation mask of the person, only the mask's pixels count, over the
  whole width, so the background between arm and body is left out too;
- **grass** pixels are left out. The grass colour is measured in each
  frame: the grass hue is the peak of the hue histogram of the saturated
  pixels in the lower 60% of the frame (``detection.kit.grass_hue``), and
  the pixels there within ``grass_hue_tolerance`` of it give the grass's
  range of hue, saturation and value (their 2.5th to 97.5th percentiles,
  with a little slack). A pixel in all three ranges is grass. Hue alone is
  not enough: a team in green (GSR match 4) wears the grass's hue, only
  less saturated, and ``grass="hue"`` (the kit check's rule) removes
  their shirts;
- each region's remaining pixels make a **histogram**, in one of three
  colour spaces (``ColourSettings.space``):

  - ``hue`` (the default): 12 hues for coloured pixels (saturation and
    value at least 50) and 4 brightness levels for the rest. Brightness is
    ignored for coloured pixels, so a shirt in sunshine and in shadow is
    one colour;
  - ``hue_value``: the same, with each hue split into dark and light
    (value below or above 150), which would tell navy from sky blue, but
    also splits a kit half in shade (GSR match 3) into two;
  - ``rgb``: 4 levels per channel, 64 colours;

- the **feature** is the square roots of the region histograms, weighted
  0.65 (shirt) and 0.35 (shorts), so the Euclidean distance between two
  features divided by sqrt 2 is the weighted Hellinger distance between
  the two clothing colour distributions (0: the same, 1: disjoint).

Each person also gets a **swatch**: the mean RGB colour of their shirt's
pixels in its most common histogram bin, for showing the team's colour.

The colour spaces, regions and grass removal were compared on SoccerNet GSR
(``evaluation teams``); see docs/experiments/team-classification.md.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Literal

import cv2
import numpy as np

from ..detection.kit import grass_hue

ColourSpace = Literal["hue", "hue_value", "rgb"]
GrassRule = Literal["range", "hue", "none"]
#: OpenCV hues a pitch can have (yellow-green to blue-green); a frame whose
#: most common saturated hue is outside them shows no grass.
GREEN_HUES = (25, 95)


@dataclass(frozen=True)
class ColourSettings:
    #: (top, bottom) of each region as fractions of the box height, and its
    #: weight in the distance.
    regions: tuple[tuple[float, float, float], ...] = ((0.15, 0.50, 0.65), (0.50, 0.72, 0.35))
    #: Horizontal extent of the regions as fractions of the box width, without
    #: a mask, and with one.
    columns: tuple[float, float] = (0.2, 0.8)
    mask_columns: tuple[float, float] = (0.0, 1.0)
    space: ColourSpace = "hue"
    hue_bins: int = 12
    achromatic_bins: int = 4
    rgb_levels: int = 4
    #: A pixel is coloured when its saturation and value reach these.
    min_saturation: int = 50
    min_value: int = 50
    #: ``hue_value``: a coloured pixel is light from this value up.
    light_value: int = 150
    #: How grass is left out: ``range`` (hue, saturation and value ranges
    #: measured in the frame), ``hue`` (near the grass hue and saturated,
    #: as the kit check does) or ``none``.
    grass: GrassRule = "range"
    grass_hue_tolerance: int = 10
    grass_min_saturation: int = 50
    grass_min_value: int = 30
    #: ``range``: percentiles of the grass pixels kept as its range, and
    #: the slack added to each end (hue, saturation, value).
    grass_percentile: float = 2.5
    grass_slack: tuple[int, int, int] = (2, 10, 10)
    #: Fewer pixels than this left in a region: no feature.
    min_pixels: int = 8
    #: With a mask, fewer mask pixels than this in a region: use the box
    #: region without the mask (a mask that misses the body).
    min_mask_pixels: int = 30


DEFAULT_COLOURS = ColourSettings()


def bins(settings: ColourSettings = DEFAULT_COLOURS) -> int:
    """Histogram bins per region."""
    if settings.space == "rgb":
        return settings.rgb_levels ** 3
    hues = settings.hue_bins * (2 if settings.space == "hue_value" else 1)
    return hues + settings.achromatic_bins


def feature_size(settings: ColourSettings = DEFAULT_COLOURS) -> int:
    return len(settings.regions) * bins(settings)


@dataclass(frozen=True)
class GrassColour:
    """The frame's grass colour: the peak hue (OpenCV, 0-179), the hue range
    as signed steps from it, and the saturation and value ranges."""

    hue: int
    hue_range: tuple[int, int]
    saturation: tuple[int, int]
    value: tuple[int, int]


def grass_colour(hsv: np.ndarray, settings: ColourSettings = DEFAULT_COLOURS) -> GrassColour:
    """The grass colour of a frame (``hsv``: OpenCV HSV image); see the
    module doc. A frame with little grass gets the ``hue`` rule's ranges."""
    s = settings
    hue = grass_hue(hsv)
    if not GREEN_HUES[0] <= hue <= GREEN_HUES[1]:
        return GrassColour(hue, (1, 0), (1, 0), (1, 0))  # no grass in view: nothing is left out
    tol = s.grass_hue_tolerance
    loose = GrassColour(hue, (-tol + 1, tol - 1), (s.grass_min_saturation + 1, 255), (s.grass_min_value + 1, 255))
    if s.grass != "range":
        return loose
    lower = hsv[int(hsv.shape[0] * 0.4)::3, ::3].reshape(-1, 3)
    dh = _hue_offset(lower[:, 0], hue)
    near = (np.abs(dh) < tol) & (lower[:, 1] > s.grass_min_saturation) & (lower[:, 2] > s.grass_min_value)
    if int(near.sum()) < 500:
        return loose
    q = (s.grass_percentile, 100 - s.grass_percentile)
    (h0, h1), (s0, s1), (v0, v1) = (np.percentile(v, q) for v in (dh[near], lower[near, 1], lower[near, 2]))
    hs, ss, vs = s.grass_slack
    return GrassColour(hue, (int(np.floor(h0)) - hs, int(np.ceil(h1)) + hs),
                       (max(0, int(s0) - ss), min(255, int(s1) + ss)), (max(0, int(v0) - vs), min(255, int(v1) + vs)))


def _hue_offset(h: np.ndarray, centre: int) -> np.ndarray:
    """Signed circular difference of OpenCV hues from ``centre``, -90 to 89."""
    return (h.astype(np.int64) - centre + 90) % 180 - 90


@dataclass(frozen=True)
class ClothingColours:
    """Clothing colour features of N people."""

    #: ``(N, D)`` features (zeros where there is none).
    features: np.ndarray
    #: ``(N,)`` whether each person has a feature (a box too small, off the
    #: frame or all grass has none).
    valid: np.ndarray
    #: ``(N, 3)`` swatch colours, RGB 0-255 (zeros where there is none).
    swatches: np.ndarray
    #: ``(N,)`` whether each person's mask was used.
    masked: np.ndarray


def describe(image_rgb: np.ndarray, boxes: Sequence[Sequence[float]],
             masks: Sequence[np.ndarray | None] | None = None,
             settings: ColourSettings = DEFAULT_COLOURS, hsv: np.ndarray | None = None,
             grass: GrassColour | None = None, partly: Sequence[bool] | None = None) -> ClothingColours:
    """Clothing colours of ``boxes`` (``x_min, y_min, x_max, y_max`` in the
    image's pixels). ``masks``, when given, holds one full-frame boolean
    mask (or ``None``) per box. ``hsv`` and ``grass`` (the frame's HSV
    image and grass colour) can be passed when already known. ``partly``: who is
    known to be partly behind someone. Of them only their mask counts, since the
    rest of their box is the other's shirt: without one, or with none of their
    shirt in it, they have no colours. Shorts out of sight say nothing."""
    image_rgb = np.ascontiguousarray(image_rgb)
    if hsv is None:
        hsv = cv2.cvtColor(image_rgb, cv2.COLOR_RGB2HSV)
    if grass is None:
        grass = grass_colour(hsv, settings)
    n = len(boxes)
    out = np.zeros((n, feature_size(settings)), np.float32)
    valid = np.zeros(n, bool)
    swatches = np.zeros((n, 3), np.float32)
    masked = np.zeros(n, bool)
    for i, box in enumerate(boxes):
        mask = masks[i] if masks is not None else None
        parts, swatch, used_mask = _person(image_rgb, hsv, box, mask, grass, settings,
                                           partly is not None and bool(partly[i]))
        if parts is None:
            continue
        out[i] = np.concatenate(parts)
        valid[i] = True
        swatches[i] = swatch
        masked[i] = used_mask
    return ClothingColours(out, valid, swatches, masked)


def hex_colour(rgb: Sequence[float]) -> str:
    r, g, b = (int(np.clip(round(float(v)), 0, 255)) for v in rgb)
    return f"#{r:02x}{g:02x}{b:02x}"


def _person(rgb: np.ndarray, hsv: np.ndarray, box: Sequence[float], mask: np.ndarray | None, grass: GrassColour,
            s: ColourSettings, partly: bool = False) -> tuple[list[np.ndarray] | None, np.ndarray, bool]:
    use_mask = mask is not None
    if partly and not use_mask:
        return None, np.zeros(3), False
    for attempt in (True,) if partly else (True, False) if use_mask else (False,):
        parts, swatch = [], np.zeros(3)
        for k, (top, bottom, weight) in enumerate(s.regions):
            pixels = _region(rgb, hsv, box, top, bottom, s.mask_columns if attempt else s.columns,
                             mask if attempt else None, s)
            hist = None
            if pixels is not None:
                hsv_px, rgb_px = pixels
                hist, keep, top_bin = _histogram(hsv_px, rgb_px, grass, s)
            if hist is None and partly and k > 0:
                parts.append(np.zeros_like(parts[0]))
                continue
            if hist is None:
                break
            if k == 0:
                swatch = rgb_px[keep][top_bin].mean(0)
            parts.append(np.sqrt(hist * weight))
        else:
            return parts, swatch, attempt
    return None, np.zeros(3), False


def _region(rgb: np.ndarray, hsv: np.ndarray, box: Sequence[float], top: float, bottom: float,
            columns: tuple[float, float], mask: np.ndarray | None,
            s: ColourSettings) -> tuple[np.ndarray, np.ndarray] | None:
    height, width = hsv.shape[:2]
    x0, y0, x1, y1 = (float(v) for v in box)
    bw, bh = x1 - x0, y1 - y0
    xa = max(int(round(x0 + columns[0] * bw)), 0)
    xb = min(int(round(x0 + columns[1] * bw)), width)
    ya = max(int(round(y0 + top * bh)), 0)
    yb = min(int(round(y0 + bottom * bh)), height)
    if xb - xa < 2 or yb - ya < 2:
        return None
    hsv_px = hsv[ya:yb, xa:xb].reshape(-1, 3)
    rgb_px = rgb[ya:yb, xa:xb].reshape(-1, 3)
    if mask is not None:
        inside = mask[ya:yb, xa:xb].reshape(-1)
        if int(inside.sum()) < s.min_mask_pixels:
            return None
        hsv_px, rgb_px = hsv_px[inside], rgb_px[inside]
    return hsv_px, rgb_px


def _kept(pixels: np.ndarray, grass: GrassColour, s: ColourSettings) -> np.ndarray:
    """Pixels that are not grass."""
    if s.grass == "none":
        return np.ones(len(pixels), bool)
    dh = _hue_offset(pixels[:, 0], grass.hue)
    sat, val = pixels[:, 1], pixels[:, 2]
    return ~((dh >= grass.hue_range[0]) & (dh <= grass.hue_range[1])
             & (sat >= grass.saturation[0]) & (sat <= grass.saturation[1])
             & (val >= grass.value[0]) & (val <= grass.value[1]))


def _bin_of(pixels: np.ndarray, rgb: np.ndarray, s: ColourSettings) -> np.ndarray:
    if s.space == "rgb":
        q = np.clip(rgb.astype(np.int64) * s.rgb_levels // 256, 0, s.rgb_levels - 1)
        return (q[:, 0] * s.rgb_levels + q[:, 1]) * s.rgb_levels + q[:, 2]
    h = pixels[:, 0].astype(np.int64)
    sat = pixels[:, 1]
    val = pixels[:, 2]
    coloured = (sat >= s.min_saturation) & (val >= s.min_value)
    width = 180 / s.hue_bins
    hue = ((h + width / 2) // width).astype(np.int64) % s.hue_bins
    if s.space == "hue_value":
        hue = hue * 2 + (val >= s.light_value)
    hues = s.hue_bins * (2 if s.space == "hue_value" else 1)
    grey = hues + np.clip(val.astype(np.int64) * s.achromatic_bins // 256, 0, s.achromatic_bins - 1)
    return np.where(coloured, hue, grey)


def _histogram(pixels: np.ndarray, rgb: np.ndarray, grass: GrassColour,
               s: ColourSettings) -> tuple[np.ndarray | None, np.ndarray, np.ndarray]:
    """The region's normalised histogram, the pixels kept (not grass), and
    which of those fall in the histogram's most common bin."""
    keep = _kept(pixels, grass, s)
    if int(keep.sum()) < s.min_pixels:
        return None, keep, np.zeros(0, bool)
    index = _bin_of(pixels[keep], rgb[keep], s)
    out = np.bincount(index, minlength=bins(s)).astype(np.float64)
    return out / out.sum(), keep, index == int(np.argmax(out))

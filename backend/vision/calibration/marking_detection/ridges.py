"""Thin bright lines: ridge strength, hysteresis, sub-pixel centrelines and
texture suppression.

Painted lines are thin stripes brighter than the grass on both sides. A
Hessian ridge measure finds them by local shape rather than by absolute
brightness, so it keeps working across sun/shade boundaries where a global
"white" threshold fails, and it ignores large bright areas whose edges are
steps rather than ridges.

The image channel is ``min(B, G, R)``: high only where all three channels are
high, so white stays bright while green grass and coloured kits go dark.
"""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

from .models import DetectionSettings


def min_channel(bgr: np.ndarray) -> np.ndarray:
    return bgr.min(axis=2)


@dataclass(frozen=True)
class Ridges:
    #: Scale-normalised ridge strength; 0 where there is no bright ridge.
    strength: np.ndarray
    #: First and second derivatives at each pixel's strongest scale:
    #: dx, dy, dxx, dyy, dxy.
    derivatives: tuple[np.ndarray, ...]


def _derivatives(image: np.ndarray, sigma: float) -> tuple[np.ndarray, ...]:
    g = cv2.GaussianBlur(image, (0, 0), sigma)
    # Divide out the Sobel kernels' smoothing gain so these are derivatives.
    dx = cv2.Sobel(g, cv2.CV_32F, 1, 0, ksize=3) / 8
    dy = cv2.Sobel(g, cv2.CV_32F, 0, 1, ksize=3) / 8
    dxx = cv2.Sobel(g, cv2.CV_32F, 2, 0, ksize=3) / 4
    dyy = cv2.Sobel(g, cv2.CV_32F, 0, 2, ksize=3) / 4
    dxy = cv2.Sobel(g, cv2.CV_32F, 1, 1, ksize=3) / 4
    return dx, dy, dxx, dyy, dxy


def _eigen(dxx: np.ndarray, dyy: np.ndarray, dxy: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Hessian eigenvalues, most negative first."""
    mean = (dxx + dyy) * 0.5
    spread = np.sqrt(((dxx - dyy) * 0.5) ** 2 + dxy**2)
    return mean - spread, mean + spread


def ridges(channel: np.ndarray, sigmas: tuple[float, ...]) -> Ridges:
    """Bright-ridge strength, best over ``sigmas``.

    Across a bright line the second derivative is strongly negative and along
    it near zero, so ``-l1 - |l2|`` is large on lines and small on blobs
    (where both are negative) and on edges. ``sigma^2`` makes scales
    comparable, so thin distant lines and wide close ones score alike.
    """
    image = channel.astype(np.float32)
    best = np.zeros(image.shape, np.float32)
    derivs = [np.zeros(image.shape, np.float32) for _ in range(5)]
    for sigma in sigmas:
        d = _derivatives(image, sigma)
        l1, l2 = _eigen(d[2], d[3], d[4])
        strength = (sigma * sigma) * np.maximum(-l1 - np.abs(l2), 0)
        better = strength > best
        best = np.where(better, strength, best)
        derivs = [np.where(better, new, old) for new, old in zip(d, derivs)]
    return Ridges(best, tuple(derivs))


def hysteresis(strength: np.ndarray, low: float, high: float, within: np.ndarray) -> np.ndarray:
    """Pixels above ``low`` that connect to a pixel above ``high``.

    Lets the faint far end of a line survive when its near end is clear.
    """
    weak = ((strength > low) & within).astype(np.uint8)
    count, labels = cv2.connectedComponents(weak, connectivity=8)
    keep = np.zeros(count, dtype=bool)
    keep[np.unique(labels[(strength > high) & within])] = True
    keep[0] = False
    return keep[labels]


@dataclass(frozen=True)
class Centreline:
    #: One-pixel-wide centreline mask.
    mask: np.ndarray
    #: Sub-pixel centre ``(u, v)`` at each mask pixel (zero elsewhere).
    points: np.ndarray
    #: Unit normal across the line as a doubled angle ``(cos 2a, sin 2a)``,
    #: so opposite normals agree (zero off the mask).
    orientation: np.ndarray


def centreline(candidates: np.ndarray, r: Ridges) -> Centreline:
    """Steger-style sub-pixel centreline of the candidate ridge pixels.

    Along the normal ``n`` (eigenvector of the most negative Hessian
    eigenvalue) the intensity profile is locally a parabola whose peak lies
    at ``t = -(n . grad) / l1``. A pixel is on the centreline when that peak
    falls inside it. This thins wide lines to one pixel and gives each a
    sub-pixel position.
    """
    dx, dy, dxx, dyy, dxy = r.derivatives
    rows, cols = np.nonzero(candidates)
    a, b, c = dxx[rows, cols], dxy[rows, cols], dyy[rows, cols]
    l1, _ = _eigen(a, c, b)
    nx, ny = b, l1 - a
    flat = (np.abs(nx) + np.abs(ny)) < 1e-9  # already diagonal with l1 == dxx
    nx, ny = np.where(flat, 1.0, nx), np.where(flat, 0.0, ny)
    norm = np.hypot(nx, ny)
    nx, ny = nx / norm, ny / norm
    slope = nx * dx[rows, cols] + ny * dy[rows, cols]
    with np.errstate(divide="ignore", invalid="ignore"):
        t = -slope / l1
    ox, oy = t * nx, t * ny
    on = (l1 < 0) & (np.abs(ox) <= 0.5) & (np.abs(oy) <= 0.5)
    rows, cols = rows[on], cols[on]

    shape = candidates.shape
    mask = np.zeros(shape, dtype=bool)
    mask[rows, cols] = True
    points = np.zeros((*shape, 2), np.float32)
    points[rows, cols, 0] = cols + ox[on]
    points[rows, cols, 1] = rows + oy[on]
    orientation = np.zeros((*shape, 2), np.float32)
    orientation[rows, cols, 0] = nx[on] ** 2 - ny[on] ** 2
    orientation[rows, cols, 1] = 2 * nx[on] * ny[on]
    return Centreline(mask, points, orientation)


def suppress_texture(line: Centreline, window: int, max_lines: float) -> np.ndarray:
    """Centreline mask without pixels in textured areas.

    A single straight line puts about ``window`` centreline pixels in a
    ``window``-square box, all with one orientation. Crowds, goal nets and
    advertising text put many more there, in many orientations. The
    texture score counts the pixels in the box minus the length of their
    summed orientation vectors, so pixels that agree cancel: one line scores
    about 0 and two crossing lines at most ``2 * window``, while texture
    scores close to its full pixel count. Plain pixel density was also
    tried; it removed line junctions along with the texture.
    """
    on = line.mask.astype(np.float32)
    box = (window, window)
    count = cv2.boxFilter(on, -1, box, normalize=False)
    cos = cv2.boxFilter(line.orientation[..., 0], -1, box, normalize=False)
    sin = cv2.boxFilter(line.orientation[..., 1], -1, box, normalize=False)
    texture = count - np.sqrt(cos * cos + sin * sin)
    return line.mask & (texture <= max_lines * window)


def drop_fragments(mask: np.ndarray, min_span: int) -> np.ndarray:
    """Remove connected pieces whose bounding box spans fewer than ``min_span`` px."""
    count, labels, stats, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8), connectivity=8)
    span = np.maximum(stats[:, cv2.CC_STAT_WIDTH], stats[:, cv2.CC_STAT_HEIGHT])
    keep = span >= min_span
    keep[0] = False
    return keep[labels]


def brighter_than_background(channel: np.ndarray, window: int, contrast: float) -> np.ndarray:
    """Pixels at least ``contrast`` above the median of the window around them."""
    background = cv2.medianBlur(channel, window | 1).astype(np.float32)
    smoothed = cv2.GaussianBlur(channel.astype(np.float32), (0, 0), 1.0)
    return smoothed - background > contrast


def line_pixels(bgr: np.ndarray, field: np.ndarray, s: DetectionSettings) -> tuple[Centreline, np.ndarray]:
    """Centreline of the field's thin bright lines, and the mask that
    survives texture suppression."""
    channel = min_channel(bgr)
    r = ridges(channel, s.ridge_sigmas)
    candidates = hysteresis(r.strength, s.ridge_low, s.ridge_high, field)
    if s.min_contrast > 0:
        candidates &= brighter_than_background(channel, s.background_window, s.min_contrast)
    line = centreline(candidates, r)
    kept = suppress_texture(line, s.texture_window, s.texture_max_lines)
    return line, drop_fragments(kept, s.min_fragment_px)

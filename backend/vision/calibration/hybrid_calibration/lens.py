"""One-parameter radial lens distortion (the division model).

Broadcast lenses bend long straight lines near the frame edges by several
pixels, which no homography can follow. The division model (Fitzgibbon,
2001) describes it with one coefficient ``k`` about the image centre:

    p_undistorted = c + (p - c) / (1 + k r^2),   r = |p - c| / s

where ``c`` is the frame centre and ``s`` half the frame diagonal, so ``k``
does not depend on the resolution. ``k = 0`` is no distortion. Both
directions are closed form: undistorting is the formula above, and
distorting solves a quadratic in ``r``.

A calibration with a lens maps pitch to image as ``distort(H @ pitch)`` and
image to pitch as ``inv(H) @ undistort(image)``.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class Lens:
    k: float
    width: int
    height: int

    @property
    def centre(self) -> np.ndarray:
        return np.array([self.width / 2, self.height / 2])

    @property
    def norm(self) -> float:
        return float(np.hypot(self.width, self.height)) / 2

    def undistort(self, points: np.ndarray) -> np.ndarray:
        return undistort(points, self.k, self.width, self.height)

    def distort(self, points: np.ndarray) -> np.ndarray:
        return distort(points, self.k, self.width, self.height)


def undistort(points: np.ndarray, k: float, width: int, height: int) -> np.ndarray:
    pts = np.asarray(points, dtype=np.float64).reshape(-1, 2)
    if k == 0:
        return pts.copy()
    c = np.array([width / 2, height / 2])
    s = float(np.hypot(width, height)) / 2
    d = (pts - c) / s
    return c + s * d / (1 + k * (d**2).sum(axis=1, keepdims=True))


def distort(points: np.ndarray, k: float, width: int, height: int) -> np.ndarray:
    """Inverse of :func:`undistort`. Points beyond the range the model can
    reach (only for ``k > 0``) go to its edge."""
    pts = np.asarray(points, dtype=np.float64).reshape(-1, 2)
    if k == 0:
        return pts.copy()
    c = np.array([width / 2, height / 2])
    s = float(np.hypot(width, height)) / 2
    d = (pts - c) / s
    ru = np.hypot(d[:, 0], d[:, 1])
    # r_u = r_d / (1 + k r_d^2)  <=>  k r_u r_d^2 - r_d + r_u = 0; the root
    # that tends to r_u as k -> 0, written to stay stable for small k.
    disc = np.sqrt(np.maximum(1 - 4 * k * ru**2, 0.0))
    rd = 2 * ru / (1 + disc)
    with np.errstate(invalid="ignore", divide="ignore"):
        ratio = np.where(ru > 0, rd / ru, 1.0)
    return c + s * d * ratio[:, None]

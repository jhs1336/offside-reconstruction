"""A first estimate of the intrinsics: step 2 of recovering the camera.

One broadcast frame of a planar pitch cannot fix every intrinsic parameter.
A homography has eight degrees of freedom; a camera looking at a plane has
six for its pose, so at most two intrinsic parameters can come from the
ground, and only when the view has enough perspective. So the model fixes
what broadcast cameras share and estimates the rest:

- **Assumed:** square pixels, no skew, and the principal point at the frame
  centre. Broadcast cameras are built that way to within the precision a
  frame offers, and freeing these would leave the fit under-determined.
- **Estimated:** the focal length, from the first of these that is
  available:

  1. ``given``: a known value, for instance from the camera's metadata.
  2. ``homography``: the ground homography maps the pitch's two axes to
     image directions. For a real camera these are perpendicular and
     equally scaled once ``K`` is removed, which gives two equations in
     ``1 / f^2`` (the same constraint as two orthogonal vanishing points).
  3. ``vertical``: the goal posts' common vanishing point with the horizon
     the homography implies. The horizon is the polar of the vertical
     vanishing point with respect to the image of the absolute conic, which
     gives ``f``.
  4. ``prior``: a typical broadcast focal length (:class:`FocalPrior`).

  The fit (``refine``) then estimates ``f`` jointly with the pose, under a
  weak prior, and reports whether the frame measured it or the prior
  decided it (``quality``). Long lenses have little perspective, so the
  ground alone often leaves ``f`` and the camera's distance trading off.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Literal

import numpy as np

FocalSource = Literal["given", "homography", "vertical", "prior"]

#: Fields of view outside this range are not broadcast cameras (degrees,
#: horizontal). They bound the candidates, not the fit.
MIN_FOV_DEG = 1.0
MAX_FOV_DEG = 110.0


def focal_for_fov(fov_deg: float, width: int) -> float:
    return width / 2 / math.tan(math.radians(fov_deg) / 2)


def fov_for_focal(focal_px: float, width: int) -> float:
    return math.degrees(2 * math.atan(width / 2 / focal_px))


@dataclass(frozen=True)
class FocalPrior:
    """Log-normal prior on the focal length, as a horizontal field of view
    so it does not depend on the resolution. The default is fitted to the
    SoccerNet validation frames whose focal length the frame itself
    measures (see the experiment write-up): broadcast views span about
    8-60 degrees."""

    fov_deg: float = 22.0
    #: Standard deviation of ``log f``: 0.6 is a factor of 1.8 either way.
    sigma_log: float = 0.6

    def focal(self, width: int) -> float:
        return focal_for_fov(self.fov_deg, width)


@dataclass(frozen=True)
class FocalCandidate:
    source: FocalSource
    focal_px: float


def _plausible(f: float, width: int) -> bool:
    return bool(np.isfinite(f) and focal_for_fov(MAX_FOV_DEG, width) <= f <= focal_for_fov(MIN_FOV_DEG, width))


def _centred(h: np.ndarray, width: int, height: int) -> np.ndarray:
    shift = np.array([[1.0, 0.0, -width / 2], [0.0, 1.0, -height / 2], [0.0, 0.0, 1.0]])
    return shift @ np.asarray(h, dtype=np.float64)


def focal_from_homography(h: np.ndarray, width: int, height: int) -> float | None:
    """Focal length (px) of the camera behind a ground homography (pitch to
    undistorted image), from the orthogonality and equal length of the
    columns of ``K^-1 H``; ``None`` when no positive focal length fits."""
    m = _centred(h, width, height)
    m = m / np.linalg.norm(m)
    (a1, b1, c1), (a2, b2, c2) = m[:, 0], m[:, 1]
    # With w = 1/f^2:  (a1 a2 + b1 b2) w + c1 c2 = 0  and
    # (a1^2 + b1^2 - a2^2 - b2^2) w + (c1^2 - c2^2) = 0. Least squares in w.
    p = np.array([a1 * a2 + b1 * b2, a1**2 + b1**2 - a2**2 - b2**2])
    q = -np.array([c1 * c2, c1**2 - c2**2])
    denom = float(p @ p)
    w = float(p @ q) / denom if denom > 0 else float("nan")
    if not (w > 0 and np.isfinite(w)):
        return None
    return 1 / math.sqrt(w)


def vanishing_point(lines: list[np.ndarray]) -> np.ndarray | None:
    """Least-squares common point (homogeneous, unit norm) of image lines
    given as ``(2, 2)`` end-point pairs; ``None`` for fewer than two."""
    if len(lines) < 2:
        return None
    rows = []
    for (x0, y0), (x1, y1) in lines:
        line = np.cross([x0, y0, 1.0], [x1, y1, 1.0])
        norm = math.hypot(line[0], line[1])
        if norm < 1e-9:
            continue
        rows.append(line / norm)
    if len(rows) < 2:
        return None
    _, _, vt = np.linalg.svd(np.array(rows))
    return vt[-1]


def focal_from_vertical(h: np.ndarray, vertical: np.ndarray, width: int, height: int,
                        min_angle_deg: float = 1.0, lines: list[np.ndarray] | None = None) -> float | None:
    """Focal length from the vertical vanishing point (homogeneous image
    point, undistorted) and the horizon of the ground homography ``h``.

    With the principal point at the origin, the horizon is ``l ~ (v_x / f^2,
    v_y / f^2, 1)``. ``None`` when the point is too far to locate (posts
    within ``min_angle_deg`` of parallel, if ``lines`` are given), on the
    wrong side, or the two disagree on the direction."""
    if lines is not None and len(lines) >= 2:
        angles = [math.atan2(b[1] - a[1], b[0] - a[0]) % math.pi for a, b in lines]
        spread = max(abs(math.degrees(x - y)) % 180 for x in angles for y in angles)
        if min(spread, 180 - spread) < min_angle_deg:
            return None
    cx, cy = width / 2, height / 2
    v = np.asarray(vertical, dtype=np.float64)
    if abs(v[2]) < 1e-12:
        return None
    vx, vy = v[0] / v[2] - cx, v[1] / v[2] - cy
    try:
        horizon = np.linalg.inv(np.asarray(h, dtype=np.float64)).T @ np.array([0.0, 0.0, 1.0])
    except np.linalg.LinAlgError:
        return None
    # The horizon in centred coordinates.
    l1, l2 = horizon[0], horizon[1]
    l3 = horizon[2] + horizon[0] * cx + horizon[1] * cy
    n2 = l1 * l1 + l2 * l2
    if n2 < 1e-30 or abs(l3) < 1e-30:
        return None
    # (l1, l2) / l3 must point along (vx, vy): f^2 = l3 (v . (l1, l2)) / |(l1, l2)|^2.
    cos = (vx * l1 + vy * l2) / math.sqrt(n2) / max(math.hypot(vx, vy), 1e-12)
    if abs(cos) < math.cos(math.radians(10.0)):
        return None
    f2 = l3 * (vx * l1 + vy * l2) / n2
    return math.sqrt(f2) if f2 > 0 else None


def focal_candidates(h: np.ndarray, width: int, height: int, prior: FocalPrior = FocalPrior(),
                     given_px: float | None = None, posts: list[np.ndarray] | None = None
                     ) -> list[FocalCandidate]:
    """Every available estimate, best first (see the module docs). The
    prior is always last."""
    out = []
    if given_px is not None and given_px > 0:
        out.append(FocalCandidate("given", float(given_px)))
    f = focal_from_homography(h, width, height)
    if f is not None and _plausible(f, width):
        out.append(FocalCandidate("homography", f))
    if posts is not None and len(posts) >= 2:
        v = vanishing_point(posts)
        f = None if v is None else focal_from_vertical(h, v, width, height, lines=posts)
        if f is not None and _plausible(f, width):
            out.append(FocalCandidate("vertical", f))
    out.append(FocalCandidate("prior", prior.focal(width)))
    return out

"""Homography estimation between the pitch plane and the image, using OpenCV.

The fit is done pitch -> image, so the RANSAC threshold and the
least-squares cost are in image pixels, which is where click error happens.
``H_image_to_pitch`` is the inverse of that fit.

Projective depth: for ``H @ [x, z, 1]^T = w * [u, v, 1]^T``, ``w`` is the
point's projective depth. Matrices returned here are scaled so ``w`` averages
+1 over the correspondences. Then ``w <= 0`` means the point is at or beyond
the horizon (behind the camera), and the sign of ``det(H)`` tells whether
the mapping is mirrored.
"""

from __future__ import annotations

from collections.abc import Sequence

import cv2
import numpy as np

#: Below this ratio of smallest to largest singular value, a matrix is
#: treated as singular.
_SINGULAR_RATIO = 1e-10


def as_points(points: Sequence[Sequence[float]] | np.ndarray) -> np.ndarray:
    return np.asarray(points, dtype=np.float64).reshape(-1, 2)


def _homogeneous(h: np.ndarray, points: np.ndarray) -> np.ndarray:
    pts = as_points(points)
    return np.column_stack([pts, np.ones(len(pts))]) @ h.T


def apply(h: np.ndarray, points: Sequence[Sequence[float]] | np.ndarray) -> np.ndarray:
    """Map ``(n, 2)`` points through ``h``. Points at the horizon become inf."""
    hom = _homogeneous(h, as_points(points))
    with np.errstate(divide="ignore", invalid="ignore"):
        return hom[:, :2] / hom[:, 2:3]


def depths(h: np.ndarray, points: Sequence[Sequence[float]] | np.ndarray) -> np.ndarray:
    """Projective depth ``w`` of each point under ``h``."""
    return _homogeneous(h, as_points(points))[:, 2]


def is_singular(h: np.ndarray) -> bool:
    if h.shape != (3, 3) or not np.all(np.isfinite(h)):
        return True
    s = np.linalg.svd(h, compute_uv=False)
    return s[0] == 0 or s[-1] / s[0] < _SINGULAR_RATIO


def orient(h: np.ndarray, points: np.ndarray) -> np.ndarray | None:
    """Scale ``h`` so the points' projective depths average +1."""
    mean = float(np.mean(depths(h, points)))
    if not np.isfinite(mean) or abs(mean) < 1e-12:
        return None
    return h / mean


def is_mirrored(h_pitch_to_image: np.ndarray) -> bool:
    """True when the oriented mapping flips handedness.

    The pitch diagram (x right, z down) and the image (u right, v down) have
    the same handedness, and any camera above the pitch keeps it. A flip
    means the camera would be under the pitch, which almost always comes
    from swapped left/right or top/bottom landmarks.
    """
    return float(np.linalg.det(h_pitch_to_image)) < 0


def _line_distances(points: np.ndarray, a: np.ndarray, b: np.ndarray) -> np.ndarray:
    d = b - a
    length = float(np.hypot(*d))
    if length == 0:
        return np.hypot(*(points - a).T)
    return np.abs(d[0] * (points[:, 1] - a[1]) - d[1] * (points[:, 0] - a[0])) / length


def has_general_position(points: Sequence[Sequence[float]] | np.ndarray, tol: float) -> bool:
    """True when the points include four with no three within ``tol`` of a line.

    Greedy: the two farthest-apart points, then the point farthest from
    their line, then the point farthest from all three lines through those.
    Without such four points the homography is not determined.
    """
    pts = as_points(points)
    if len(pts) < 4:
        return False
    gaps = np.linalg.norm(pts[:, None, :] - pts[None, :, :], axis=2)
    i, j = np.unravel_index(int(np.argmax(gaps)), gaps.shape)
    if gaps[i, j] <= tol:
        return False
    a, b = pts[i], pts[j]
    k = int(np.argmax(_line_distances(pts, a, b)))
    c = pts[k]
    if _line_distances(c[None], a, b)[0] <= tol:
        return False
    nearest = np.minimum.reduce(
        [_line_distances(pts, a, b), _line_distances(pts, a, c), _line_distances(pts, b, c)]
    )
    return float(np.max(nearest)) > tol


def fit_pitch_to_image(
    pitch: np.ndarray, image: np.ndarray, *, robust: bool, threshold_px: float
) -> tuple[np.ndarray | None, np.ndarray]:
    """Fit ``H_pitch_to_image`` and return it with a boolean inlier mask.

    ``robust`` uses RANSAC with ``threshold_px`` and refines on the inliers
    (OpenCV does the refinement). Otherwise all points are used in a
    least-squares fit, which is exact for four points. Returns
    ``(None, all False)`` when OpenCV cannot fit a usable matrix.
    """
    src = as_points(pitch).reshape(-1, 1, 2)
    dst = as_points(image).reshape(-1, 1, 2)
    none = np.zeros(len(src), dtype=bool)
    if robust:
        cv2.setRNGSeed(0)  # repeatable inlier sets for the same clicks
        h, mask = cv2.findHomography(
            src, dst, cv2.RANSAC, threshold_px, maxIters=5000, confidence=0.999
        )
    else:
        h, mask = cv2.findHomography(src, dst, 0)
    if h is None or is_singular(h):
        return None, none
    inliers = np.ones(len(src), dtype=bool) if mask is None else mask.ravel().astype(bool)
    return h, inliers

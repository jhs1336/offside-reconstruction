"""Constant-velocity Kalman filters for boxes in image pixels.

Each track's box is a state of four values and their rates of change per
frame. Prediction moves the state on by one frame; an associated
detection then corrects it. The noise grows with the box's size, so a
large (near) player may move more pixels per frame than a small (far) one.

Two parameterisations, as in the trackers they come from:

- ``XyahKalman`` (SORT, DeepSORT, ByteTrack): centre ``x, y``, aspect ratio
  ``a = w / h`` and height ``h``, the noise scaled by the height alone;
- ``XywhKalman`` (BoT-SORT): centre, width and height, the noise of the
  horizontal values scaled by the width and of the vertical ones by the
  height. BoT-SORT found this fits the width better when people bend,
  turn or overlap, and it is the state a camera-motion transform
  (``warp``) can act on directly.

Both use the published weights: position noise 1/20 and velocity noise
1/160 of the box size.
"""

from __future__ import annotations

import numpy as np
import scipy.linalg

POSITION_WEIGHT = 1.0 / 20
VELOCITY_WEIGHT = 1.0 / 160


class _Kalman:
    """The shared filter; subclasses choose the measurement and its noise."""

    ndim = 4

    def __init__(self) -> None:
        n = self.ndim
        self._motion = np.eye(2 * n)
        for i in range(n):
            self._motion[i, n + i] = 1.0
        self._update = np.eye(n, 2 * n)

    # Box conversions: (x_min, y_min, x_max, y_max) <-> measurement.
    @staticmethod
    def measure(box: np.ndarray) -> np.ndarray:
        raise NotImplementedError

    @staticmethod
    def box(mean: np.ndarray) -> np.ndarray:
        raise NotImplementedError

    def _initial_std(self, z: np.ndarray) -> np.ndarray:
        raise NotImplementedError

    def _process_std(self, mean: np.ndarray) -> np.ndarray:
        """``(N, 8)`` standard deviations of the process noise."""
        raise NotImplementedError

    def _measurement_std(self, mean: np.ndarray) -> np.ndarray:
        raise NotImplementedError

    def initiate(self, z: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        mean = np.r_[z, np.zeros_like(z)]
        return mean, np.diag(np.square(self._initial_std(z)))

    def predict(self, means: np.ndarray, covariances: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """One frame ahead, for ``(N, 8)`` means and ``(N, 8, 8)`` covariances."""
        noise = np.square(self._process_std(means))
        means = means @ self._motion.T
        covariances = self._motion @ covariances @ self._motion.T
        covariances = covariances + noise[:, :, None] * np.eye(2 * self.ndim)[None]
        return means, covariances

    def project(self, mean: np.ndarray, covariance: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        std = self._measurement_std(mean[None])[0]
        return self._update @ mean, self._update @ covariance @ self._update.T + np.diag(np.square(std))

    def correct(self, mean: np.ndarray, covariance: np.ndarray, z: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        projected, projected_cov = self.project(mean, covariance)
        factor = scipy.linalg.cho_factor(projected_cov, lower=True, check_finite=False)
        gain = scipy.linalg.cho_solve(factor, (covariance @ self._update.T).T, check_finite=False).T
        mean = mean + (z - projected) @ gain.T
        covariance = covariance - gain @ projected_cov @ gain.T
        return mean, covariance


class XyahKalman(_Kalman):
    """``x, y, a, h`` (ByteTrack)."""

    @staticmethod
    def measure(box: np.ndarray) -> np.ndarray:
        x0, y0, x1, y1 = np.asarray(box, np.float64)
        w, h = x1 - x0, y1 - y0
        return np.array([(x0 + x1) / 2, (y0 + y1) / 2, w / max(h, 1e-6), h])

    @staticmethod
    def box(mean: np.ndarray) -> np.ndarray:
        x, y, a, h = mean[:4]
        w = a * h
        return np.array([x - w / 2, y - h / 2, x + w / 2, y + h / 2])

    def _initial_std(self, z: np.ndarray) -> np.ndarray:
        h = z[3]
        p, v = 2 * POSITION_WEIGHT * h, 10 * VELOCITY_WEIGHT * h
        return np.array([p, p, 1e-2, p, v, v, 1e-5, v])

    def _process_std(self, mean: np.ndarray) -> np.ndarray:
        h = mean[:, 3]
        p, v = POSITION_WEIGHT * h, VELOCITY_WEIGHT * h
        small = np.full_like(h, 1e-2)
        tiny = np.full_like(h, 1e-5)
        return np.stack([p, p, small, p, v, v, tiny, v], axis=1)

    def _measurement_std(self, mean: np.ndarray) -> np.ndarray:
        h = mean[:, 3]
        p = POSITION_WEIGHT * h
        return np.stack([p, p, np.full_like(h, 1e-1), p], axis=1)


class XywhKalman(_Kalman):
    """``x, y, w, h`` (BoT-SORT)."""

    @staticmethod
    def measure(box: np.ndarray) -> np.ndarray:
        x0, y0, x1, y1 = np.asarray(box, np.float64)
        return np.array([(x0 + x1) / 2, (y0 + y1) / 2, x1 - x0, y1 - y0])

    @staticmethod
    def box(mean: np.ndarray) -> np.ndarray:
        x, y, w, h = mean[:4]
        return np.array([x - w / 2, y - h / 2, x + w / 2, y + h / 2])

    def _initial_std(self, z: np.ndarray) -> np.ndarray:
        w, h = z[2], z[3]
        p, v = 2 * POSITION_WEIGHT, 10 * VELOCITY_WEIGHT
        return np.array([p * w, p * h, p * w, p * h, v * w, v * h, v * w, v * h])

    def _process_std(self, mean: np.ndarray) -> np.ndarray:
        w, h = mean[:, 2], mean[:, 3]
        p, v = POSITION_WEIGHT, VELOCITY_WEIGHT
        return np.stack([p * w, p * h, p * w, p * h, v * w, v * h, v * w, v * h], axis=1)

    def _measurement_std(self, mean: np.ndarray) -> np.ndarray:
        w, h = mean[:, 2], mean[:, 3]
        p = POSITION_WEIGHT
        return np.stack([p * w, p * h, p * w, p * h], axis=1)


def warp(means: np.ndarray, covariances: np.ndarray, affine: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Move ``x, y, w, h`` states (``(N, 8)``, ``(N, 8, 8)``) by the
    camera's motion, a 2x3 similarity from the previous frame's pixels to
    the current frame's (BoT-SORT's camera motion compensation). The
    centre is transformed as a point; the size and every rate as vectors."""
    rotation = affine[:, :2]
    big = np.kron(np.eye(4), rotation)
    means = means @ big.T
    means[:, :2] += affine[:, 2]
    covariances = big @ covariances @ big.T
    return means, covariances

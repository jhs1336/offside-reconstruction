"""The ball's motion filter: constant velocity in image pixels, with the
camera's motion taken out, and a Rauch-Tung-Striebel smoother.

State ``x, y, vx, vy``: the centre in the current frame's pixels and the
ball's own velocity in pixels per frame. Between frames the broadcast
camera pans and zooms; its motion (a 2x3 similarity ``M | t``, from
``tracking.gmc``) is applied to the state as well, so that the velocity is
the ball's own and a still ball under a panning camera is predicted to
move with the picture:

    position' = M (position + velocity) + t,    velocity' = M velocity.

The ball's own motion is not constant: it is kicked, bounces and slows
down. That is the process noise, a random acceleration with standard
deviation ``acceleration_px`` pixels per frame squared (the discrete
white-noise acceleration model). Measurements are positions with their own
noise: a detection's few pixels, more for optical flow.

``smooth`` runs the RTS smoother backwards over a run of filtered states
and the transitions between them, so every frame's estimate uses the
frames after it too: a gap between two detections is bridged by both
ends instead of being extrapolated from one.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

IDENTITY_WARP = np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])


@dataclass
class Gaussian:
    mean: np.ndarray  # (4,)
    cov: np.ndarray  # (4, 4)

    @property
    def position(self) -> np.ndarray:
        return self.mean[:2]

    @property
    def position_std(self) -> float:
        """Root-mean of the position's two variances (pixels)."""
        return float(np.sqrt(max(0.0, (self.cov[0, 0] + self.cov[1, 1]) / 2)))


def transition(warp: np.ndarray | None) -> tuple[np.ndarray, np.ndarray]:
    """``(F, b)`` with ``x' = F x + b`` for one frame under camera ``warp``."""
    w = IDENTITY_WARP if warp is None else np.asarray(warp, float)
    m, t = w[:, :2], w[:, 2]
    cv = np.eye(4)
    cv[0, 2] = cv[1, 3] = 1.0
    block = np.zeros((4, 4))
    block[:2, :2] = m
    block[2:, 2:] = m
    return block @ cv, np.r_[t, 0.0, 0.0]


def process_noise(acceleration_px: float) -> np.ndarray:
    q = acceleration_px ** 2
    g = np.array([[0.25, 0.5], [0.5, 1.0]]) * q  # dt = 1 frame
    out = np.zeros((4, 4))
    for axis in (0, 1):
        idx = [axis, axis + 2]
        out[np.ix_(idx, idx)] = g
    return out


H = np.eye(2, 4)


class BallKalman:
    def __init__(self, acceleration_px: float, initial_velocity_std: float) -> None:
        self.q = process_noise(acceleration_px)
        self.initial_velocity_std = initial_velocity_std

    def initiate(self, z: np.ndarray, std: float) -> Gaussian:
        return Gaussian(np.r_[z, 0.0, 0.0],
                        np.diag([std ** 2, std ** 2, self.initial_velocity_std ** 2, self.initial_velocity_std ** 2]))

    def predict(self, g: Gaussian, warp: np.ndarray | None) -> tuple[Gaussian, np.ndarray]:
        """One frame ahead; also returns the transition matrix (for the
        smoother)."""
        f, b = transition(warp)
        m = f @ g.mean + b
        # The noise is added in the new frame's pixels.
        return Gaussian(m, f @ g.cov @ f.T + self.q), f

    @staticmethod
    def innovation(g: Gaussian, z: np.ndarray, std: float) -> tuple[np.ndarray, np.ndarray]:
        s = H @ g.cov @ H.T + np.eye(2) * std ** 2
        return z - H @ g.mean, s

    def mahalanobis2(self, g: Gaussian, z: np.ndarray, std: float) -> float:
        y, s = self.innovation(g, z, std)
        return float(y @ np.linalg.solve(s, y))

    def update(self, g: Gaussian, z: np.ndarray, std: float) -> Gaussian:
        y, s = self.innovation(g, z, std)
        k = g.cov @ H.T @ np.linalg.inv(s)
        cov = (np.eye(4) - k @ H) @ g.cov
        return Gaussian(g.mean + k @ y, (cov + cov.T) / 2)


def smooth(filtered: list[Gaussian], predicted: list[Gaussian], transitions: list[np.ndarray]) -> list[Gaussian]:
    """RTS smoothing of one run. ``filtered[k]`` is frame k's estimate after
    its update; ``predicted[k]`` (k >= 1) the prediction of frame k from
    frame k-1, made with ``transitions[k]``. ``predicted[0]`` and
    ``transitions[0]`` are unused."""
    n = len(filtered)
    out = [filtered[-1]] if n else []
    for k in range(n - 2, -1, -1):
        f, p_next, s_next = filtered[k], predicted[k + 1], out[0]
        gain = f.cov @ transitions[k + 1].T @ np.linalg.pinv(p_next.cov)
        mean = f.mean + gain @ (s_next.mean - p_next.mean)
        cov = f.cov + gain @ (s_next.cov - p_next.cov) @ gain.T
        out.insert(0, Gaussian(mean, (cov + cov.T) / 2))
    return out

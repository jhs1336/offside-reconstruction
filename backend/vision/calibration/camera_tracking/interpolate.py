"""Smooth interpolation of camera parameters between frames.

A broadcast camera's rotation is interpolated along the shortest arc
(spherical linear interpolation, SLERP) and its focal length in log space,
so a steady zoom (the focal length changing by a constant factor per
second) stays steady. The lens coefficient is interpolated linearly. The
camera centre is shared by the shot and needs no interpolating.

Three uses:

- :func:`camera_at_time`: the camera at any instant of a tracked shot, for
  an event that falls between two frames (a pass, say);
- :func:`blend`: the tracker's first estimate between two keyframes, mixing
  the flow followed forwards from one and backwards from the other so
  neither's drift shows as a jump (``solve``);
- :func:`interpolate_poses`: the camera from keyframes alone, with no flow:
  the baseline the evaluation compares against, and the fallback where the
  features are lost for good.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
from scipy.spatial.transform import Rotation, Slerp

from ..camera_model.camera import Camera
from .models import CameraTrack, camera_at


def interpolate_poses(times: Sequence[float], rotations: np.ndarray, focals: Sequence[float],
                      lens: Sequence[float], query: Sequence[float]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Rotations ``(m, 3, 3)``, focal lengths and lens coefficients at
    ``query`` times, from known ones at sorted ``times``; held constant
    beyond the ends."""
    t = np.asarray(times, dtype=np.float64)
    q = np.clip(np.asarray(query, dtype=np.float64), t[0], t[-1])
    rots = np.asarray(rotations, dtype=np.float64).reshape(-1, 3, 3)
    if len(t) == 1:
        m = len(q)
        return (np.repeat(rots, m, axis=0), np.full(m, float(focals[0])), np.full(m, float(lens[0])))
    slerp = Slerp(t, Rotation.from_matrix(rots))
    r = slerp(q).as_matrix()
    f = np.exp(np.interp(q, t, np.log(np.asarray(focals, dtype=np.float64))))
    k = np.interp(q, t, np.asarray(lens, dtype=np.float64))
    return r, f, k


def blend(r_a: np.ndarray, f_a: float, r_b: np.ndarray, f_b: float, weight: float) -> tuple[np.ndarray, float]:
    """``(1 - weight)`` of pose ``a`` and ``weight`` of pose ``b``."""
    w = float(np.clip(weight, 0.0, 1.0))
    slerp = Slerp([0.0, 1.0], Rotation.from_matrix(np.stack([r_a, r_b])))
    return slerp([w]).as_matrix()[0], float(np.exp((1 - w) * np.log(f_a) + w * np.log(f_b)))


def camera_at_time(track: CameraTrack, time_s: float) -> Camera:
    """The camera at ``time_s`` (seconds, the video's clock): interpolated
    between the two tracked frames around it, held at the shot's ends."""
    if track.status != "ok" or not track.frames or track.position_m is None:
        raise ValueError("The track has no camera.")
    frames = track.frames
    times = [f.time_s for f in frames]
    i = int(np.searchsorted(times, time_s))
    if i <= 0:
        return camera_at(track, frames[0])
    if i >= len(frames):
        return camera_at(track, frames[-1])
    a, b = frames[i - 1], frames[i]
    if b.time_s <= a.time_s:
        return camera_at(track, a)
    w = (time_s - a.time_s) / (b.time_s - a.time_s)
    r, f = blend(np.array(a.rotation_world_to_camera), a.focal_px, np.array(b.rotation_world_to_camera),
                 b.focal_px, w)
    k = (1 - w) * a.lens_k + w * b.lens_k
    return Camera(f, r, np.array(track.position_m), track.image_width, track.image_height, k)

"""SAM 3D Body frame by frame, then made consistent over the sequence
without a fit (the recipe of SAM-Body4D, Gao et al. 2025, without its
video segmentation and inpainting):

1. **Locked shape.** Each frame's estimate has its own MHR shape and scale
   parameters: the same player's proportions and size change from frame to
   frame. They are replaced by their mean over the sequence (the
   motion-retargeting work on SAM 3D Body, Tu et al. 2025, locks the same
   way). The rest-pose height is then one number per person.
2. **Smoothed pose.** The body pose parameters (MHR's joint angles) are
   smoothed over time, each on its own, by a constant-velocity Kalman
   smoother (``sequence.smooth_cutoff``), with a cut-off in Hz
   (``pose_cutoff_hz``).
3. **Smoothed orientation.** The whole body's rotation is smoothed in the
   world (pitch axes), not in the camera's frame: the camera pans between
   frames. Quaternions are made sign-continuous, smoothed the same way and
   normalised.
4. **Placement** (``placement``): one size per person, the depth along the
   ray from ground contact, smoothed.

Each step can be turned off, so their effects can be told apart.
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace

import numpy as np

from backend.vision.calibration.camera_model.camera import Camera
from backend.vision.world.frames import MHR_TO_CAMERA, camera_rotation_to_world, world_rotation_to_camera

from ..mhr import MHR_INDEX
from ..sam3d import BodyEstimate
from .placement import PlacementSettings
from .sequence import smooth_cutoff

_HIPS = (MHR_INDEX["left_hip"], MHR_INDEX["right_hip"])


@dataclass(frozen=True)
class SmoothingSettings:
    lock_shape: bool = True
    #: Cut-off of the joint angles' smoother (Hz); ``None``: not smoothed.
    pose_cutoff_hz: float | None = 4.0
    #: Cut-off of the whole body's orientation (Hz); ``None``: not smoothed.
    rotation_cutoff_hz: float | None = 4.0
    placement: PlacementSettings = field(default_factory=PlacementSettings)


def lock_shapes(estimates: list[BodyEstimate]) -> list[BodyEstimate]:
    """The estimates with their shape and scale parameters replaced by the
    sequence's mean (vertices and keypoints are then stale: re-evaluate)."""
    shape = np.mean([e.params["shape"] for e in estimates], axis=0)
    scale = np.mean([e.params["scale"] for e in estimates], axis=0)
    return [replace(e, params={**e.params, "shape": [float(v) for v in shape], "scale": [float(v) for v in scale]})
            for e in estimates]


def _euler_to_matrix(angles: np.ndarray) -> np.ndarray:
    import roma
    import torch

    return roma.euler_to_rotmat("xyz", torch.as_tensor(np.asarray(angles, np.float64))).numpy()


def _matrix_to_euler(R: np.ndarray) -> np.ndarray:
    import roma
    import torch

    return roma.rotmat_to_euler("xyz", torch.as_tensor(np.asarray(R, np.float64))).numpy()


def world_rotations(estimates: list[BodyEstimate], cameras: list[Camera]) -> np.ndarray:
    """``(T, 3, 3)``: each body's whole rotation in world axes,
    ``R_cam^T F E(global_rot)``."""
    E = _euler_to_matrix(np.array([e.params["global_rot"] for e in estimates]))
    return np.stack([camera_rotation_to_world(c, MHR_TO_CAMERA @ e) for c, e in zip(cameras, E)])


def smooth_rotations(R: np.ndarray, times: np.ndarray, cutoff_hz: float) -> np.ndarray:
    """Rotations ``(T, 3, 3)`` smoothed as sign-continuous unit quaternions."""
    from scipy.spatial.transform import Rotation

    q = Rotation.from_matrix(R).as_quat()
    for t in range(1, len(q)):
        if q[t] @ q[t - 1] < 0:
            q[t] = -q[t]
    qs = smooth_cutoff(times, q, cutoff_hz)
    qs /= np.linalg.norm(qs, axis=1, keepdims=True)
    return Rotation.from_quat(qs).as_matrix()


def smooth_params(estimates: list[BodyEstimate], cameras: list[Camera], times: np.ndarray,
                  settings: SmoothingSettings) -> list[BodyEstimate]:
    """Steps 1-3: new estimates (re-evaluate their vertices)."""
    out = lock_shapes(estimates) if settings.lock_shape else list(estimates)
    if settings.pose_cutoff_hz is not None and len(out) > 2:
        pose = np.unwrap(np.array([e.params["body_pose"] for e in out]), axis=0)
        pose = smooth_cutoff(times, pose, settings.pose_cutoff_hz)
        out = [replace(e, params={**e.params, "body_pose": [float(v) for v in p]}) for e, p in zip(out, pose)]
    if settings.rotation_cutoff_hz is not None and len(out) > 2:
        W = smooth_rotations(world_rotations(out, cameras), times, settings.rotation_cutoff_hz)
        # The flip is its own inverse: camera axes back to MHR's.
        g = _matrix_to_euler(np.stack([MHR_TO_CAMERA @ world_rotation_to_camera(c, w) for c, w in zip(cameras, W)]))
        out = [replace(e, params={**e.params, "global_rot": [float(v) for v in a]}) for e, a in zip(out, g)]
    return out


def evaluate(posable, estimates: list[BodyEstimate], chunk: int = 16) -> tuple[list[np.ndarray], list[np.ndarray]]:
    """Each estimate's vertices and MHR70 keypoints in the camera frame
    (translation included) from its parameters, through the body model
    (``posable(estimates)``, as approach C uses it)."""
    import torch

    verts, kps = [], []
    for i in range(0, len(estimates), chunk):
        part = estimates[i:i + chunk]
        body = posable(part)
        with torch.no_grad():
            v, k = body(torch.zeros((len(part), body.dofs), device=body.device))
        for e, vv, kk in zip(part, v.cpu().numpy().astype(np.float64), k.cpu().numpy().astype(np.float64)):
            t = np.zeros(3) if e.translation is None else np.asarray(e.translation, np.float64)
            verts.append(vv + t)
            kps.append(kk + t)
    return verts, kps


def rest_heights(posable, estimates: list[BodyEstimate], chunk: int = 16) -> np.ndarray:
    """Each estimate's height standing in the rest pose (no pose, no hands)."""
    rest = [replace(e, translation=np.zeros(3),
                    params={**e.params, "global_rot": [0.0, 0.0, 0.0], "body_pose": [0.0] * len(e.params["body_pose"]),
                            "hand": [0.0] * len(e.params["hand"])}) for e in estimates]
    verts, _ = evaluate(posable, rest, chunk)
    return np.array([float(v[:, 1].max() - v[:, 1].min()) for v in verts])

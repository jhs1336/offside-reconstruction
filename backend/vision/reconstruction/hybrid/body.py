"""The bodies approach C fits: the body model's estimates as differentiable
functions of their pose.

SAM 3D Body returns, per person, the parameters of an MHR body (global
rotation, body pose, shape, scale, hands) and a translation. Running MHR
again on those parameters gives the same mesh; changing the body pose
parameters bends it, through MHR's own skeleton and skinning, so a pose
change stays a body's pose change (no vertex is moved on its own).

What the fit may change (``FREE_DOFS``): the rotations of the body's
joints. MHR's 133 body pose parameters are Euler angles of its joints
(0-123), six joint translations (124-129) and the jaw (130-132); 62-115
are the hands. The hands (a few pixels at broadcast size), the jaw and the
translations stay as the model estimated them. Shape and scale are not
free either: the person's proportions stay the model's, and only the whole
body's size changes (``fit``).

``PosableBodies`` is what ``fit`` needs; ``MhrBodies`` is it for SAM 3D
Body (``sam3d.SamBodyEstimator.posable``). Tests use a small stand-in.
"""

from __future__ import annotations

from typing import Protocol

import numpy as np
import torch

from backend.vision.world.frames import MHR_TO_CAMERA

#: Body pose parameters the fit may change: the joints' rotations, hands excluded.
FREE_DOFS: tuple[int, ...] = (*range(0, 62), *range(116, 124))
#: MHR's outputs to OpenCV camera axes (``x`` right, ``y`` down, ``z``
#: forward): the same flip as the model's head.
_FLIP = tuple(float(v) for v in np.diag(MHR_TO_CAMERA))
#: Expression parameters (unused: zero).
_FACE = 72


class PosableBodies(Protocol):
    """N bodies, each a function of a change of its free pose parameters."""

    device: torch.device
    #: Number of bodies and of free pose parameters each.
    count: int
    dofs: int

    def __call__(self, delta: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """``delta`` ``(N, dofs)`` (radians) to vertices ``(N, V, 3)`` and
        MHR70 keypoints ``(N, 70, 3)``: camera axes, metres, without the
        model's translation (the start pose at ``delta = 0``)."""
        ...

    def params(self, delta: np.ndarray) -> list[dict[str, list[float]]]:
        """Each body's model parameters with ``delta`` applied."""
        ...


class MhrBodies:
    """SAM 3D Body's estimates as MHR bodies (``PosableBodies``)."""

    def __init__(self, head, estimates, free: tuple[int, ...] = FREE_DOFS) -> None:
        self.head = head
        self.device = next(head.parameters()).device
        self.count = len(estimates)
        self.free = torch.as_tensor(free, dtype=torch.long, device=self.device)
        self.dofs = len(free)
        self._params = [dict(e.params) for e in estimates]

        def stack(key: str) -> torch.Tensor:
            return torch.as_tensor(np.array([e.params[key] for e in estimates], np.float32), device=self.device)

        self.global_rot, self.pose0 = stack("global_rot"), stack("body_pose")
        self.hand, self.scale, self.shape = stack("hand"), stack("scale"), stack("shape")
        self.flip = torch.as_tensor(_FLIP, dtype=torch.float32, device=self.device)

    def __call__(self, delta: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        n = delta.shape[0]
        pose = self.pose0.index_add(1, self.free, delta.to(self.pose0.dtype))
        verts, keypoints = self.head.mhr_forward(
            global_trans=torch.zeros((n, 3), device=self.device), global_rot=self.global_rot, body_pose_params=pose,
            hand_pose_params=self.hand, scale_params=self.scale, shape_params=self.shape,
            expr_params=torch.zeros((n, _FACE), device=self.device), return_keypoints=True)
        return verts * self.flip, keypoints[:, :70] * self.flip

    def params(self, delta: np.ndarray) -> list[dict[str, list[float]]]:
        out = []
        free = self.free.cpu().numpy()
        for p, d in zip(self._params, np.asarray(delta)):
            pose = np.asarray(p["body_pose"], np.float64)
            pose[free] += d
            out.append({**p, "body_pose": [round(float(v), 6) for v in pose]})
        return out

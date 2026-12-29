"""How far apart two calibrations of one frame put the pitch.

Compared marking by marking, over what is in view: two calibrations with
pitches of different sizes, or with and without a lens, are the same where
their lines are drawn in the same places.
"""

from __future__ import annotations

import numpy as np

from .hybrid_calibration.lens import distort
from .hybrid_calibration.template import primitives, project
from .models import PitchDimensions
from .pitch_model import DEFAULT_PITCH


def _polyline_distance(points: np.ndarray, line: np.ndarray) -> np.ndarray:
    """Distance of each point from a polyline's nearest segment."""
    a, b = line[:-1], line[1:]
    d = b - a
    length2 = np.maximum((d**2).sum(axis=1), 1e-12)
    t = np.clip(np.einsum("nmk,mk->nm", points[:, None] - a[None], d) / length2, 0, 1)
    near = a[None] + t[..., None] * d[None]
    return np.sqrt(((points[:, None] - near) ** 2).sum(axis=2)).min(axis=1)


def marking_distances(h: np.ndarray, k: float, dims: PitchDimensions, theirs: np.ndarray, width: int, height: int,
                       their_k: float = 0.0, their_dims: PitchDimensions = DEFAULT_PITCH) -> np.ndarray:
    """Over the markings in the frame under ``h`` (pitch of size ``dims`` to
    the undistorted image, with lens ``k``): how far each point lies from the
    same marking under ``theirs`` (px)."""
    out = []
    other = primitives(their_dims)
    for name, prim in primitives(dims).items():
        image, front = project(h, prim.samples(0.5))
        image = distort(image, k, width, height)
        inside = front & np.all(np.isfinite(image), axis=1)
        inside &= (image[:, 0] >= 0) & (image[:, 0] <= width) & (image[:, 1] >= 0) & (image[:, 1] <= height)
        if inside.sum() < 2:
            continue
        line, ahead = project(theirs, other[name].samples(0.5))
        line = distort(line[ahead & np.all(np.isfinite(line), axis=1)], their_k, width, height)
        out.append(np.full(int(inside.sum()), np.inf) if len(line) < 2 else _polyline_distance(image[inside], line))
    return np.concatenate(out) if out else np.zeros(0)

"""Similarity transforms: ``world = s R p + t``.

Every object's points get into the world frame by one of these: a rotation
of its source frame's axes into world axes, a uniform scale, and a
translation. They compose in the order the pipeline applies them::

    to_world = Similarity.camera_to_world(camera)            # camera -> world
               .then(Similarity.scaling_about(C, s))         # depth along the rays
               .then(Similarity.translation_of(shift))       # root onto the pitch

so ``a.then(b)`` applies ``a`` first. ``Similarity.camera_to_world`` is
``R^T p + C``; scaling about the camera centre keeps every point on its
ray (the image is unchanged); a translation moves the whole object.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from backend.vision.calibration.camera_model.camera import Camera

from .models import WorldTransform


def _eye() -> np.ndarray:
    return np.eye(3)


def _zero() -> np.ndarray:
    return np.zeros(3)


@dataclass(frozen=True)
class Similarity:
    scale: float = 1.0
    #: ``(3, 3)``: source axes to world axes.
    rotation: np.ndarray = field(default_factory=_eye)
    translation: np.ndarray = field(default_factory=_zero)

    # --- construction -----------------------------------------------------------

    @classmethod
    def identity(cls) -> Similarity:
        return cls()

    @classmethod
    def translation_of(cls, shift) -> Similarity:
        return cls(translation=np.asarray(shift, np.float64).reshape(3).copy())

    @classmethod
    def scaling_about(cls, centre, scale: float) -> Similarity:
        """``p -> c + s (p - c)``: with ``c`` the camera centre, every point
        stays on its ray."""
        c = np.asarray(centre, np.float64).reshape(3)
        return cls(scale=float(scale), translation=(1.0 - float(scale)) * c)

    @classmethod
    def camera_to_world(cls, camera: Camera) -> Similarity:
        """Camera-frame points to world points: ``R^T p + C``."""
        return cls(rotation=camera.rotation.T.copy(), translation=np.asarray(camera.centre, np.float64).copy())

    @classmethod
    def of_model(cls, model: WorldTransform) -> Similarity:
        return cls(scale=model.scale, rotation=np.array(model.rotation, np.float64),
                   translation=np.array(model.translation, np.float64))

    # --- use --------------------------------------------------------------------

    def apply(self, points) -> np.ndarray:
        """Points ``(N, 3)`` (or ``(3,)``) to the target frame."""
        p = np.asarray(points, np.float64)
        return self.scale * p @ self.rotation.T + self.translation

    def apply_vectors(self, vectors) -> np.ndarray:
        """Directions and offsets: rotated and scaled, not translated."""
        return self.scale * np.asarray(vectors, np.float64) @ self.rotation.T

    def apply_rotation(self, rotation) -> np.ndarray:
        """A rotation into the source axes, composed into the target axes."""
        return self.rotation @ np.asarray(rotation, np.float64)

    def then(self, other: Similarity) -> Similarity:
        """This transform followed by ``other``."""
        return Similarity(scale=other.scale * self.scale, rotation=other.rotation @ self.rotation,
                          translation=other.scale * other.rotation @ self.translation + other.translation)

    def inverse(self) -> Similarity:
        rt = self.rotation.T
        return Similarity(scale=1.0 / self.scale, rotation=rt, translation=-(rt @ self.translation) / self.scale)

    def is_identity(self, tol: float = 1e-9) -> bool:
        return (abs(self.scale - 1.0) <= tol and np.allclose(self.rotation, np.eye(3), atol=tol)
                and np.allclose(self.translation, 0.0, atol=tol))

    def as_model(self, digits: int = 6) -> WorldTransform:
        return WorldTransform(
            scale=round(float(self.scale), digits),
            rotation=tuple(tuple(round(float(v), digits) for v in row) for row in self.rotation),
            translation=tuple(round(float(v), digits) for v in self.translation))

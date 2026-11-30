"""Image points to the pitch, on the ground and at a height above it.

A point on the pitch maps to the image through the calibration's ground
homography (and lens). A point at a known height ``h`` above the pitch,
such as an ankle 8 cm up, does not: its ray meets the plane ``y = h``, and
the ground under it is that meeting point dropped to the pitch. With the
full camera (``camera_model``) this is exact. With a homography alone the
height is turned into pixels with the local image scale (a vertical metre
spans about as many pixels as a horizontal one across the view) and the
point is moved down by that much before mapping it, which is close for the
centimetres a foot needs and is said in the result (``ProjectionInfo``).

The reverse, for a point whose ground position is known but whose height
is not (a foot in the air above a known spot), is :meth:`height_above`.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from backend.vision.calibration.camera_model.camera import Camera
from backend.vision.calibration.hybrid_calibration.models import map_image_to_pitch, map_pitch_to_image

from .models import ProjectionInfo


@dataclass(frozen=True)
class GroundProjector:
    width: int
    height: int
    #: Pitch ``(x, z, 1)`` to undistorted image.
    homography: np.ndarray
    lens_k: float = 0.0
    camera: Camera | None = None

    @classmethod
    def of_camera(cls, camera: Camera) -> GroundProjector:
        return cls(camera.width, camera.height, camera.ground_homography(), camera.lens_k, camera)

    @classmethod
    def of_homography(cls, homography: np.ndarray, lens_k: float, width: int, height: int) -> GroundProjector:
        return cls(width, height, np.asarray(homography, np.float64), float(lens_k), None)

    @property
    def info(self) -> ProjectionInfo:
        if self.camera is None:
            return ProjectionInfo(kind="homography")
        return ProjectionInfo(kind="camera", camera_position_m=tuple(float(v) for v in self.camera.centre))

    def to_image(self, pitch: np.ndarray, height_m: float | np.ndarray = 0.0) -> np.ndarray:
        pitch = np.asarray(pitch, np.float64).reshape(-1, 2)
        h = np.broadcast_to(np.asarray(height_m, np.float64), (len(pitch),))
        if self.camera is not None:
            world = np.column_stack([pitch[:, 0], h, pitch[:, 1]])
            return self.camera.project(world)[0]
        ground = map_pitch_to_image(self.homography, self.lens_k, self.width, self.height, pitch)
        return ground - np.column_stack([np.zeros(len(pitch)), h * self.pixels_per_metre(ground)])

    def to_pitch(self, image: np.ndarray, height_m: float | np.ndarray = 0.0) -> np.ndarray:
        """The pitch point under each image point, taken to be ``height_m``
        above the pitch. ``nan`` above the horizon."""
        image = np.asarray(image, np.float64).reshape(-1, 2)
        h = np.broadcast_to(np.asarray(height_m, np.float64), (len(image),))
        if self.camera is not None:
            cam = self.camera
            d = cam.rays(image)
            with np.errstate(divide="ignore", invalid="ignore"):
                s = (h - cam.centre[1]) / d[:, 1]
            out = cam.centre[[0, 2]] + s[:, None] * d[:, [0, 2]]
            return np.where((np.isfinite(s) & (s > 0))[:, None], out, np.nan)
        shifted = image + np.column_stack([np.zeros(len(image)), h * self.pixels_per_metre(image)])
        return map_image_to_pitch(self.homography, self.lens_k, self.width, self.height, shifted)

    def pixels_per_metre(self, image: np.ndarray) -> np.ndarray:
        """Image length of one metre across the view at each image point
        (on the ground): the scale of a small horizontal step in the image."""
        image = np.asarray(image, np.float64).reshape(-1, 2)
        step = 2.0
        a = map_image_to_pitch(self.homography, self.lens_k, self.width, self.height, image - [step, 0])
        b = map_image_to_pitch(self.homography, self.lens_k, self.width, self.height, image + [step, 0])
        with np.errstate(invalid="ignore", divide="ignore"):
            return 2 * step / np.linalg.norm(b - a, axis=1)

    def jacobian(self, image: np.ndarray, step: float = 1.0) -> np.ndarray:
        """``(N, 2, 2)``: pitch metres per image pixel at each ground point."""
        image = np.asarray(image, np.float64).reshape(-1, 2)
        out = np.empty((len(image), 2, 2))
        for j, d in enumerate(([step, 0.0], [0.0, step])):
            a = self.to_pitch(image - d)
            b = self.to_pitch(image + d)
            out[:, :, j] = (b - a) / (2 * step)
        return out

    def camera_ground(self) -> np.ndarray | None:
        """The pitch point under the camera, when there is one."""
        return None if self.camera is None else self.camera.centre[[0, 2]].copy()

    def height_above(self, image: np.ndarray, pitch: np.ndarray) -> np.ndarray:
        """Height above the pitch of the point seen at each image pixel
        that stands over the pitch point ``pitch`` (as far as the view can
        tell: the point on the ray at the depth of ``pitch``, so the
        point's sideways offset across the view does not matter). With a
        homography alone, from the image scale."""
        image = np.asarray(image, np.float64).reshape(-1, 2)
        pitch = np.asarray(pitch, np.float64).reshape(-1, 2)
        if self.camera is None:
            ground = map_pitch_to_image(self.homography, self.lens_k, self.width, self.height, pitch)
            return (ground[:, 1] - image[:, 1]) / self.pixels_per_metre(ground)
        return self.world_above(image, pitch)[:, 1]

    def world_above(self, image: np.ndarray, pitch: np.ndarray) -> np.ndarray | None:
        """The world points of :meth:`height_above` (camera only)."""
        if self.camera is None:
            return None
        image = np.asarray(image, np.float64).reshape(-1, 2)
        pitch = np.asarray(pitch, np.float64).reshape(-1, 2)
        cam = self.camera
        rays = cam.rays(image)
        normal = np.column_stack([pitch[:, 0] - cam.centre[0], np.zeros(len(pitch)), pitch[:, 1] - cam.centre[2]])
        normal /= np.linalg.norm(normal, axis=1, keepdims=True)
        point = np.column_stack([pitch[:, 0], np.zeros(len(pitch)), pitch[:, 1]])
        with np.errstate(invalid="ignore", divide="ignore"):
            s = np.einsum("ij,ij->i", point - cam.centre, normal) / np.einsum("ij,ij->i", rays, normal)
        return cam.centre + s[:, None] * rays

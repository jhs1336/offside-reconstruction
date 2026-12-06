"""A pinhole camera with radial lens distortion: ``p ~ K [R | t] P``.

World coordinates are pitch metres, the axes of the 3D scene and of
``calibration.models``:

- ``X`` along the length, from the left goal line (0) to the right one;
- ``Y`` height above the pitch, up;
- ``Z`` across the width, from the top touchline (0) to the bottom one.

A pitch point ``(x, z)`` is the world point ``(x, 0, z)``. The axes are
right-handed, so ``Z x X = Y`` points up.

The camera frame is OpenCV's: ``x`` to the right of the image, ``y`` down,
``z`` along the viewing direction. A world point ``P`` is at
``R (P - C)`` in it, with ``R`` the rotation from world to camera axes and
``C`` the camera centre in the world; ``t = -R C``.

The intrinsic matrix ``K`` has one focal length (square pixels), no skew and
the principal point at the frame centre: what a single broadcast frame can
support (see ``intrinsics``). The lens is the one-coefficient division model
of ``hybrid_calibration.lens``, about the frame centre::

    image = distort(K [R | t] P)

On the ground (``Y = 0``) this is the homography ``K [r_X r_Z t]`` (the
first and third columns of ``R``) that ``hybrid_calibration`` fits, with
the same lens.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from scipy.spatial.transform import Rotation

from ..hybrid_calibration.lens import distort, undistort

UP = np.array([0.0, 1.0, 0.0])


def rotation_from_vector(omega: np.ndarray) -> np.ndarray:
    """Rotation matrix of a rotation vector (axis times angle, radians)."""
    return Rotation.from_rotvec(np.asarray(omega, dtype=np.float64)).as_matrix()


def nearest_rotation(m: np.ndarray) -> np.ndarray:
    """The rotation nearest ``m`` in the Frobenius norm."""
    u, _, vt = np.linalg.svd(m)
    r = u @ vt
    if np.linalg.det(r) < 0:
        u[:, -1] = -u[:, -1]
        r = u @ vt
    return r


@dataclass(frozen=True)
class Camera:
    focal_px: float
    #: World-to-camera rotation ``R`` (3x3).
    rotation: np.ndarray
    #: Camera centre ``C`` in world metres.
    centre: np.ndarray
    width: int
    height: int
    lens_k: float = 0.0

    @property
    def principal_point(self) -> tuple[float, float]:
        return self.width / 2, self.height / 2

    @property
    def intrinsic_matrix(self) -> np.ndarray:
        cx, cy = self.principal_point
        return np.array([[self.focal_px, 0.0, cx], [0.0, self.focal_px, cy], [0.0, 0.0, 1.0]])

    @property
    def translation(self) -> np.ndarray:
        return -self.rotation @ self.centre

    @property
    def projection_matrix(self) -> np.ndarray:
        """``K [R | t]`` (3x4), world to undistorted image."""
        return self.intrinsic_matrix @ np.column_stack([self.rotation, self.translation])

    def ground_homography(self) -> np.ndarray:
        """Pitch ``(x, z, 1)`` to undistorted image: ``K [r_X r_Z t]``.
        Points in front of the camera have positive depth (third row)."""
        r = self.rotation
        return self.intrinsic_matrix @ np.column_stack([r[:, 0], r[:, 2], self.translation])

    def to_camera(self, world: np.ndarray) -> np.ndarray:
        return (np.asarray(world, dtype=np.float64).reshape(-1, 3) - self.centre) @ self.rotation.T

    def project_undistorted(self, world: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """World points to undistorted image pixels, and a mask of those in
        front of the camera."""
        cam = self.to_camera(world)
        cx, cy = self.principal_point
        with np.errstate(divide="ignore", invalid="ignore"):
            image = np.column_stack([self.focal_px * cam[:, 0] / cam[:, 2] + cx,
                                     self.focal_px * cam[:, 1] / cam[:, 2] + cy])
        return image, cam[:, 2] > 1e-9

    def project(self, world: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """World points to image pixels (with the lens), and a mask of those
        in front of the camera. Points behind it come out as ``nan``."""
        image, front = self.project_undistorted(world)
        image = np.where(front[:, None], image, np.nan)
        return distort(image, self.lens_k, self.width, self.height), front

    def rays(self, image: np.ndarray) -> np.ndarray:
        """Unit world directions of the rays through image pixels."""
        p = undistort(np.asarray(image, dtype=np.float64).reshape(-1, 2), self.lens_k, self.width, self.height)
        cx, cy = self.principal_point
        d = np.column_stack([(p[:, 0] - cx) / self.focal_px, (p[:, 1] - cy) / self.focal_px, np.ones(len(p))])
        d = d @ self.rotation  # R^T d, row-wise
        return d / np.linalg.norm(d, axis=1, keepdims=True)

    def to_plane(self, image: np.ndarray, height_m: float | np.ndarray = 0.0) -> np.ndarray:
        """Where the rays through image pixels meet the horizontal plane
        ``Y = height_m`` (one height, or one per pixel): world points,
        ``nan`` for rays that do not reach it in front of the camera (above
        the horizon, for the ground)."""
        d = self.rays(image)
        h = np.broadcast_to(np.asarray(height_m, dtype=np.float64), (len(d),))
        with np.errstate(divide="ignore", invalid="ignore"):
            s = (h - self.centre[1]) / d[:, 1]
        out = self.centre + s[:, None] * d
        return np.where((np.isfinite(s) & (s > 0))[:, None], out, np.nan)

    # --- descriptive angles ---------------------------------------------------

    @property
    def viewing_direction(self) -> np.ndarray:
        """Unit world direction of the optical axis."""
        return self.rotation[2]

    @property
    def pan_deg(self) -> float:
        """Heading of the optical axis: 0 looking straight across the pitch
        towards the top touchline (world ``-Z``), positive turned towards
        the right goal (``+X``)."""
        d = self.viewing_direction
        return math.degrees(math.atan2(d[0], -d[2]))

    @property
    def tilt_deg(self) -> float:
        """Angle of the optical axis below the horizontal (positive looking down)."""
        return math.degrees(math.asin(float(np.clip(-self.viewing_direction[1], -1, 1))))

    @property
    def roll_deg(self) -> float:
        """Rotation about the optical axis: the angle by which the image's
        right-hand side is lower than its left, so a level camera has 0 and
        a positive roll makes the horizon rise to the right in the image."""
        right = self.rotation[0]  # the image x axis, in world coordinates
        return math.degrees(math.asin(float(np.clip(-right[1], -1, 1))))

    @property
    def fov_deg(self) -> tuple[float, float]:
        """Horizontal and vertical field of view."""
        return (math.degrees(2 * math.atan(self.width / 2 / self.focal_px)),
                math.degrees(2 * math.atan(self.height / 2 / self.focal_px)))


def look_at(centre: np.ndarray, target: np.ndarray, focal_px: float, width: int, height: int,
            roll_deg: float = 0.0, lens_k: float = 0.0) -> Camera:
    """A camera at ``centre`` aimed at ``target``, level apart from
    ``roll_deg`` (see :attr:`Camera.roll_deg`). For tests and synthetic views."""
    centre, target = np.asarray(centre, dtype=np.float64), np.asarray(target, dtype=np.float64)
    z = target - centre
    z /= np.linalg.norm(z)
    x = np.cross(z, UP)  # image right: horizontal, to the right of the view
    x /= np.linalg.norm(x)
    y = np.cross(z, x)    # image down
    r = np.vstack([x, y, z])
    if roll_deg:
        # Rotating the camera about its own z axis: positive lowers the right side.
        a = math.radians(roll_deg)
        spin = np.array([[math.cos(a), math.sin(a), 0.0], [-math.sin(a), math.cos(a), 0.0], [0.0, 0.0, 1.0]])
        r = spin @ r
    return Camera(float(focal_px), r, centre, width, height, lens_k)

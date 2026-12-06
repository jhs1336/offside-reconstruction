"""The coordinate frames of the project, and the conversions between them.

Every reconstructed object starts in one of these frames and ends in the
**world** frame, which is the 3D scene's:

``image``
    Frame pixels ``(u, v)``, continuous, from the top-left corner of the
    video frame, the lens's distortion included: where detections, 2D
    landmarks, masks and the ball are found.
``undistorted``
    The same pixels with the lens removed: the pinhole image ``K [R | t] P``.
``camera``
    OpenCV camera axes in metres: ``x`` to the right of the image, ``y``
    down, ``z`` along the viewing direction, origin at the camera centre.
    A learned body model's mesh comes out in it (after its own axis flip,
    :data:`MHR_TO_CAMERA`), with a translation the model guessed.
``body_model``
    A body model's posed mesh about its own origin, in camera axes, before
    any translation: approach C's fitted body (``world = pivot + scale R
    (body - body_pivot)``).
``world``
    Pitch metres, right-handed: ``x`` along the length from the left goal
    line, ``y`` up from the pitch, ``z`` across the width from the top
    (far) touchline. The camera centre ``C`` and rotation ``R`` (world to
    camera axes) of the calibration tie it to ``camera``: a world point
    ``P`` is at ``R (P - C)`` in camera axes.
``pitch``
    The pitch plane, ``(x, z)`` metres: the world point ``(x, 0, z)``. A
    ground position is the pitch point under an object.

A point at a known height above the pitch, seen at a pixel, is where the
pixel's ray meets the plane ``y = height``; a point known to stand over a
pitch point is where its ray meets the vertical plane through that pitch
point facing the camera. Both need the full camera
(``calibration.camera_model``).

These functions are the one place the conversions are written; the rest
of the project calls them rather than redoing the algebra.
"""

from __future__ import annotations

import math
from typing import Literal

import numpy as np

from backend.vision.calibration.camera_model.camera import Camera

CoordinateFrame = Literal["image", "undistorted", "camera", "body_model", "world", "pitch"]
COORDINATE_FRAMES: tuple[CoordinateFrame, ...] = ("image", "undistorted", "camera", "body_model", "world", "pitch")

#: World ``y`` is up.
UP = np.array([0.0, 1.0, 0.0])
#: OpenCV camera axes from the MHR body model's (``x`` right, ``y`` up,
#: ``z`` towards the camera): the flip SAM 3D Body's head applies.
MHR_TO_CAMERA = np.diag([1.0, -1.0, -1.0])


def _points(points, width: int) -> np.ndarray:
    return np.asarray(points, np.float64).reshape(-1, width)


# --- pitch and world ----------------------------------------------------------


def pitch_to_world(pitch, height_m=0.0) -> np.ndarray:
    """Pitch points ``(N, 2)`` at heights above the pitch (one, or one each)
    to world points ``(N, 3)``."""
    pitch = _points(pitch, 2)
    h = np.broadcast_to(np.asarray(height_m, np.float64), (len(pitch),))
    return np.column_stack([pitch[:, 0], h, pitch[:, 1]])


def world_to_pitch(world) -> np.ndarray:
    """The pitch point under each world point: ``(N, 2)``."""
    return _points(world, 3)[:, [0, 2]].copy()


def height_above_pitch(world) -> np.ndarray:
    return _points(world, 3)[:, 1].copy()


# --- camera and world ---------------------------------------------------------


def camera_to_world(camera: Camera, points) -> np.ndarray:
    """Camera-frame points to world points: ``C + R^T p``."""
    return camera.centre + camera_vectors_to_world(camera, points)


def world_to_camera(camera: Camera, world) -> np.ndarray:
    """World points to camera-frame points: ``R (P - C)``."""
    return camera.to_camera(world)


def camera_vectors_to_world(camera: Camera, vectors) -> np.ndarray:
    """Directions or offsets in camera axes to world axes: ``R^T v`` (no
    translation)."""
    return _points(vectors, 3) @ camera.rotation


def camera_rotation_to_world(camera: Camera, rotation) -> np.ndarray:
    """A rotation that maps into camera axes, composed so that it maps into
    world axes: ``R^T M`` (``(3, 3)`` or ``(N, 3, 3)``)."""
    return camera.rotation.T @ np.asarray(rotation, np.float64)


def world_rotation_to_camera(camera: Camera, rotation) -> np.ndarray:
    """The reverse of :func:`camera_rotation_to_world`: ``R M``."""
    return camera.rotation @ np.asarray(rotation, np.float64)


# --- image and world ----------------------------------------------------------


def world_to_image(camera: Camera, world) -> np.ndarray:
    """World points to frame pixels (lens included); ``nan`` behind the camera."""
    return camera.project(world)[0]


def image_rays(camera: Camera, image) -> np.ndarray:
    """Unit world directions of the rays through frame pixels, from the
    camera centre."""
    return camera.rays(image)


def image_to_world_at_height(camera: Camera, image, height_m=0.0) -> np.ndarray:
    """World points seen at frame pixels and known to be ``height_m`` above
    the pitch (one height, or one each): where each ray meets the plane
    ``y = height``. ``nan`` where it does not, in front of the camera."""
    return camera.to_plane(image, height_m)


def image_to_world_over(camera: Camera, image, pitch) -> np.ndarray:
    """World points seen at frame pixels and known to stand over pitch
    points (a foot in the air above a known spot): where each ray meets the
    vertical plane through its pitch point that faces the camera, so the
    point's sideways offset across the view does not matter."""
    image, pitch = _points(image, 2), _points(pitch, 2)
    rays = camera.rays(image)
    point = pitch_to_world(pitch)
    normal = point - camera.centre
    normal[:, 1] = 0.0
    normal /= np.linalg.norm(normal, axis=1, keepdims=True)
    with np.errstate(invalid="ignore", divide="ignore"):
        s = np.einsum("ij,ij->i", point - camera.centre, normal) / np.einsum("ij,ij->i", rays, normal)
    return camera.centre + s[:, None] * rays


def image_to_pitch(camera: Camera, image, height_m=0.0) -> np.ndarray:
    """The pitch point under points seen at frame pixels at ``height_m``."""
    return world_to_pitch(image_to_world_at_height(camera, image, height_m))


# --- orientation --------------------------------------------------------------


def facing_deg(forward) -> float | None:
    """Heading of a world direction on the pitch: 0° towards ``+x`` (the
    right goal), 90° towards ``+z`` (the near touchline). ``None`` for a
    (nearly) vertical direction."""
    f = np.asarray(forward, np.float64).reshape(3)
    if math.hypot(f[0], f[2]) <= 1e-6:
        return None
    return math.degrees(math.atan2(f[2], f[0])) % 360


def facing_vector(deg: float) -> np.ndarray:
    """The horizontal unit world direction of a heading (:func:`facing_deg`)."""
    a = math.radians(deg)
    return np.array([math.cos(a), 0.0, math.sin(a)])

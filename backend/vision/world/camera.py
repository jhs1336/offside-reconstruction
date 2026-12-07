"""The recording camera in the world: the calibration's camera as an object
of the scene, and what it sees.

``world_camera`` gives its pose (centre ``C``, rotation ``R``), its axes
as world directions, its intrinsics and lens, its pan, tilt and roll, and
its frustum: the rays through the frame's corners and the part of the
pitch plane inside the frame (its footprint). With these a renderer can
draw the camera in the scene and look through it: a virtual camera at
``C`` turned by ``R``, with the focal length and principal point of the
frame and the lens applied after, renders the scene as the video sees it
(``WorldCamera`` gives the formulas).
"""

from __future__ import annotations

import numpy as np

from backend.vision.calibration.camera_model.camera import Camera
from backend.vision.calibration.models import PitchDimensions

from .frames import image_rays, image_to_world_at_height
from .models import CameraFrustum, Point2, Vector3, WorldCamera

#: The footprint is cut to the pitch and this much round it.
FOOTPRINT_MARGIN_M = 15.0
#: Samples along each edge of the frame's border.
BORDER_SAMPLES = 24
#: Rays above the horizon (or meeting the pitch further away than this)
#: are followed this far, horizontally, before the cut.
FAR_M = 2000.0
#: The rotation is kept to 1e-7: a virtual camera that looks through it
#: lands within a hundredth of a pixel of the calibration.
ROTATION_DIGITS = 7


def _v3(v, digits: int = 4) -> Vector3:
    return tuple(round(float(x), digits) for x in np.asarray(v, np.float64).reshape(3))  # type: ignore[return-value]


def _p2(v) -> Point2:
    return tuple(round(float(x), 4) for x in np.asarray(v, np.float64).reshape(2))  # type: ignore[return-value]


def frame_corners(camera: Camera) -> np.ndarray:
    """The frame's corners in pixels: top-left, top-right, bottom-right, bottom-left."""
    w, h = float(camera.width), float(camera.height)
    return np.array([[0.0, 0.0], [w, 0.0], [w, h], [0.0, h]])


def frame_border(camera: Camera, samples: int = BORDER_SAMPLES) -> np.ndarray:
    """Points round the frame's border, clockwise from the top-left corner."""
    corners = frame_corners(camera)
    t = np.linspace(0.0, 1.0, samples, endpoint=False)[:, None]
    return np.vstack([corners[i] + t * (corners[(i + 1) % 4] - corners[i]) for i in range(4)])


def _clip(polygon: list[np.ndarray], lo: np.ndarray, hi: np.ndarray) -> list[np.ndarray]:
    """Sutherland-Hodgman: a polygon cut to the rectangle ``lo``-``hi``."""
    out = polygon
    for axis in (0, 1):
        for bound, keep_below in ((lo[axis], False), (hi[axis], True)):
            if not out:
                return out

            def inside(p: np.ndarray, axis=axis, bound=bound, keep_below=keep_below) -> bool:
                return p[axis] <= bound if keep_below else p[axis] >= bound

            src, out = out, []
            for i, cur in enumerate(src):
                prev = src[i - 1]
                if inside(cur):
                    if not inside(prev):
                        out.append(_cross(prev, cur, axis, bound))
                    out.append(cur)
                elif inside(prev):
                    out.append(_cross(prev, cur, axis, bound))
    return out


def _cross(a: np.ndarray, b: np.ndarray, axis: int, bound: float) -> np.ndarray:
    t = (bound - a[axis]) / (b[axis] - a[axis])
    return a + t * (b - a)


def footprint(camera: Camera, dims: PitchDimensions, margin_m: float = FOOTPRINT_MARGIN_M) -> tuple[list[np.ndarray], bool]:
    """The pitch plane inside the frame, cut to the pitch and ``margin_m``
    round it, and whether the horizon crosses the frame. Each border
    pixel's ray meets the pitch plane, or (above the horizon) is followed
    horizontally to ``FAR_M``, which lies beyond the cut."""
    border = frame_border(camera)
    hits = image_to_world_at_height(camera, border, 0.0)
    rays = image_rays(camera, border)
    centre = np.array([camera.centre[0], camera.centre[2]])
    above = ~np.isfinite(hits).all(axis=1)
    points = []
    for hit, ray, up in zip(hits, rays, above):
        flat = np.array([ray[0], ray[2]])
        if up or np.hypot(*(hit[[0, 2]] - centre)) > FAR_M:
            norm = np.linalg.norm(flat)
            points.append(centre + FAR_M * flat / norm if norm > 1e-9 else centre)
        else:
            points.append(hit[[0, 2]])
    lo = np.array([-margin_m, -margin_m])
    hi = np.array([dims.length + margin_m, dims.width + margin_m])
    return _clip(points, lo, hi), bool(above.any())


def camera_frustum(camera: Camera, dims: PitchDimensions) -> CameraFrustum:
    corners = frame_corners(camera)
    rays = image_rays(camera, corners)
    hits = image_to_world_at_height(camera, corners, 0.0)
    poly, horizon = footprint(camera, dims)
    return CameraFrustum(
        corner_rays=[_v3(r) for r in rays],
        corner_pitch_m=[_p2(h[[0, 2]]) if np.isfinite(h).all() else None for h in hits],
        footprint_m=[_p2(p) for p in poly], footprint_margin_m=FOOTPRINT_MARGIN_M, horizon_in_frame=horizon)


def world_camera(camera: Camera, dims: PitchDimensions | None = None) -> WorldCamera:
    """The calibration's camera in the world: its pose, its axes as world
    directions, where its optical axis meets the pitch, its intrinsics and
    lens, and (with the pitch's ``dims``) its frustum."""
    r = camera.rotation
    target = image_to_world_at_height(camera, np.array([camera.principal_point]), 0.0)[0]
    return WorldCamera(
        position_m=_v3(camera.centre), rotation_world_to_camera=tuple(_v3(row, ROTATION_DIGITS) for row in r),
        forward=_v3(r[2], ROTATION_DIGITS), up=_v3(-r[1], ROTATION_DIGITS), right=_v3(r[0], ROTATION_DIGITS),
        target_m=_v3(target) if np.isfinite(target).all() else None,
        focal_px=round(float(camera.focal_px), 3), image_width=camera.width, image_height=camera.height,
        lens_k=float(camera.lens_k), fov_deg=tuple(round(v, 3) for v in camera.fov_deg),
        principal_point_px=_p2(camera.principal_point),
        pan_deg=round(camera.pan_deg, 3), tilt_deg=round(camera.tilt_deg, 3), roll_deg=round(camera.roll_deg, 3),
        frustum=camera_frustum(camera, dims) if dims is not None else None)


__all__ = ["FOOTPRINT_MARGIN_M", "camera_frustum", "footprint", "frame_border", "frame_corners", "world_camera"]

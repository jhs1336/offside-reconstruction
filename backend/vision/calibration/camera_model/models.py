"""The fitted camera as the API returns and stores it.

World axes (see ``camera``): ``X`` along the pitch length from the left
goal line, ``Y`` up, ``Z`` across the width from the top touchline, in
metres. A pitch point ``(x, z)`` is world ``(x, 0, z)``. Image pixels
``(u, v)`` are continuous, from the top-left corner of the frame.

A world point ``P`` maps to the image as ``distort(K [R | t] P)``, where
``distort`` is the one-coefficient division model about the frame centre
(``lens``), and :func:`camera_of` rebuilds a :class:`~.camera.Camera` that
does it.
"""

from __future__ import annotations

from typing import Literal

import numpy as np
from pydantic import BaseModel, ConfigDict

from ..models import Matrix3, ProjectedMarking
from .camera import Camera

Vector3 = tuple[float, float, float]


class _Model(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")


class CameraIntrinsics(_Model):
    focal_px: float
    #: Assumed at the frame centre.
    principal_point: tuple[float, float]
    #: Assumed: no skew, square pixels.
    skew: float = 0.0
    pixel_aspect: float = 1.0
    #: ``K``.
    matrix: Matrix3
    #: Horizontal and vertical field of view.
    fov_deg: tuple[float, float]


class LensDistortion(_Model):
    """The division model: ``undistorted = c + (p - c) / (1 + k r^2)`` with
    ``r = |p - c| / radius``."""

    model: Literal["division"] = "division"
    k: float
    centre: tuple[float, float]
    #: Half the frame diagonal, which normalises ``r``.
    radius_px: float


class CameraPose(_Model):
    #: ``R``: world axes to camera axes (OpenCV: x right, y down, z forward).
    rotation_world_to_camera: Matrix3
    #: ``t = -R C``.
    translation: Vector3
    #: ``C``, the camera centre in world metres: along the pitch, height,
    #: across the pitch.
    position_m: Vector3
    #: Heading of the optical axis: 0 looking straight across towards the
    #: top touchline, positive turned towards the right goal.
    pan_deg: float
    #: Angle below the horizontal.
    tilt_deg: float
    #: Positive when the image's right-hand side is lower than its left.
    roll_deg: float


class CameraUncertainty(_Model):
    """One-sigma uncertainties, from the fit's covariance."""

    #: Of the focal length, as a fraction of it.
    focal_relative: float
    fov_deg: float
    position_m: Vector3
    pan_deg: float
    tilt_deg: float
    roll_deg: float
    #: Where the visible pitch lands in the image, and where the top of a
    #: 1.8 m vertical lands relative to its foot, anywhere on the visible
    #: pitch (90th percentile, px). ``None`` when too little is visible.
    ground_px: float | None
    height_px: float | None
    #: The parameter covariance itself, in the order of ``parameters``:
    #: ``log_focal`` (relative to the fitted focal length), a rotation
    #: vector about the fitted rotation (``rot_*``, radians, applied on the
    #: camera side: ``R' = exp(rot) R``), the centre (``centre_*``, m), and
    #: ``lens_k``, ``d_length`` and ``d_width`` when fitted.
    parameters: list[str]
    covariance: list[list[float]]


class CameraClick(_Model):
    """How the camera treats one landmark a user clicked."""

    landmark_id: str
    u: float
    v: float
    #: Where the camera puts the landmark; ``None`` when behind it.
    fitted_u: float | None = None
    fitted_v: float | None = None
    image_error_px: float | None


class CameraQuality(_Model):
    #: ``good``: positions on and above the pitch can be used as they are.
    #: ``usable``: usable, with the uncertainty shown. ``poor``: do not
    #: rely on heights above the pitch.
    rating: Literal["good", "usable", "poor"]
    #: RMS distance of the classical line points to their markings, and of
    #: the network's goal-frame points to the posts and crossbars (px).
    ground_rms_px: float | None
    goal_rms_px: float | None
    #: Goal posts and crossbars the fit used (semantic class IDs).
    goal_structures: list[str]
    #: How far the camera's view of the ground is from the free homography
    #: (90th percentile over the visible pitch, px); ``None`` when there is
    #: none to compare with.
    homography_agreement_px: float | None
    clicks: list[CameraClick] = []


class CameraModel(_Model):
    status: Literal["ok", "failed"]
    image_width: int
    image_height: int
    intrinsics: CameraIntrinsics | None = None
    lens: LensDistortion | None = None
    pose: CameraPose | None = None
    #: ``K [R | t]`` (3x4), world to undistorted image.
    projection_matrix: list[list[float]] | None = None
    uncertainty: CameraUncertainty | None = None
    quality: CameraQuality | None = None
    #: ``measured``: the frame determined the focal length; ``prior``: the
    #: view has too little perspective and a typical broadcast value
    #: decided it; ``given``: it was supplied.
    focal_source: Literal["measured", "prior", "given"] | None = None
    #: Where the first estimate came from (see ``intrinsics``), and every
    #: estimate that was available.
    focal_start: Literal["given", "homography", "vertical", "prior"] | None = None
    focal_candidates: dict[str, float] = {}
    #: ``frame`` when this frame determined the position, ``other_frames``
    #: when other calibrations of the same camera mostly did.
    position_source: Literal["frame", "other_frames"] | None = None
    #: What the fit used: ``ground markings``, ``goal frame``, ``clicks``,
    #: ``camera position from other frames``.
    evidence: list[str] = []
    #: What it assumed about the camera.
    assumptions: list[str] = []
    warnings: list[str] = []
    #: The goal posts and crossbars drawn through the camera (marking IDs
    #: are the semantic goal-frame classes), for checking the camera by eye.
    #: Left out of stored calibrations.
    projected_goal_frames: list[ProjectedMarking] = []


ASSUMPTIONS = (
    "Square pixels and no skew.",
    "The principal point is at the frame centre.",
    "The lens bends lines radially about the frame centre (one coefficient).",
)


def camera_of(model: CameraModel) -> Camera:
    """The :class:`~.camera.Camera` a stored model describes."""
    if model.status != "ok" or model.intrinsics is None or model.pose is None or model.lens is None:
        raise ValueError("The camera model has no camera.")
    return Camera(model.intrinsics.focal_px, np.array(model.pose.rotation_world_to_camera),
                  np.array(model.pose.position_m), model.image_width, model.image_height, model.lens.k)

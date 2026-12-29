"""Ground positions: where each person stands on the pitch, and how surely.

Coordinates:

- image: source pixels ``(u, v)`` from the top-left corner of the frame,
  as the detections;
- pitch: metres on the ground ``(x, z)``, ``x`` along the length from the
  left goal line, ``z`` across from the top touchline (the calibration's
  frame);
- world: ``(x, y, z)`` with ``y`` the height above the pitch (the camera
  model's frame), for feet off the ground.

A person's **ground position** (``GroundPosition.pitch_m``) is the
horizontal ground projection of their support: midway between the feet
when both stand on the pitch, under the one foot when only one is seen,
and, while airborne, the point under the body found from where they took
off and landed. A foot's own position (``FootPosition``) is kept apart:
``pitch_m`` is the ground under it and ``world_m`` the foot itself, which
is above ``pitch_m`` when the foot is off the ground.
"""

from __future__ import annotations

from datetime import datetime
from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field

SCHEMA_VERSION = 1

Point2 = tuple[float, float]
Vector3 = tuple[float, float, float]
Side = Literal["left", "right"]

#: How a ground position was found:
#: ``feet``: the foot keypoints (``feet_count`` of them seen);
#: ``temporal``: interpolated along the person's track from frames where
#: the feet were seen (or the take-off and landing, for a jump);
#: ``hips``: the hips, at their usual height above the feet;
#: ``mask``: the lowest part of the person's segmentation mask;
#: ``box``: the bottom centre of the box, the last resort.
#: Without the feet, whichever of hips, mask and box is predicted surest.
GroundMethod = Literal["feet", "temporal", "mask", "hips", "box"]
Confidence = Literal["high", "medium", "low"]


class _Model(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")


class PoseModelInfo(_Model):
    architecture: str
    weights: str
    weights_sha256: str | None = None
    trained_on: str
    #: Network input (height, width).
    input_size: tuple[int, int]
    device: str
    half_precision: bool
    flip_test: bool
    #: Keypoint names, in the order of every ``PersonPose.points``.
    keypoints: list[str]


class PersonPose(_Model):
    #: The detection's ID (``det_000``).
    id: str
    #: One ``(u, v, confidence)`` per keypoint, in ``PoseModelInfo.keypoints``
    #: order; confidence is the heatmap peak, about 0 (unseen) to 1.
    points: list[tuple[float, float, float]]


class FootPosition(_Model):
    side: Side
    #: The foot's keypoints seen clearly enough to use.
    keypoints: list[str]
    #: Where the foot meets (or would meet) the pitch in the image: its
    #: ground point drawn through the calibration.
    image: Point2
    #: The pitch under the foot.
    pitch_m: Point2
    #: The foot's sole in the world: ``y`` is its height above the pitch,
    #: 0 when it stands on it, ``None`` when not known (one frame, a
    #: calibration without a camera).
    world_m: Vector3 | None = None
    #: ``True`` on the pitch, ``False`` off it (``height_m`` up), ``None``
    #: when one frame cannot tell.
    planted: bool | None = None
    height_m: float | None = None


class GroundPosition(_Model):
    #: The detection's ID, for one frame; for tracks, see ``TrackGroundPosition``.
    id: str
    method: GroundMethod
    #: Where the person meets the pitch in the image (source px): the
    #: ground position drawn through the calibration.
    image: Point2
    #: The horizontal ground projection, pitch metres.
    pitch_m: Point2
    #: Its one-sigma covariance (m^2, ``x`` then ``z``), from the method's
    #: measured error (docs/experiments/ground-positions.md) and how far
    #: away the person is.
    covariance_m2: tuple[tuple[float, float], tuple[float, float]]
    #: Square root of the covariance's larger eigenvalue (m): the
    #: one-sigma error in the worst direction (usually along the view).
    uncertainty_m: float
    #: ``high``: both feet seen; ``medium``: one foot, the hips, the mask,
    #: or a gap filled along the track (within 0.5 m one-sigma); ``low``:
    #: the box, or a long gap.
    confidence: Confidence
    #: Feet seen (0, 1 or 2).
    feet_count: int = 0
    feet: list[FootPosition] = []
    #: Off the ground (found along a track; one frame cannot tell).
    airborne: bool | None = None
    #: The lower foot's height above the pitch while airborne (m).
    airborne_height_m: float | None = None
    #: The chance that they are off the ground, when it is not negligible, and how
    #: much further from the camera a person in the air looks than they are (pitch
    #: metres): where ``pitch_m`` would be off by if ``airborne`` is wrong. The
    #: covariance has it in already.
    airborne_probability: float | None = None
    airborne_shift_m: Point2 | None = None
    notes: list[str] = []


class ProjectionInfo(_Model):
    #: ``camera``: the full camera (heights above the pitch are exact);
    #: ``homography``: the ground mapping alone, heights approximated from
    #: the local image scale.
    kind: Literal["camera", "homography"]
    #: The camera centre in world metres, when there is a camera.
    camera_position_m: Vector3 | None = None


class ContactSettingsInfo(_Model):
    """The settings used, for provenance (``contact.ContactSettings``)."""

    values: dict


class FrameGroundPositions(_Model):
    schema_version: Literal[1] = SCHEMA_VERSION
    created_at: datetime
    width: int
    height: int
    pose_model: PoseModelInfo
    projection: ProjectionInfo
    settings: ContactSettingsInfo
    poses: list[PersonPose]
    positions: list[GroundPosition]
    warnings: list[str] = []
    elapsed_s: Annotated[float, Field(ge=0)]

    def of(self, detection_id: str) -> GroundPosition | None:
        return next((p for p in self.positions if p.id == detection_id), None)


class TrackGroundPosition(_Model):
    track_id: int
    frame_index: int
    time_s: float
    position: GroundPosition


class AirborneSpan(_Model):
    """One jump of one tracked person."""

    track_id: int
    #: Last frame on the ground before it and first frame back on it.
    take_off_frame: int
    landing_frame: int
    duration_s: float
    #: The lower foot's highest point above the pitch (m).
    peak_height_m: float
    take_off_m: Point2
    landing_m: Point2


class TrackGroundPositions(_Model):
    schema_version: Literal[1] = SCHEMA_VERSION
    created_at: datetime
    width: int
    height: int
    pose_model: PoseModelInfo
    settings: ContactSettingsInfo
    #: Frames with a calibration (a camera from the camera track).
    calibrated_frames: int
    frames: int
    positions: list[TrackGroundPosition]
    airborne: list[AirborneSpan] = []
    warnings: list[str] = []
    elapsed_s: Annotated[float, Field(ge=0)]

    def at(self, frame_index: int) -> list[TrackGroundPosition]:
        return [p for p in self.positions if p.frame_index == frame_index]

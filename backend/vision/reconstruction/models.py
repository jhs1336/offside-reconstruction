"""Stored 3D body reconstructions of a frame's people.

The meshes themselves are in a binary glTF file beside the record
(``glb``); the record says what made them, where each body was put and
how well it agrees with the frame. Coordinates: world metres (``x`` along
the length, ``y`` up, ``z`` across) and frame pixels (``u, v`` from the
top-left corner, lens included).

``approach`` names the reconstruction style. ``appearance`` (approach A)
is a learned body model's mesh, placed on the pitch through the
calibration: realistic, but its pose and proportions are the model's
guess where the frame does not show them.
"""

from __future__ import annotations

from datetime import datetime
from typing import Literal

from pydantic import BaseModel, ConfigDict

SCHEMA_VERSION = 1

Approach = Literal["appearance"]
Point2 = tuple[float, float]
Vector3 = tuple[float, float, float]


class _Model(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")


class BodyModelInfo(_Model):
    name: str
    weights: str
    licence: str
    #: The parametric body the mesh is of (MHR: Meta's Momentum Human Rig).
    body_model: str
    device: str
    vertices: int
    faces: int
    #: The checkpoint takes a mask prompt.
    uses_mask: bool
    #: The checkpoint's own limit on keypoint clicks (0: no prompts).
    max_clicks: int


class PromptInfo(_Model):
    mode: Literal["none", "worst", "all"]
    #: The most clicks a person could get (``all``: every candidate landmark).
    max_clicks: int
    min_confidence: float
    stop_fraction: float
    #: The 2D landmarks' model (``pose_landmarks.json``), when there were any.
    landmark_model: str | None = None


class BodyPlacement(_Model):
    #: ``contact``: scaled along the camera's rays until the lowest point
    #: touches the pitch; ``anchored``: the model's own size, feet on the
    #: ground position (``reconstruction.placement``).
    mode: Literal["contact", "anchored"]
    #: Scale about the camera centre (1: the model's own size and depth).
    scale: float
    #: The scale ground contact needs; its distance from 1 is how far off
    #: the model's own depth was.
    contact_scale: float | None
    stature_m: float
    #: The model's own estimate of the person's standing height.
    model_stature_m: float
    #: The feet's horizontal centre.
    support_pitch_m: Point2
    #: The person's ground position (``ground_positions.json``), when known.
    ground_pitch_m: Point2 | None
    #: How that position was found (``feet``, ``hips``, ``mask``, ``box``,
    #: ``clicked``...), when known.
    ground_method: str | None = None
    ground_offset_m: float | None
    #: Height of the lowest point above the pitch.
    lowest_m: float
    #: Angle of the feet-to-neck line from the vertical (degrees).
    lean_deg: float | None


class LandmarkError(_Model):
    name: str
    error_px: float
    clicked: bool


class Reprojection(_Model):
    """The body's keypoints projected into the frame against the 2D landmarks."""

    count: int
    median_px: float | None
    #: ``median_px`` over the box height.
    median_fraction: float | None
    unclicked_count: int
    unclicked_median_px: float | None
    errors: list[LandmarkError]


class PersonBody(_Model):
    #: The detection's ID (``det_000``).
    key: str
    class_name: str
    #: The mesh's name in the glTF file (the key).
    mesh: str
    box: tuple[float, float, float, float]
    #: Landmarks given to the model as clicks, in order.
    clicks: list[str]
    #: Why no clicks were given, when none were.
    prompt_note: str | None = None
    #: The refined mask was given to the model.
    masked: bool
    placement: BodyPlacement
    reprojection: Reprojection
    #: IoU of the mesh drawn into the frame and the refined mask (nearer
    #: people's pixels left out); ``None`` without a mask.
    silhouette_iou: float | None
    #: Canonical landmarks (``pose.landmarks``) of the body: world points,
    #: and the same projected into the frame; ``None`` where the body
    #: model has no such point (the top of the head).
    keypoints_world: list[Vector3 | None]
    keypoints_image: list[Point2 | None]
    #: The body model's parameters, for fitting later.
    params: dict[str, list[float]]
    notes: list[str] = []


class SkippedPerson(_Model):
    key: str
    reason: str


class FrameBodies(_Model):
    schema_version: int = SCHEMA_VERSION
    approach: Approach
    created_at: datetime
    width: int
    height: int
    model: BodyModelInfo
    prompts: PromptInfo
    #: The placement asked for (a person can fall back to the other; see
    #: their ``placement.mode``).
    placement: Literal["contact", "anchored"]
    people: list[PersonBody]
    skipped: list[SkippedPerson] = []
    #: Canonical landmark names, in the order of ``keypoints_world``.
    landmarks: list[str]
    elapsed_s: float

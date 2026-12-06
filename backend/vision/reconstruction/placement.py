"""Putting a body estimated in the camera's frame onto the pitch.

A single-image body model returns a mesh in its camera's frame: vertices
around the body's root plus a translation (``pred_cam_t``). That
translation is **not** a pitch position. The model only sees a crop; it
guesses the body's size from a prior over people, and its depth follows
from that guess: a body twice as big twice as far away looks the same.
What the image does fix, given the calibrated camera, is the direction of
every point from the camera.

So the mesh is first turned into the world through the calibration (the
camera's rotation and centre), and then moved along that one free
direction, scaling about the camera centre. Every scale ``s`` reprojects
onto the same pixels; it is chosen by one of:

- ``contact``: the scale at which the body's lowest point touches the
  pitch (or sits at the airborne height ground positions measured along
  the track). This keeps the body exactly where the image shows it and
  makes its size follow: the implied stature is ``s`` times the model's.
  An error of a few pixels at the feet changes the scale by well under
  one per cent at broadcast distances, but a body that is really off the
  ground (and not known to be) comes out too far and too big.
- ``anchored``: the model's own size (``s = 1``), moved so that its feet
  stand on the person's ground position (``ground_positions``), the lowest
  point on the pitch. This keeps the model's proportions and the
  pipeline's position, and lets the reprojection drift by the difference.

Orientation always comes from the camera frame: the mesh is rotated by the
inverse of the calibration's rotation, so its lean and facing are the ones
the model saw, in pitch axes. Neither mode corrects it.

Coordinates: the world frame of ``calibration.camera_model.camera`` (``x``
along the length, ``y`` up, ``z`` across, metres) and OpenCV camera axes
(``x`` right, ``y`` down, ``z`` forward), which is what SAM 3D Body's
outputs use after its own axis flip.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Literal

import numpy as np

from backend.vision.calibration.camera_model.camera import Camera
from backend.vision.world.frames import camera_vectors_to_world, world_to_pitch
from backend.vision.world.transform import Similarity

from .mhr import MHR_INDEX, SUPPORT

PlacementMode = Literal["contact", "anchored"]
PLACEMENT_MODES: tuple[PlacementMode, ...] = ("contact", "anchored")

#: Statures outside this range (m) mean the scale is wrong: the body was
#: off the ground, or its pose (its feet) is wrong. Adult footballers are
#: about 1.60 to 2.00 m; the margin allows for crouching and the model.
STATURE_RANGE_M = (1.45, 2.15)


@dataclass(frozen=True)
class GroundAnchor:
    """Where the pipeline puts the person (``ground_positions``)."""

    #: Horizontal ground projection, pitch ``(x, z)`` metres.
    pitch_m: tuple[float, float]
    #: The lower foot's height above the pitch when known to be airborne.
    airborne_height_m: float | None = None


@dataclass(frozen=True)
class CameraFrameBody:
    """One body as the model returned it, in the camera frame (metres)."""

    #: ``(V, 3)``: vertices, translation included.
    vertices: np.ndarray
    #: ``(70, 3)``: MHR70 keypoints, translation included.
    keypoints: np.ndarray
    #: Height of the same body standing in the rest pose (m).
    rest_height_m: float


@dataclass(frozen=True)
class PlacedBody:
    mode: PlacementMode
    #: ``(V, 3)`` and ``(70, 3)``, world metres.
    vertices: np.ndarray
    keypoints: np.ndarray
    #: Scale applied about the camera centre (1 = the model's own size and depth).
    scale: float
    #: The scale ``contact`` would use: how far the model's own depth is
    #: from the image-consistent one on the pitch (``None`` when the body
    #: is not below the camera).
    contact_scale: float | None
    #: The model's rest-pose height times ``scale``.
    stature_m: float
    #: The feet's horizontal centre (ankles, heels, toes), pitch metres.
    support_pitch_m: tuple[float, float]
    #: Height of the lowest vertex above the pitch.
    lowest_m: float
    #: Angle between the feet-to-neck line and the vertical (degrees).
    lean_deg: float
    #: Horizontal distance from ``support_pitch_m`` to the ground position.
    ground_offset_m: float | None
    #: Camera-frame points to these world points: the calibration's
    #: rotation and centre, the scale about the centre, then ``shift``.
    to_world: Similarity = field(default_factory=Similarity)
    #: The translation ``anchored`` added after scaling (zero for ``contact``).
    shift: np.ndarray = field(default_factory=lambda: np.zeros(3))
    notes: tuple[str, ...] = field(default_factory=tuple)


def contact_scale(camera: Camera, body: CameraFrameBody, height_m: float = 0.0) -> float | None:
    """The scale about the camera centre that puts the body's lowest vertex
    at ``height_m`` above the pitch, or ``None`` when no vertex is below
    the camera (the body cannot reach that height on its rays)."""
    lowest = float(camera_vectors_to_world(camera, body.vertices)[:, 1].min())
    drop = height_m - float(camera.centre[1])
    if lowest >= -1e-9 or drop >= 0:
        return None
    return drop / lowest


def _lean_deg(keypoints: np.ndarray) -> float:
    feet = keypoints[list(SUPPORT)].mean(axis=0)
    axis = keypoints[MHR_INDEX["neck"]] - feet
    norm = float(np.linalg.norm(axis))
    if norm < 1e-6:
        return float("nan")
    return math.degrees(math.acos(float(np.clip(axis[1] / norm, -1.0, 1.0))))


def place(camera: Camera, body: CameraFrameBody, mode: PlacementMode,
          anchor: GroundAnchor | None = None) -> PlacedBody:
    """The body on the pitch (see the module docstring). ``anchored``
    without an anchor, and ``contact`` with an implausible stature when an
    anchor exists, fall back to the other mode, saying so in ``notes``."""
    notes: list[str] = []
    height = anchor.airborne_height_m if anchor is not None and anchor.airborne_height_m is not None else 0.0
    s_contact = contact_scale(camera, body, height)
    if mode == "anchored" and anchor is None:
        notes.append("No ground position for this person: placed by ground contact instead.")
        mode = "contact"
    if mode == "contact":
        if s_contact is None:
            notes.append("The body does not reach the pitch along its rays (above the camera's horizon): "
                         "kept at the model's own depth.")
            scale = 1.0
        else:
            scale = s_contact
            stature = scale * body.rest_height_m
            if not STATURE_RANGE_M[0] <= stature <= STATURE_RANGE_M[1]:
                if anchor is not None:
                    notes.append(f"Ground contact implies a stature of {stature:.2f} m: placed at the ground "
                                 "position at the model's own size instead.")
                    mode = "anchored"
                else:
                    notes.append(f"Ground contact implies a stature of {stature:.2f} m (implausible): the body "
                                 "may be off the ground, or its feet wrong.")
    if mode == "anchored":
        scale = 1.0
    # Camera frame -> world, then along the rays (about the camera centre).
    to_world = Similarity.camera_to_world(camera).then(Similarity.scaling_about(camera.centre, scale))
    vertices = to_world.apply(body.vertices)
    keypoints = to_world.apply(body.keypoints)
    shift = np.zeros(3)
    if mode == "anchored":
        # Root alignment: the feet onto the ground position, the lowest point onto its height.
        assert anchor is not None
        support = _support(keypoints)
        shift = np.array([anchor.pitch_m[0] - support[0], height - vertices[:, 1].min(),
                          anchor.pitch_m[1] - support[1]])
        to_world = to_world.then(Similarity.translation_of(shift))
        vertices = vertices + shift
        keypoints = keypoints + shift
    support = _support(keypoints)
    offset = None if anchor is None else float(np.hypot(*(support - np.asarray(anchor.pitch_m))))
    return PlacedBody(
        mode=mode, vertices=vertices, keypoints=keypoints, scale=float(scale), contact_scale=s_contact,
        stature_m=float(scale * body.rest_height_m), support_pitch_m=(float(support[0]), float(support[1])),
        lowest_m=float(vertices[:, 1].min()), lean_deg=_lean_deg(keypoints), ground_offset_m=offset,
        to_world=to_world, shift=shift, notes=tuple(notes))


def _support(keypoints: np.ndarray) -> np.ndarray:
    """The feet's horizontal centre (ankles, heels, toes), pitch metres."""
    return world_to_pitch(keypoints[list(SUPPORT)]).mean(axis=0)

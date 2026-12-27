"""What the user corrected by hand in the offside calculation itself.

The people, the ball and the attack are corrected in the selection. These
are the corrections of what is worked out from them:

- the **second-last opponent**: one of the opponents in view, by name;
- **who counts** as an opponent: someone who left the pitch without the
  referee's leave does (on the line they crossed), someone off it with that
  leave does not;
- the **body part** a person is measured at: the reconstruction's own point
  of that part, or the point marked for it on the frame;
- the **boundary**: where the line is, whatever sets it.

(The reconstruction the people are measured on is the scene's.) Each
replaces one step, and the rest is worked out again from it.

**No correction makes the result more certain.** A chosen opponent keeps
their errors, and a boundary moved by hand keeps those of the calculated
one. A mark on the frame says where a part is across the view and nothing
of its distance from the camera: the part's reconstructed depth is kept,
and it counts as a landmark of medium confidence at best.
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass, field

import numpy as np

from ..calibration.camera_model.camera import Camera
from ..selection.models import Point2
from ..world.models import WorldObject
from .attack import AttackFrame
from .body_parts import EligibleBody, parts_of
from .models import BodyPart, EligiblePoint

#: A mark further than this (m) from where the person stands, along the
#: pitch or across it, or higher than this, is not on their body.
MARK_REACH_M = 2.5
MARK_HEIGHT_M = 3.5


@dataclass(frozen=True)
class MeasuredPart:
    """The body part someone is measured at, by the user's choice."""

    part: BodyPart
    #: Its most forward point, marked in the image (``None``: where the
    #: reconstruction has the part).
    image: Point2 | None = None


@dataclass(frozen=True)
class OffsideCorrections:
    second_last: str | None = None
    #: Opponents who count for the line, or do not, whatever their place says.
    counted: Mapping[str, bool] = field(default_factory=dict)
    parts: Mapping[str, MeasuredPart] = field(default_factory=dict)
    #: World ``x`` of the boundary.
    boundary_x_m: float | None = None
    #: The recording camera, which marks on the frame are placed through.
    camera: Camera | None = None


def marked_point(camera: Camera, image: Point2, near) -> np.ndarray | None:
    """The world point seen at ``image``, as far from the camera as
    ``near``: where the pixel's ray meets the upright plane through ``near``
    that faces the camera. A mark below the pitch is put on it."""
    near = np.asarray(near, np.float64)
    normal = (near - camera.centre) * [1.0, 0.0, 1.0]
    size = float(np.linalg.norm(normal))
    if size < 1e-6:
        return None
    ray = camera.rays(np.array([image], np.float64))[0]
    towards = float(ray @ normal) / size
    if towards <= 1e-6:
        return None
    point = camera.centre + size / towards * ray
    if point[1] < 0:
        point = camera.to_plane(np.array([image], np.float64), 0.0)[0]
    return point if np.isfinite(point).all() else None


def on_the_body(point: np.ndarray, stands: Point2) -> bool:
    """Whether a marked point can be part of someone standing there."""
    return math.hypot(point[0] - stands[0], point[2] - stands[1]) <= MARK_REACH_M and point[1] <= MARK_HEIGHT_M


def _reconstructed(placed: WorldObject, body: EligibleBody, frame: AttackFrame, part: BodyPart) -> EligiblePoint | None:
    """The most forward eligible point the reconstruction has of a part."""
    if body.source == "ground":
        return None
    labels = parts_of(placed, body.points)
    mine = np.array([k for k, (name, _) in enumerate(labels) if name == part], int)
    if len(mine) == 0:
        return None
    along = np.asarray(frame.attack_x(body.points[mine, 0]), np.float64)
    k = int(mine[np.argmax(along)])
    return EligiblePoint(world_m=tuple(round(float(v), 4) for v in body.points[k]), attack_x_m=round(float(along.max()), 4),
                         part=part, confidence=labels[k][1], origin="chosen")


def corrected_point(placed: WorldObject, body: EligibleBody, frame: AttackFrame, wanted: MeasuredPart,
                    camera: Camera | None) -> tuple[EligiblePoint | None, str | None]:
    """The point someone is measured at by the user's choice, or ``None``
    and why it cannot be."""
    own = _reconstructed(placed, body, frame, wanted.part)
    if wanted.image is None:
        if own is not None:
            return own, None
        why = "they have no 3D body" if body.source == "ground" else f"their body has no {wanted.part}"
        return None, f"Your choice of the {wanted.part} is not used: {why}. Mark it on the frame instead."
    if camera is None:
        return None, f"The {wanted.part} you marked is not used: the calibration has no full camera."
    point = marked_point(camera, wanted.image, own.world_m if own is not None else placed.position_m)
    if point is None or not on_the_body(point, placed.pitch_m):
        return None, f"The {wanted.part} you marked is not used: it is too far from where they stand now."
    return EligiblePoint(world_m=tuple(round(float(v), 4) for v in point), part=wanted.part, origin="marked",
                         attack_x_m=round(float(frame.attack_x(point[0])), 4)), None


def choice_note(point: EligiblePoint, automatic: EligiblePoint) -> str:
    """What a corrected point is, against the calculation's own."""
    how = "where you marked it on the frame, as far from the camera as they are" if point.origin == "marked" else "as you chose"
    gap = automatic.attack_x_m - point.attack_x_m
    if automatic.part == "ground position":
        other = "where they stand"
    elif automatic.part == point.part:
        other = "the reconstruction's own"
    else:
        other = f"their {automatic.part}, the reconstruction's most forward part,"
    if abs(gap) < 0.005:
        return f"Measured at the {point.part}, {how}."
    return f"Measured at the {point.part}, {how}: {other} is {100 * abs(gap):.0f} cm further {'forward' if gap > 0 else 'back'}."

"""The parts of a body that count for offside, and the one nearest the goal.

Law 11 counts the head, the body and the feet; "the hands and arms of all
players, including the goalkeepers, are not considered", and "the upper
boundary of the arm is in line with the bottom of the armpit". So the
shoulder down to the level of the armpit counts, and the rest of the arm
does not.

**On a body model's mesh** (approaches A and C) every mesh has the same
vertices in the same order, so which of them are arm is worked out once,
on the body model's own rest pose (``evaluation arm-boundary``):

1. the *bottom of the armpit* is where the arm and the torso first join,
   going up the rest body (arms held away from it);
2. the arm is cut there, square to the upper arm (level with the armpit
   when the arm hangs down): 32% of the way from the shoulder joint to the
   elbow joint;
3. everything beyond the cut that moves with the arm's bones is arm.

That is 6300 of the 18439 vertices, in four runs (``MHR_ARMS``). A posed
arm keeps its vertices, so the cut follows the arm wherever it goes.

**On approach B's mannequin** the upper-arm rod is cut at the same
fraction. **Without a mesh** the body's landmarks are used without the
elbows and wrists: they lie inside the body, several centimetres short of
its surface. **Without a body** only the place the person stands is known.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache

import numpy as np

from backend.vision.pose.landmarks import INDEX, LANDMARKS

from ..world.models import WorldObject
from .models import BodyPart, GeometrySource

#: Vertices of the MHR body model's mesh, as SAM 3D Body outputs it.
MHR_VERTICES = 18439
#: The arms' vertices, from the armpit's level to the fingertips: ``[start,
#: stop)`` runs. Checked against the body model by ``evaluation arm-boundary``.
MHR_ARMS: tuple[tuple[int, int], ...] = ((6595, 6604), (7754, 7763), (8093, 11234), (13266, 16407))
#: The armpit's level along the upper arm (shoulder joint 0, elbow joint 1),
#: on the body model's rest pose.
ARMPIT_FRACTION = 0.32

ARM_LANDMARKS = frozenset({"left_elbow", "right_elbow", "left_wrist", "right_wrist"})

#: The body's segments without the arms, and the part each one is.
_PARTS: tuple[tuple[str, str, BodyPart], ...] = (
    ("nose", "head_top", "head"), ("left_ear", "right_ear", "head"), ("nose", "left_eye", "head"),
    ("nose", "right_eye", "head"), ("neck", "nose", "neck"),
    ("neck", "left_shoulder", "shoulder"), ("neck", "right_shoulder", "shoulder"),
    ("neck", "pelvis", "torso"), ("left_shoulder", "left_hip", "torso"), ("right_shoulder", "right_hip", "torso"),
    ("left_hip", "right_hip", "hip"),
    *((f"{s}_{a}", f"{s}_{b}", f"{s} {part}") for s in ("left", "right") for a, b, part in (
        ("hip", "knee", "thigh"), ("knee", "ankle", "shin"), ("ankle", "heel", "foot"), ("heel", "big_toe", "foot"),
        ("heel", "small_toe", "foot"), ("big_toe", "small_toe", "foot"))),
)


@dataclass(frozen=True)
class EligibleBody:
    """A person's eligible points, in world metres."""

    source: GeometrySource
    points: np.ndarray


@lru_cache(maxsize=1)
def mhr_eligible() -> np.ndarray:
    """Which vertices of an MHR mesh count for offside: ``(18439,)`` bool."""
    out = np.ones(MHR_VERTICES, bool)
    for start, stop in MHR_ARMS:
        out[start:stop] = False
    return out


@lru_cache(maxsize=1)
def _mannequin():
    """``(eligible vertices, shoulder ends, elbow ends of the upper-arm rods)``."""
    from ..reconstruction.geometric.mannequin import vertex_parts

    parts = vertex_parts()
    names = np.array(LANDMARKS)
    a, b = names[parts.a], names[parts.b]
    arm = np.isin(a, list(ARM_LANDMARKS)) | np.isin(b, list(ARM_LANDMARKS))
    upper = np.char.endswith(a, "_shoulder") & np.char.endswith(b, "_elbow")
    # A rod's two rings are stored one after the other, point for point.
    return ~arm, np.flatnonzero(upper & (parts.t == 0)), np.flatnonzero(upper & (parts.t == 1))


def eligible_vertices(vertices: np.ndarray, approach: str | None) -> np.ndarray | None:
    """The eligible points of a body's mesh ``(V, 3)``; ``None`` when its
    layout is not one whose arms are known."""
    v = np.asarray(vertices, np.float64).reshape(-1, 3)
    if approach in ("appearance", "hybrid") and len(v) == MHR_VERTICES:
        return v[mhr_eligible()]
    if approach == "geometric":
        keep, shoulder, elbow = _mannequin()
        if len(v) == len(keep):
            cut = (1 - ARMPIT_FRACTION) * v[shoulder] + ARMPIT_FRACTION * v[elbow]
            return np.concatenate([v[keep], v[shoulder], cut])
    return None


def eligible_body(person: WorldObject, vertices: np.ndarray | None = None) -> EligibleBody:
    """A person's eligible points from the best geometry they have.
    ``vertices``: their stored mesh, before the scene's offset."""
    if person.body is not None:
        if vertices is not None:
            points = eligible_vertices(vertices, person.body.approach)
            if points is not None and np.isfinite(points).all():
                return EligibleBody("mesh", points + np.array(person.body.scene_offset_m))
        joints = [j.position_m for j in person.pose if j.name not in ARM_LANDMARKS]
        if joints:
            return EligibleBody("joints", np.array(joints, np.float64))
    return EligibleBody("ground", np.array([person.position_m], np.float64))


def arm_points(person: WorldObject, vertices: np.ndarray | None = None) -> np.ndarray:
    """The points of a person's arms that do not count, in world metres
    (none without a body, or when its arms are not known)."""
    if person.body is None:
        return np.zeros((0, 3))
    if vertices is not None:
        v = np.asarray(vertices, np.float64).reshape(-1, 3) + np.array(person.body.scene_offset_m)
        if person.body.approach in ("appearance", "hybrid") and len(v) == MHR_VERTICES:
            return v[~mhr_eligible()]
        if person.body.approach == "geometric":
            keep, shoulder, _ = _mannequin()
            if len(v) == len(keep):
                return np.delete(v, np.concatenate([np.flatnonzero(keep), shoulder]), axis=0)
    return np.array([j.position_m for j in person.pose if j.name in ARM_LANDMARKS], np.float64).reshape(-1, 3)


def parts_of(person: WorldObject, points: np.ndarray) -> list[tuple[BodyPart, str | None]]:
    """The body part each point ``(N, 3)`` of a person's body is on, that of
    the nearest segment between their landmarks (the arms left out), and the
    lower confidence level of the segment's two landmarks."""
    points = np.asarray(points, np.float64).reshape(-1, 3)
    joints = np.full((len(LANDMARKS), 3), np.nan)
    levels = {j.name: j.level for j in person.pose}
    for j in person.pose:
        if j.name in INDEX:
            joints[INDEX[j.name]] = j.position_m
    names: list[tuple[BodyPart, str | None]] = [("ground position", None)]
    distances = [np.full(len(points), np.inf)]
    for a, b, part in _PARTS:
        p, q = joints[INDEX[a]], joints[INDEX[b]]
        if not (np.isfinite(p).all() and np.isfinite(q).all()):
            continue
        d = q - p
        t = np.clip((points - p) @ d / max(d @ d, 1e-12), 0.0, 1.0)
        ends = [levels[n] for n in (a, b) if levels[n] is not None]
        names.append((part, min(ends, key=("low", "medium", "high").index) if ends else None))
        distances.append(np.linalg.norm(points - (p + t[:, None] * d), axis=1))
    return [names[k] for k in np.argmin(distances, axis=0)]


def part_of(person: WorldObject, point: np.ndarray) -> tuple[BodyPart, str | None]:
    """:func:`parts_of` for one point."""
    return parts_of(person, point)[0]

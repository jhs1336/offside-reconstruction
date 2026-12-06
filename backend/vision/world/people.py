"""People in the world: each one's ground projection, and their reconstructed
body placed over it.

For each person:

1. **Ground projection** (``GroundProjection``): the pitch point under
   their support, from ``ground_positions`` (their feet, else the mask,
   hips or box; while their track says they are in the air, the point
   under the line from take-off to landing) or the user's click. It is
   where they are on the pitch, not where their body is: a jumping
   player's pelvis and feet are above it, and it does not move while they
   are up.
2. **Body pose**: the reconstruction's joints (any approach), in world
   metres as stored.
3. **Root transform** (``RootTransform``): the pelvis, upright, turned to
   the torso's facing: the frame the pose is expressed in.
4. **Placement**: the body as its reconstruction put it (``align=image``),
   or moved sideways onto the ground contacts (``align=ground``).
5. **Feet against the ground contacts**: the body's feet that are on the
   pitch (within ``FOOT_CONTACT_M``) are matched with the feet
   ``ground_positions`` saw, side by side (or swapped, when that fits
   better: 2D landmarks swap left and right). Their mean offset is the
   body's offset from where it stands; without such a pair (in the air,
   feet unseen) the feet's centre is compared with the ground projection.
   Vertically: a person whose track says they are on the pitch has their
   lowest point put on it; one in the air has it at the height their
   track measured; with no track, only a body sunk into the pitch is
   lifted. Moves under ``SUNK_TOLERANCE_M`` are fit noise and left alone.
6. **Orientation**: the root's heading is the body's own estimated facing
   (its hips and shoulders); the mesh is not turned.

A person with no body stands at their ground projection, at the height
their track measured when they are in the air.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from backend.vision.pose.landmarks import INDEX, LANDMARKS
from backend.vision.reconstruction.geometric.skeleton import body_frame
from backend.vision.reconstruction.placement import STATURE_RANGE_M
from backend.vision.selection.models import ScenePerson

from .frames import UP, facing_deg, facing_vector, pitch_to_world, world_to_pitch
from .models import (
    AlignMode,
    BodyApproach,
    Correction,
    CoordinateFrame,
    GroundProjection,
    RootAlignment,
    RootTransform,
    WorldBody,
    WorldFoot,
    WorldJoint,
    WorldObject,
)
from .transform import Similarity

#: A body's lowest point this far (m) from where its ground contact says
#: it should be is moved there; less is fit noise. Approach B's lowest
#: joints end up to 3.4 cm under the pitch (inc_5e86: 13 of 14 people),
#: about a pixel at broadcast distances.
SUNK_TOLERANCE_M = 0.05
#: A foot whose sole is this close to the pitch (m) is on it: the
#: ``lifted_m`` of ``ground_positions.temporal``.
FOOT_CONTACT_M = 0.15

FOOT_POINTS: dict[str, tuple[str, ...]] = {
    side: tuple(f"{side}_{part}" for part in ("ankle", "heel", "big_toe", "small_toe")) for side in ("left", "right")
}


def _v3(v) -> tuple[float, float, float]:
    return tuple(round(float(x), 4) for x in np.asarray(v, np.float64).reshape(3))  # type: ignore[return-value]


def _p2(v) -> tuple[float, float]:
    return tuple(round(float(x), 4) for x in np.asarray(v, np.float64).reshape(2))  # type: ignore[return-value]


def _m3(m) -> tuple:
    return tuple(tuple(round(float(x), 6) for x in row) for row in np.asarray(m, np.float64))


@dataclass(frozen=True)
class BodyInput:
    """What the scene needs of one reconstructed person (any approach)."""

    approach: BodyApproach
    mesh: str
    source_frame: CoordinateFrame
    #: Source frame to the stored (world) mesh, when known.
    to_world: Similarity | None
    support_pitch_m: tuple[float, float]
    lowest_m: float
    stature_m: float
    scale: float | None = None
    facing_deg: float | None = None
    quality: float | None = None
    #: One-sigma horizontal spread of the body's position, when known.
    sigma_m: float | None = None
    #: The record has the shared summary (facing, quality).
    summarised: bool = True
    #: The joints in world metres (``(J, 3)``, NaN where missing) and their
    #: names; each one's confidence level, when summarised.
    keypoints: np.ndarray = field(default_factory=lambda: np.zeros((0, 3)))
    names: tuple[str, ...] = ()
    levels: dict[str, str] = field(default_factory=dict)
    trunk_lean_deg: float | None = None


# --- the body's parts -----------------------------------------------------------


def _joint(b: BodyInput, name: str) -> np.ndarray | None:
    if name not in b.names:
        return None
    p = b.keypoints[b.names.index(name)]
    return p if np.isfinite(p).all() else None


def body_feet(b: BodyInput, shift=np.zeros(3)) -> dict[str, np.ndarray]:
    """Each foot of the body: the horizontal centre of its ankle, heel and
    toes at the height of the lowest of them (the sole), after ``shift``."""
    out = {}
    for side, names in FOOT_POINTS.items():
        pts = [p for p in (_joint(b, n) for n in names) if p is not None]
        if pts:
            a = np.array(pts) + shift
            out[side] = np.array([a[:, 0].mean(), a[:, 1].min(), a[:, 2].mean()])
    return out


def root_transform(b: BodyInput, shift=np.zeros(3)) -> RootTransform | None:
    """The body's root frame (see ``RootTransform``) after ``shift``."""
    pelvis = _joint(b, "pelvis")
    if pelvis is None:
        hips = [_joint(b, n) for n in ("left_hip", "right_hip")]
        if any(h is None for h in hips):
            return None
        pelvis = (hips[0] + hips[1]) / 2
    pelvis = pelvis + shift
    deg, source = b.facing_deg, "summary" if b.facing_deg is not None else None
    if deg is None and all(_joint(b, n) is not None for n in ("neck", "pelvis", "left_hip", "right_hip")):
        full = np.full((len(LANDMARKS), 3), np.nan)
        for n, k in zip(b.names, b.keypoints):
            if n in INDEX:
                full[INDEX[n]] = k
        deg = facing_deg(body_frame(full)[:, 2])
        source = "joints" if deg is not None else None
    if deg is not None:
        forward = facing_vector(deg)
        left = np.cross(UP, forward)
        rotation = np.column_stack([left, UP, forward])
    else:
        rotation = np.eye(3)
    feet = body_feet(b, shift)
    lowest = min((f[1] for f in feet.values()), default=None)
    return RootTransform(
        origin_m=_v3(pelvis), rotation=_m3(rotation), facing_deg=None if deg is None else round(deg, 1),
        facing_source=source, pelvis_height_m=round(float(pelvis[1]), 4),
        pelvis_above_feet_m=None if lowest is None else round(float(pelvis[1] - lowest), 4),
        trunk_lean_deg=b.trunk_lean_deg)


# --- the person -------------------------------------------------------------------


def ground_projection(p: ScenePerson) -> GroundProjection:
    return GroundProjection(pitch_m=_p2(p.pitch_m), image=p.image, method=p.method, uncertainty_m=p.uncertainty_m,
                            airborne=p.airborne, airborne_height_m=p.airborne_height_m)


def _match_feet(feet: dict[str, np.ndarray], p: ScenePerson) -> tuple[list[WorldFoot], np.ndarray | None]:
    """The body's feet against the feet ``ground_positions`` saw: each foot's
    record, and the mean horizontal offset (contact minus body) of the body's
    feet on the pitch, when any pair (side to side, or swapped) exists."""
    contacts = {f.side: np.asarray(f.pitch_m, np.float64) for f in p.feet} if p.method == "feet" else {}
    grounded = {s: f for s, f in feet.items() if f[1] <= FOOT_CONTACT_M}

    def pairs(swap: bool) -> list[tuple[str, str]]:
        other = {"left": "right", "right": "left"}
        return [(s, other[s] if swap else s) for s in grounded if (other[s] if swap else s) in contacts]

    def cost(pp):
        return sum(float(np.sum((contacts[c] - feet[s][[0, 2]]) ** 2)) for s, c in pp)

    direct, swapped = pairs(False), pairs(True)
    swap = bool(swapped) and len(swapped) >= len(direct) and (not direct or cost(swapped) < cost(direct))
    chosen = dict(swapped if swap else direct)
    out = []
    for side, f in feet.items():
        c = chosen.get(side)
        target = contacts.get(c) if c is not None else contacts.get(side)
        out.append(WorldFoot(
            side=side, position_m=_v3(f), height_m=round(float(f[1]), 4), on_ground=bool(f[1] <= FOOT_CONTACT_M),
            contact_pitch_m=_p2(target) if target is not None else None,
            contact_offset_m=None if target is None else round(float(np.hypot(*(target - f[[0, 2]]))), 4),
            swapped=swap and c is not None, used=c is not None))
    if not chosen:
        return out, None
    offset = np.mean([contacts[c] - feet[s][[0, 2]] for s, c in chosen.items()], axis=0)
    return out, offset


def _vertical(p: ScenePerson, lowest: float) -> tuple[float, Correction | None]:
    """The vertical move of a body whose lowest point is at ``lowest`` (m)."""
    if p.airborne and p.airborne_height_m is not None:
        target = float(p.airborne_height_m)
        why = f"its track has it in the air, its lower foot {target:.2f} m up"
    elif p.airborne is False:
        target, why = 0.0, "its track has it on the pitch"
    elif lowest < -SUNK_TOLERANCE_M:
        target, why = 0.0, "nothing says it is in the air"
    else:
        return 0.0, None
    dy = target - lowest
    if abs(dy) <= SUNK_TOLERANCE_M:
        return 0.0, None
    where = "under" if lowest < 0 else "above"
    return dy, Correction(kind="height", applied=True,
                          detail=f"The body's lowest point was {abs(lowest):.2f} m {where} the pitch and {why}: moved "
                                 f"{'up' if dy > 0 else 'down'} {abs(dy):.2f} m.")


def person_without_body(p: ScenePerson) -> WorldObject:
    """A person at their ground projection (in the air at their track's height)."""
    h = float(p.airborne_height_m) if p.airborne and p.airborne_height_m is not None else 0.0
    root = pitch_to_world(p.pitch_m, h)[0]
    notes = [f"In the air: the feet are {h:.2f} m above the ground projection."] if h > 0 else []
    return WorldObject(
        key=p.key, kind="person", class_name=p.class_name, team=p.team, image=p.image, source_frame="image",
        method=p.method,
        alignment=RootAlignment(root="ground_contact", before_m=_v3(root), target_pitch_m=_p2(p.pitch_m),
                                offset_m=0.0, mode="exact"),
        position_m=_v3(root), pitch_m=_p2(p.pitch_m), height_m=round(h, 4), uncertainty_m=p.uncertainty_m,
        ground=ground_projection(p), notes=notes)


def person_with_body(p: ScenePerson, b: BodyInput, align: AlignMode = "image") -> WorldObject:
    """A person's body placed over their ground projection (see the module
    docstring)."""
    notes: list[str] = []
    corrections: list[Correction] = []
    target = np.asarray(p.pitch_m, np.float64)
    # Vertical first: whether a foot is on the pitch depends on it.
    dy, lift = _vertical(p, b.lowest_m)
    if lift is not None:
        corrections.append(lift)
    feet = body_feet(b, np.array([0.0, dy, 0.0]))
    foot_records, contact_offset = _match_feet(feet, p)
    support = np.asarray(b.support_pitch_m, np.float64)
    if contact_offset is not None:
        offset, matched = contact_offset, "contact_feet"
    else:
        offset, matched = target - support, "support"
    before = pitch_to_world(support, b.lowest_m)[0]
    if align == "ground":
        applied = np.array([offset[0], 0.0, offset[1]])
        mode = "moved"
    else:
        applied = np.zeros(3)
        mode = "kept"
    alignment = RootAlignment(root="feet", before_m=_v3(before), target_pitch_m=_p2(target),
                              offset_m=round(float(np.hypot(*offset)), 4), mode=mode, applied_m=_v3(applied),
                              matched=matched)
    if any(f.swapped for f in foot_records):
        notes.append("The body's feet matched the ground positions' feet with left and right swapped.")
    if not STATURE_RANGE_M[0] <= b.stature_m <= STATURE_RANGE_M[1]:
        corrections.append(Correction(kind="scale", applied=False,
                                      detail=f"Height {b.stature_m:.2f} m is outside {STATURE_RANGE_M[0]:.2f}-"
                                             f"{STATURE_RANGE_M[1]:.2f} m: its scale (its depth along the camera "
                                             "rays) may be wrong. Left as reconstructed."))
    shift = applied + np.array([0.0, dy, 0.0])
    root = root_transform(b, shift)
    facing = root.facing_deg if root is not None else b.facing_deg
    if facing is None:
        detail = ("The body's facing could not be read from its hips and shoulders." if b.summarised or root is not None
                  else "The reconstruction has no summary (an older record): its facing is not known here.")
        corrections.append(Correction(kind="orientation", applied=False, detail=detail))
    if b.to_world is None:
        notes.append("The reconstruction did not record its transform into the world (an older record): "
                     "reconstruct again to have it.")
    if p.airborne:
        notes.append("In the air: the body is above its ground projection, which stays where its track put it.")
    if align == "ground":
        foot_records = [f.model_copy(update={
            "position_m": _v3(np.asarray(f.position_m) + applied),
            "contact_offset_m": None if f.contact_pitch_m is None else round(float(np.hypot(
                *(np.asarray(f.contact_pitch_m) - (np.asarray(f.position_m)[[0, 2]] + applied[[0, 2]])))), 4)})
            for f in foot_records]
    pose = [WorldJoint(name=n, position_m=_v3(k + shift), level=b.levels.get(n))
            for n, k in zip(b.names, b.keypoints) if np.isfinite(k).all()]
    final = before + shift
    to_world = b.to_world.as_model() if b.to_world is not None else None
    return WorldObject(
        key=p.key, kind="person", class_name=p.class_name, team=p.team, image=p.image, source_frame=b.source_frame,
        method="body", to_world=to_world, alignment=alignment, corrections=corrections, position_m=_v3(final),
        pitch_m=_p2(world_to_pitch(final)[0]), height_m=round(float(final[1]), 4),
        facing_deg=facing,
        uncertainty_m=b.sigma_m if b.sigma_m is not None else p.uncertainty_m,
        body=WorldBody(approach=b.approach, mesh=b.mesh, source_frame=b.source_frame, to_world=to_world,
                       scene_offset_m=_v3(shift), stature_m=b.stature_m,
                       scale=None if b.scale is None else round(b.scale, 4), quality=b.quality),
        ground=ground_projection(p), root=root, feet=foot_records, pose=pose, notes=notes)


def person_object(p: ScenePerson, body: BodyInput | None = None, align: AlignMode = "image") -> WorldObject:
    """One person of the selection in the world."""
    return person_without_body(p) if body is None else person_with_body(p, body, align)


__all__ = ["FOOT_CONTACT_M", "SUNK_TOLERANCE_M", "BodyInput", "body_feet", "ground_projection", "person_object",
           "person_with_body", "person_without_body", "root_transform"]

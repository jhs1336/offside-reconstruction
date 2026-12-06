"""Putting the incident's objects into one world: the people (with their
reconstructed bodies, when there are), the ball and the camera.

Each object goes through the steps of ``models`` with the conversions of
``frames`` and ``transform``:

- **a person without a body**: seen where they meet the pitch (the image
  point ``ground_positions`` or the user's click found, ``image`` frame);
  that point's ray meets the pitch (done by ``ground_positions`` through
  ``GroundProjector``, which uses ``frames``); the root *is* the pitch
  position; nothing to correct.
- **a person with a body**: estimated in the body model's frame (approach
  A: the camera frame; C: the posed body model; B: fitted in the world
  directly) and taken to the world by a similarity (rotation of the
  camera's axes, scale along the rays, shift), stored with the mesh. Its
  root is the feet's centre at the body's lowest point; with ``align=
  "image"`` the reconstruction's own place is kept (it already weighed the
  ground position: C's ground term, A's ``anchored`` mode, B's ground
  term) and the feet's offset from the ground position is reported; with
  ``align="ground"`` the body is moved sideways so its feet stand on it.
  A body sunk into the pitch is lifted onto it; an implausible height
  and a missing facing are reported, not changed.
- **the ball**: seen at its centre; its ray meets the plane at its height
  (its radius when on the ground, or the user's height); the root is the
  centre, over its pitch point by construction.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import numpy as np

from backend.vision.calibration.camera_model.camera import Camera
from backend.vision.ground_positions.projection import GroundProjector
from backend.vision.reconstruction.placement import STATURE_RANGE_M
from backend.vision.selection.models import OffsideSelection, SceneBall, ScenePerson

from .frames import image_to_world_at_height, pitch_to_world, world_to_pitch
from .models import (
    AlignMode,
    BodyApproach,
    Correction,
    CoordinateFrame,
    RootAlignment,
    WorldBody,
    WorldCamera,
    WorldObject,
    WorldScene,
)
from .transform import Similarity

#: A body's lowest point this far under the pitch (m) is lifted onto it.
#: Less is fit noise: approach B's lowest joints end up to 3.4 cm under it
#: (inc_5e86: 13 of 14 people), about a pixel at broadcast distances.
SUNK_TOLERANCE_M = 0.05

BALL_KEY = "ball"


def _v3(v) -> tuple[float, float, float]:
    return tuple(round(float(x), 4) for x in np.asarray(v, np.float64).reshape(3))  # type: ignore[return-value]


def _p2(v) -> tuple[float, float]:
    return tuple(round(float(x), 4) for x in np.asarray(v, np.float64).reshape(2))  # type: ignore[return-value]


# --- the camera ---------------------------------------------------------------


def world_camera(camera: Camera) -> WorldCamera:
    """The calibration's camera in the world: its pose, its axes as world
    directions, and where its optical axis meets the pitch."""
    r = camera.rotation
    target = image_to_world_at_height(camera, np.array([camera.principal_point]), 0.0)[0]
    return WorldCamera(
        position_m=_v3(camera.centre), rotation_world_to_camera=tuple(_v3(row) for row in r),
        forward=_v3(r[2]), up=_v3(-r[1]), right=_v3(r[0]),
        target_m=_v3(target) if np.isfinite(target).all() else None,
        focal_px=round(float(camera.focal_px), 3), image_width=camera.width, image_height=camera.height,
        lens_k=float(camera.lens_k), fov_deg=tuple(round(v, 3) for v in camera.fov_deg))


# --- bodies -------------------------------------------------------------------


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


def _hybrid_transform(params: dict) -> Similarity | None:
    """Approach C's ``world = pivot + scale R (body - body_pivot)``."""
    try:
        pivot = np.array(params["world_pivot"], np.float64)
        body_pivot = np.array(params["body_pivot"], np.float64)
        scale = float(params["world_scale"][0])
        rotation = np.array(params["world_rotation"], np.float64).reshape(3, 3)
    except (KeyError, IndexError, ValueError):
        return None
    return Similarity(scale=scale, rotation=rotation, translation=pivot - scale * rotation @ body_pivot)


def body_inputs(result) -> dict[str, BodyInput]:
    """The people of a stored reconstruction (``FrameBodies``,
    ``FrameSkeletons`` or ``FrameHybrid``), by key."""
    approach: BodyApproach = result.approach
    out: dict[str, BodyInput] = {}
    for p in result.people:
        pl = p.placement
        summary = getattr(p, "summary", None)
        if approach == "appearance":
            source: CoordinateFrame = "camera"
            wt = pl.world_transform
            to_world = Similarity.of_model(wt) if wt is not None else None
            scale, sigma = pl.scale, None
        elif approach == "hybrid":
            source = "body_model"
            to_world = _hybrid_transform(p.params)
            scale = pl.stature_m / pl.model_stature_m if pl.model_stature_m else None
            sigma = pl.position_sigma_m
        else:
            source, to_world, scale, sigma = "world", Similarity.identity(), None, pl.sigma_m
        out[p.key] = BodyInput(
            approach=approach, mesh=p.mesh, source_frame=source, to_world=to_world,
            support_pitch_m=tuple(pl.support_pitch_m), lowest_m=pl.lowest_m, stature_m=pl.stature_m, scale=scale,
            facing_deg=summary.orientation.facing_deg if summary is not None else None,
            quality=summary.quality.score if summary is not None else None, sigma_m=sigma,
            summarised=summary is not None)
    return out


# --- people -------------------------------------------------------------------


def _person_without_body(p: ScenePerson) -> WorldObject:
    root = pitch_to_world(p.pitch_m)[0]
    source: CoordinateFrame = "image"
    return WorldObject(
        key=p.key, kind="person", class_name=p.class_name, team=p.team, image=p.image, source_frame=source,
        method=p.method,
        alignment=RootAlignment(root="ground_contact", before_m=_v3(root), target_pitch_m=_p2(p.pitch_m),
                                offset_m=0.0, mode="exact"),
        position_m=_v3(root), pitch_m=_p2(p.pitch_m), height_m=0.0, uncertainty_m=p.uncertainty_m)


def _person_with_body(p: ScenePerson, b: BodyInput, align: AlignMode) -> WorldObject:
    notes: list[str] = []
    # 4. The root (the feet) against the person's ground position.
    before = pitch_to_world(b.support_pitch_m, b.lowest_m)[0]
    target = np.asarray(p.pitch_m, np.float64)
    offset = float(np.hypot(*(world_to_pitch(before)[0] - target)))
    if align == "ground":
        applied = np.array([target[0] - before[0], 0.0, target[1] - before[2]])
        mode = "moved"
    else:
        applied = np.zeros(3)
        mode = "kept"
    alignment = RootAlignment(root="feet", before_m=_v3(before), target_pitch_m=_p2(target), offset_m=round(offset, 4),
                              mode=mode, applied_m=_v3(applied))
    # 5. Corrections.
    corrections: list[Correction] = []
    lift = np.zeros(3)
    if b.lowest_m < -SUNK_TOLERANCE_M:
        lift[1] = -b.lowest_m
        corrections.append(Correction(kind="height", applied=True,
                                      detail=f"The body's lowest point was {-b.lowest_m:.2f} m under the pitch: "
                                             "lifted onto it."))
    if not STATURE_RANGE_M[0] <= b.stature_m <= STATURE_RANGE_M[1]:
        corrections.append(Correction(kind="scale", applied=False,
                                      detail=f"Height {b.stature_m:.2f} m is outside {STATURE_RANGE_M[0]:.2f}-"
                                             f"{STATURE_RANGE_M[1]:.2f} m: its scale (its depth along the camera "
                                             "rays) may be wrong. Left as reconstructed."))
    if b.facing_deg is None:
        detail = ("The body's facing could not be read from its hips and shoulders." if b.summarised else
                  "The reconstruction has no summary (an older record): its facing is not known here.")
        corrections.append(Correction(kind="orientation", applied=False, detail=detail))
    if b.to_world is None:
        notes.append("The reconstruction did not record its transform into the world (an older record): "
                     "reconstruct again to have it.")
    # 6. The final root.
    shift = applied + lift
    root = before + shift
    return WorldObject(
        key=p.key, kind="person", class_name=p.class_name, team=p.team, image=p.image, source_frame=b.source_frame,
        method="body", to_world=b.to_world.as_model() if b.to_world is not None else None, alignment=alignment,
        corrections=corrections, position_m=_v3(root), pitch_m=_p2(world_to_pitch(root)[0]),
        height_m=round(float(root[1]), 4), facing_deg=b.facing_deg,
        uncertainty_m=b.sigma_m if b.sigma_m is not None else p.uncertainty_m,
        body=WorldBody(approach=b.approach, mesh=b.mesh, source_frame=b.source_frame,
                       to_world=b.to_world.as_model() if b.to_world is not None else None,
                       scene_offset_m=_v3(shift), stature_m=b.stature_m,
                       scale=None if b.scale is None else round(b.scale, 4), quality=b.quality),
        notes=notes)


def person_object(p: ScenePerson, body: BodyInput | None = None, align: AlignMode = "image") -> WorldObject:
    """One person of the selection in the world (see the module docstring)."""
    return _person_without_body(p) if body is None else _person_with_body(p, body, align)


# --- the ball -----------------------------------------------------------------


def ball_object(ball: SceneBall, projector: GroundProjector) -> WorldObject | None:
    """The ball's centre: its pixel's ray at its height above the pitch.
    ``None`` when the ray does not reach that height in front of the camera."""
    world = projector.to_world(np.array([ball.image], np.float64), ball.height_m)[0]
    if not np.isfinite(world).all():
        return None
    notes = [] if projector.camera is not None else [
        "No full camera: the ball's height was turned into pixels with the image scale (approximate)."]
    return WorldObject(
        key=BALL_KEY, kind="ball", image=ball.image, source_frame="image",
        method="clicked" if ball.origin == "clicked" else "ray_at_height",
        alignment=RootAlignment(root="centre", before_m=_v3(world), target_pitch_m=_p2(world_to_pitch(world)[0]),
                                offset_m=0.0, mode="exact"),
        position_m=_v3(world), pitch_m=_p2(world_to_pitch(world)[0]), height_m=round(float(world[1]), 4),
        notes=notes)


# --- the scene ----------------------------------------------------------------


def build_scene(selection: OffsideSelection, projector: GroundProjector, bodies=None,
                align: AlignMode = "image", warnings: Sequence[str] = ()) -> WorldScene:
    """Every person and the ball of the selection, and the camera, in the
    world. ``bodies`` is a stored reconstruction (any approach) whose people
    replace the selection's ground positions with their bodies."""
    notes = list(warnings)
    by_key = body_inputs(bodies) if bodies is not None else {}
    if by_key and projector.camera is None:
        notes.append("The bodies were left out: the calibration has no full camera now.")
        by_key = {}
    objects = [person_object(p, by_key.get(p.key), align) for p in selection.people]
    missing = set(by_key) - {p.key for p in selection.people}
    if missing:
        notes.append(f"Bodies of people no longer in the selection were left out: {', '.join(sorted(missing))}.")
    if selection.ball is not None:
        ball = ball_object(selection.ball, projector)
        if ball is None:
            notes.append("The ball could not be put in the world (its ray never reaches its height).")
        else:
            objects.append(ball)
    camera = projector.camera
    for o in objects:
        if o.body is not None and o.alignment.offset_m is not None and o.alignment.offset_m > 1.0:
            notes.append(f"{o.key}: the body's feet are {o.alignment.offset_m:.1f} m from the ground position.")
    return WorldScene(
        dimensions=selection.dimensions, projection="camera" if camera is not None else "homography",
        camera=world_camera(camera) if camera is not None else None, align=align,
        approach=bodies.approach if by_key else None, objects=objects, warnings=notes)


def scene_point(scene: WorldScene, key: str) -> np.ndarray | None:
    """An object's final root in world metres."""
    o = scene.object(key)
    return None if o is None else np.array(o.position_m, np.float64)


__all__ = ["BALL_KEY", "BodyInput", "ball_object", "body_inputs", "build_scene", "person_object", "scene_point",
           "world_camera"]

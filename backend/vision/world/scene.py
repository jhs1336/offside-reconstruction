"""Putting the incident's objects into one world: the people (with their
reconstructed bodies, when there are), the ball and the camera.

Each object goes through the steps of ``models`` with the conversions of
``frames`` and ``transform``:

- **a person** (``people``): their ground projection (the pitch point
  under them, which a jump does not move) and, with a reconstruction,
  their body: its joints, its root frame (pelvis, facing), its feet
  against the ground contacts, placed where its reconstruction put it
  (``align="image"``) or moved onto the contacts (``align="ground"``).
- **the ball** (``ball``): seen at its centre; put on its ray at the
  height its path through the neighbouring frames gives (or on the pitch,
  or at the user's height). The pitch homography alone would put a ball
  in the air on the pitch beyond it.
- **the camera**: the calibration's pose, its axes and where it looks.
"""

from __future__ import annotations

from typing import Sequence

import numpy as np

from backend.vision.calibration.camera_model.camera import Camera
from backend.vision.ground_positions.projection import GroundProjector
from backend.vision.selection.models import OffsideSelection, SceneBall

from .frames import image_to_world_at_height, world_to_pitch
from .models import AlignMode, BodyApproach, CoordinateFrame, RootAlignment, WorldCamera, WorldObject, WorldScene
from .people import SUNK_TOLERANCE_M, BodyInput, person_object
from .transform import Similarity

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
        names = tuple(getattr(result, "landmarks", ()))
        keypoints = np.array([[np.nan] * 3 if k is None else k for k in getattr(p, "keypoints_world", [])],
                             np.float64).reshape(-1, 3)
        out[p.key] = BodyInput(
            approach=approach, mesh=p.mesh, source_frame=source, to_world=to_world,
            support_pitch_m=tuple(pl.support_pitch_m), lowest_m=pl.lowest_m, stature_m=pl.stature_m, scale=scale,
            facing_deg=summary.orientation.facing_deg if summary is not None else None,
            quality=summary.quality.score if summary is not None else None, sigma_m=sigma,
            summarised=summary is not None, keypoints=keypoints, names=names[: len(keypoints)],
            levels={lm.name: lm.level for lm in summary.landmarks} if summary is not None else {},
            trunk_lean_deg=summary.orientation.trunk_lean_deg if summary is not None else None)
    return out


# --- the ball -----------------------------------------------------------------


def ball_object(ball: SceneBall, projector: GroundProjector) -> WorldObject | None:
    """The ball's centre: on its pixel's ray at its height above the pitch
    (``SceneBall.height_m``: the path's, the pitch's, or the user's).
    ``None`` when the ray does not reach that height in front of the camera."""
    world = projector.to_world(np.array([ball.image], np.float64), ball.height_m)[0]
    if not np.isfinite(world).all():
        return None
    r = ball.reconstruction
    notes = list(r.notes) if r is not None else []
    if projector.camera is None:
        notes.append("No full camera: the ball's height was turned into pixels with the image scale (approximate), "
                     "and its path could not be read.")
    if r is not None and r.state == "airborne":
        ground = projector.to_world(np.array([ball.image], np.float64), 0.0)[0]
        if np.isfinite(ground).all():
            notes.append(f"In the air: the pitch under its ray (what the pitch homography gives) is "
                         f"{float(np.hypot(*(world_to_pitch(ground)[0] - world_to_pitch(world)[0]))):.1f} m beyond "
                         "the pitch point under the ball.")
    method = r.method if r is not None else ("clicked" if ball.origin == "clicked" else "ray_at_height")
    return WorldObject(
        key=BALL_KEY, kind="ball", image=ball.image, source_frame="image", method=method,
        alignment=RootAlignment(root="centre", before_m=_v3(world), target_pitch_m=_p2(world_to_pitch(world)[0]),
                                offset_m=0.0, mode="exact"),
        position_m=_v3(world), pitch_m=_p2(world_to_pitch(world)[0]), height_m=round(float(world[1]), 4),
        uncertainty_m=None, ball=r, notes=notes)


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


__all__ = ["BALL_KEY", "SUNK_TOLERANCE_M", "BodyInput", "ball_object", "body_inputs", "build_scene", "person_object",
           "scene_point", "world_camera"]

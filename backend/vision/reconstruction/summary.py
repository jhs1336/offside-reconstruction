"""Every approach's people summarised the same way (``models.PersonSummary``):
how each was made, where it stands, its size and turn, how sure each body
part is, and one quality score; and each mesh vertex's confidence, for the
viewer to show which parts are uncertain.

It runs on a finished reconstruction (``annotate``), with what the frame
shows of everyone (``FramePerson``: box, mask, 2D landmarks), so it is the
same code for approaches A, B and C, with or without neighbouring frames.
The rules are ``confidence``'s.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from backend.vision.calibration.camera_model.camera import Camera
from backend.vision.pose.landmarks import INDEX, LANDMARKS

from .confidence import (
    OFFSIDE_PARTS,
    ConfidenceSettings,
    LandmarkEvidence,
    Occluder,
    landmark_confidences,
    mean_confidence,
    quality,
    visibility,
)
from .geometric.skeleton import DEFAULT_STATURE, STATURE_PRIOR, body_frame
from .models import (
    FrameBodies,
    FrameHybrid,
    FrameSkeletons,
    GroundSummary,
    OrientationSummary,
    PersonSummary,
    ReconstructionMethod,
    ScaleSummary,
)
from .parts import VertexParts, nearest_segments, vertex_confidence

#: The glTF attribute of each vertex's confidence.
CONFIDENCE_ATTRIBUTE = "_CONFIDENCE"

LABELS = {
    "appearance": "A: appearance first (SAM 3D Body)",
    "geometric": "B: geometry first (fitted skeleton)",
    "hybrid": "C: hybrid (SAM 3D Body fitted to the geometry)",
}
#: Hips and shoulders: what the facing is taken from.
_FACING_PARTS = ("left_hip", "right_hip", "left_shoulder", "right_shoulder")


@dataclass(frozen=True)
class FramePerson:
    """What the frame shows of one detected person (reconstructed or not)."""

    key: str
    box: tuple[float, float, float, float]
    #: Boolean, the frame's size, or ``None``.
    mask: np.ndarray | None = None
    #: Canonical 2D landmarks ``(26, 3)`` (``u, v, confidence``), or ``None``.
    landmarks: np.ndarray | None = None


@dataclass(frozen=True)
class Annotated:
    bodies: FrameBodies | FrameSkeletons | FrameHybrid
    #: Per mesh name: ``{"_CONFIDENCE": (V,)}``, for ``glb.write_glb``.
    attributes: dict[str, dict[str, np.ndarray]]


def _array(points, width: int) -> np.ndarray:
    return np.array([[np.nan] * width if q is None else q for q in points], np.float64).reshape(-1, width)


def _opt(v, digits: int = 3):
    return None if v is None or not np.isfinite(v) else round(float(v), digits)


def orientation(world: np.ndarray, conf: np.ndarray, lean_deg: float | None) -> OrientationSummary:
    """Facing and lean of canonical world landmarks ``(26, 3)``."""
    need = [INDEX[n] for n in ("neck", "pelvis", "left_hip", "right_hip")]
    if not np.isfinite(world[need]).all():
        return OrientationSummary(facing_deg=None, trunk_lean_deg=None, lean_deg=_opt(lean_deg, 1), confidence=None)
    axes = body_frame(world)
    fwd, up = axes[:, 2], axes[:, 1]
    facing = math.degrees(math.atan2(fwd[2], fwd[0])) % 360 if math.hypot(fwd[0], fwd[2]) > 1e-6 else None
    trunk = math.degrees(math.acos(float(np.clip(up[1], -1.0, 1.0))))
    sure = [conf[INDEX[n]] for n in _FACING_PARTS if np.isfinite(conf[INDEX[n]])]
    return OrientationSummary(facing_deg=_opt(facing, 1), trunk_lean_deg=round(trunk, 1), lean_deg=_opt(lean_deg, 1),
                              confidence=round(float(np.mean(sure)), 3) if sure else None)


def _method(bodies, person) -> ReconstructionMethod:
    approach = bodies.approach
    if approach == "geometric":
        s, w = bodies.settings, bodies.window
        details = [f"{len(person.frames)} frame{'s' if len(person.frames) != 1 else ''} fitted"
                   + (f" (window ±{w.window})" if w.used else " (the incident frame alone)"),
                   "bone proportions measured for " + s.proportions_model if s.proportions_model
                   else "template bone proportions"]
        if person.label_swap:
            details.append(person.label_swap)
        return ReconstructionMethod(approach=approach, label=LABELS[approach], body_model=None,
                                    landmark_model=bodies.landmark_model, details=details)
    details = [f"clicks {bodies.prompts.mode}" + (f": {', '.join(person.clicks)}" if person.clicks else ""),
               "mask given" if person.masked else "no mask"]
    if approach == "appearance":
        details.insert(0, f"{person.placement.mode} placement")
    else:
        s = bodies.settings
        details.append(f"definition offsets of {s.offsets_model}" if s.offsets_model else "landmarks as given")
        if person.sequence is not None:
            details.append(f"fitted over {len(person.sequence.frames)} frames")
    return ReconstructionMethod(approach=approach, label=LABELS[approach], body_model=bodies.model.name,
                                landmark_model=bodies.prompts.landmark_model, details=details)


def _swap(values: np.ndarray, label: str | None) -> np.ndarray:
    """Approach B's swapped 2D labels applied to per-landmark ``values``."""
    if not label:
        return values
    from .geometric.solve import SWAPS

    out = values.copy()
    for name, pairs in SWAPS:
        if name == label:
            for a, b in pairs:
                out[[a, b]] = out[[b, a]]
    return out


def annotate(bodies: FrameBodies | FrameSkeletons | FrameHybrid, meshes: list[tuple[str, np.ndarray]],
             camera: Camera, frame_people: list[FramePerson], parts: VertexParts | None = None,
             settings: ConfidenceSettings = ConfidenceSettings()) -> Annotated:
    """``bodies`` with each person's ``summary`` and the record's
    ``confidence`` set, and the meshes' vertex confidences. ``parts`` maps
    the meshes' vertices to body parts when they all share one layout (the
    body model's rest body, or the mannequin's); otherwise each posed mesh
    is mapped on its own."""
    shape = (bodies.height, bodies.width)
    seen = {p.key: p for p in frame_people}
    mesh_of = dict(meshes)
    world_of = {p.key: _array(p.keypoints_world, 3) for p in bodies.people}
    stature_of = {p.key: p.placement.stature_m for p in bodies.people}
    people, attributes = [], {}
    for person in bodies.people:
        world = world_of[person.key]
        image = _array(person.keypoints_image, 2)
        box_height = person.box[3] - person.box[1]
        here = seen.get(person.key)
        lm = here.landmarks if here is not None else None
        detector = np.zeros(len(LANDMARKS)) if lm is None else np.nan_to_num(np.asarray(lm, np.float64)[:, 2], nan=0.0)
        error = np.full(len(LANDMARKS), np.nan)
        for e in person.reprojection.errors:
            error[INDEX[e.name]] = e.error_px / box_height
        evidence = spread = None
        if bodies.approach == "geometric":
            detector = _swap(detector, person.label_swap)
            evidence = [j.evidence for j in person.joints]
            spread = np.array([max(j.pose_sigma_m or 0.0, j.ambiguity_m) for j in person.joints], np.float64)
        # Masks of people nearer the camera (lower feet); every other body in 3D.
        bottom = person.box[3]
        occluders = [Occluder(key=o.key, mask=o.mask if o.box[3] > bottom else None, world=world_of.get(o.key),
                              stature_m=stature_of.get(o.key, 1.8))
                     for o in frame_people if o.key != person.key]
        occluders += [Occluder(key=k, mask=None, world=w, stature_m=stature_of[k])
                      for k, w in world_of.items() if k != person.key and k not in seen]
        vis, by = visibility(image, world, world, camera.centre, shape, occluders, person.placement.stature_m)
        ev = LandmarkEvidence(present=np.isfinite(world).all(axis=1), detector=detector, error_fraction=error,
                              visibility=vis, occluder=by, evidence=evidence, spread_m=spread)
        conf, records = landmark_confidences(ev, settings)
        summary = _summary(bodies, person, world, conf, records)
        people.append(person.model_copy(update={"summary": summary}))
        verts = mesh_of.get(person.mesh)
        if verts is not None:
            mapping = parts if parts is not None and len(parts) == len(verts) else nearest_segments(verts, world)
            attributes[person.mesh] = {CONFIDENCE_ATTRIBUTE: vertex_confidence(mapping, conf).astype(np.float32)}
    info = settings.info(vertex_confidence=bool(attributes))
    return Annotated(bodies.model_copy(update={"people": people, "confidence": info}), attributes)


def _summary(bodies, person, world: np.ndarray, conf: np.ndarray, records) -> PersonSummary:
    p = person.placement
    approach = bodies.approach
    if approach == "geometric":
        ground_sigma, depth_sigma, model_stature = p.sigma_m, p.depth_sigma_m, None
        iou = None
    elif approach == "hybrid":
        ground_sigma, depth_sigma, model_stature = p.position_sigma_m, p.depth_sigma_m, p.model_stature_m
        iou = person.silhouette_iou
    else:
        ground_sigma = depth_sigma = None
        model_stature, iou = p.model_stature_m, person.silhouette_iou
    # A body put on its ground position (``anchored``) says nothing by being there.
    anchored = approach == "appearance" and p.mode == "anchored"
    score = quality(
        mean_confidence(conf), person.reprojection.median_fraction, iou,
        None if anchored else p.ground_offset_m, p.stature_m,
        STATURE_PRIOR.get(person.class_name, DEFAULT_STATURE), p.lean_deg, depth_sigma)
    return PersonSummary(
        method=_method(bodies, person),
        ground=GroundSummary(support_pitch_m=p.support_pitch_m, ground_pitch_m=p.ground_pitch_m,
                             method=p.ground_method, offset_m=p.ground_offset_m, lowest_m=p.lowest_m,
                             sigma_m=ground_sigma),
        scale=ScaleSummary(stature_m=p.stature_m, stature_sigma_m=getattr(p, "stature_sigma_m", None),
                           model_stature_m=model_stature,
                           scale=None if not model_stature else round(p.stature_m / model_stature, 4)),
        orientation=orientation(world, conf, p.lean_deg),
        landmarks=records,
        offside_confidence=_opt(mean_confidence(conf, OFFSIDE_PARTS)),
        quality=score)

"""Approach B for one incident frame: every person's window fitted
(``solve``), stored as ``FrameSkeletons`` with a mannequin mesh each."""

from __future__ import annotations

import math
import time
from collections.abc import Callable
from dataclasses import asdict, dataclass
from datetime import datetime, timezone

import numpy as np

from backend.vision.pose.landmarks import INDEX, LANDMARKS

from ..models import (
    FrameSkeletons,
    GeometricSettingsInfo,
    JointEstimate,
    PersonSkeleton,
    SkeletonAlternative,
    SkeletonPlacement,
    SkippedPerson,
    WindowInfo,
)
from ..scoring import landmark_errors, project, reprojection_report
from . import mannequin
from .problem import GeometricSettings, PersonWindow
from .skeleton import GROUPS, SUPPORT
from .solve import SWAPS, Fit, depth_sigma, fit

#: People shorter than this in the frame (px) are skipped, as in approach A.
MIN_BOX_HEIGHT = 20.0


@dataclass(frozen=True)
class GeometricResult:
    bodies: FrameSkeletons
    #: ``(key, (V, 3) world vertices)`` per person: the mannequins.
    meshes: list[tuple[str, np.ndarray]]
    faces: np.ndarray


def _r(values, digits: int = 3):
    return tuple(round(float(v), digits) for v in values)


def _opt(v: float | None, digits: int = 3) -> float | None:
    return None if v is None or not np.isfinite(v) else round(float(v), digits)


def settings_info(settings: GeometricSettings, window: int, proportions_model: str | None = None) -> GeometricSettingsInfo:
    values = {k: float(v) for k, v in asdict(settings).items()
              if k not in ("weights", "min_confidence", "pixel_sigma", "hypotheses", "plausible_delta")
              and isinstance(v, (int, float)) and not isinstance(v, bool)}
    return GeometricSettingsInfo(weights={k: float(v) for k, v in asdict(settings.weights).items()}, window=window,
                                 min_confidence=settings.min_confidence, pixel_sigma=settings.pixel_sigma,
                                 hypotheses=settings.hypotheses, plausible_delta=settings.plausible_delta,
                                 values=values, proportions=dict(settings.proportions) if settings.proportions else None,
                                 proportions_model=proportions_model if settings.proportions else None)


def _lean_deg(X: np.ndarray) -> float | None:
    axis = X[INDEX["neck"]] - X[list(SUPPORT)].mean(axis=0)
    n = float(np.linalg.norm(axis))
    if n < 1e-6:
        return None
    return math.degrees(math.acos(float(np.clip(axis[1] / n, -1.0, 1.0))))


def _sigma(cov: np.ndarray) -> np.ndarray:
    return np.sqrt(np.maximum(np.trace(cov, axis1=1, axis2=2), 0.0))


def person_record(person: PersonWindow, f: Fit, settings: GeometricSettings) -> tuple[PersonSkeleton, np.ndarray]:
    """The stored skeleton and its mannequin's vertices."""
    c = person.centre
    frame = person.frames[c]
    cam = frame.camera
    X = f.best.X[c]
    image = project(cam, X)
    rays = X - cam.centre
    rays /= np.linalg.norm(rays, axis=1, keepdims=True)
    sigma, pose_sigma = _sigma(f.covariance), _sigma(f.pose_covariance)
    depth = depth_sigma(f.covariance, rays)
    box_height = frame.box[3] - frame.box[1]
    landmarks = frame.landmarks
    if landmarks is not None and f.best.swap:
        landmarks = np.asarray(landmarks).copy()
        for a, b in f.best.swap:
            landmarks[[a, b]] = landmarks[[b, a]]
    errors = landmark_errors(image, landmarks, box_height, settings.min_confidence, set())
    joints = [JointEstimate(
        name=n, world_m=_r(X[j]), image=None if not np.isfinite(image[j]).all() else _r(image[j], 2),
        evidence=f.evidence[j], sigma_m=_opt(sigma[j]), depth_sigma_m=_opt(depth[j]), pose_sigma_m=_opt(pose_sigma[j]),
        ambiguity_m=round(float(f.ambiguity_m[j]), 3),
        error_px=None if not np.isfinite(errors.error_px[j]) else round(float(errors.error_px[j]), 2))
        for j, n in enumerate(LANDMARKS)]
    support = X[list(SUPPORT)][:, [0, 2]].mean(axis=0)
    ground = frame.ground
    offset = None if ground is None else float(np.hypot(*(support - np.asarray(ground.pitch_m))))
    pelvis = INDEX["pelvis"]
    alternatives = []
    for a in f.alternatives:
        moved = np.linalg.norm(a.joints - X, axis=1)
        k = int(np.argmax(moved))
        alternatives.append(SkeletonAlternative(label=a.label, energy_delta=round(a.energy_delta, 3),
                                                moved_joint=LANDMARKS[k], moved_m=round(float(moved[k]), 3),
                                                keypoints_world=[_r(q) for q in a.joints]))
    swap_label = next((label for label, pairs in SWAPS if pairs == f.best.swap), None)
    notes = []
    if swap_label:
        notes.append(f"Fitted with the 2D landmarks' {('legs' if 'legs' in swap_label else 'left and right')} "
                     "swapped: that fits the geometry better than the labels as given.")
    prior = [n for n, e in zip(LANDMARKS, f.evidence) if e == "prior"]
    if prior:
        notes.append(f"Not seen in any frame of the window, placed by the priors only: {', '.join(prior)}.")
    if ground is not None and offset is not None:
        spread = float(np.sqrt(np.linalg.eigvalsh(np.asarray(ground.covariance_m2)).max()))
        if offset > 3 * spread + 0.3:
            notes.append(f"The fitted feet are {offset:.1f} m from the ground position "
                         f"({ground.method or 'unknown method'}, {spread:.2f} m one-sigma): the 2D feet or the "
                         "ground position is wrong.")
    if len(person.frames) == 1:
        notes.append("Fitted on the incident frame alone (no neighbouring frames).")
    record = PersonSkeleton(
        key=person.key, class_name=person.class_name, mesh=person.key, box=_r(frame.box, 2),
        frames=[fr.frame_index for fr in person.frames], incident=c,
        placement=SkeletonPlacement(
            stature_m=round(f.best.stature_m, 3), stature_sigma_m=_opt(f.stature_sigma_m),
            support_pitch_m=_r(support), ground_pitch_m=None if ground is None else _r(ground.pitch_m),
            ground_method=None if ground is None else ground.method, ground_offset_m=_opt(offset),
            lowest_m=round(float(X[:, 1].min()), 3), lean_deg=_opt(_lean_deg(X), 1),
            depth_sigma_m=_opt(depth[pelvis]), sigma_m=_opt(sigma[pelvis])),
        bone_lengths_m={g: round(float(v), 3) for g, v in zip(GROUPS, f.best.lengths_m)},
        energies={k: round(float(v), 3) for k, v in f.best.energies.items()}, energy=round(f.best.energy, 3),
        label_swap=swap_label, swap_margins={label: round(float(d), 3) for label, d in f.tried},
        reprojection=reprojection_report(errors, box_height), joints=joints,
        keypoints_world=[_r(q) for q in X],
        keypoints_image=[None if not np.isfinite(q).all() else _r(q, 2) for q in image],
        window_keypoints=[[_r(q) for q in Xt] for Xt in f.best.X], alternatives=alternatives,
        elapsed_s=round(f.elapsed_s, 3), notes=notes)
    thin = mannequin.uncertain(f.evidence, f.ambiguity_m, pose_sigma)
    return record, mannequin.vertices(X, thin, f.best.stature_m)


def reconstruct(people: list[PersonWindow], width: int, height: int, settings: GeometricSettings = GeometricSettings(),
                window: int = 0, window_info: WindowInfo | None = None, landmark_model: str | None = None,
                person_notes: dict[str, str] | None = None, proportions_model: str | None = None,
                progress: Callable[[str, int, int], None] | None = None) -> GeometricResult:
    """Approach B for one frame's people (each with their window). ``progress``
    is told before each person (``appearance.Progress``)."""
    start = time.perf_counter()
    skipped: list[SkippedPerson] = []
    out: list[PersonSkeleton] = []
    meshes: list[tuple[str, np.ndarray]] = []
    for n, person in enumerate(people):
        if progress is not None:
            progress("fitting", n, len(people))
        frame = person.frames[person.centre]
        if frame.box[3] - frame.box[1] < MIN_BOX_HEIGHT:
            skipped.append(SkippedPerson(key=person.key, reason=f"shorter than {MIN_BOX_HEIGHT:.0f} px in the frame"))
            continue
        if frame.landmarks is None or not np.isfinite(np.asarray(frame.landmarks)[:, 0]).any():
            skipped.append(SkippedPerson(key=person.key, reason="no 2D landmarks in the incident frame"))
            continue
        try:
            f = fit(person, settings)
        except ValueError as exc:
            skipped.append(SkippedPerson(key=person.key, reason=str(exc)))
            continue
        record, verts = person_record(person, f, settings)
        if person_notes and person.key in person_notes:
            record = record.model_copy(update={"notes": [*record.notes, person_notes[person.key]]})
        out.append(record)
        meshes.append((person.key, verts.astype(np.float32)))
    info = window_info or WindowInfo(used=any(len(p.frames) > 1 for p in people), window=window)
    bodies = FrameSkeletons(
        approach="geometric", created_at=datetime.now(timezone.utc), width=width, height=height,
        settings=settings_info(settings, window, proportions_model), landmark_model=landmark_model, window=info, people=out,
        skipped=skipped, landmarks=list(LANDMARKS), elapsed_s=round(time.perf_counter() - start, 3))
    return GeometricResult(bodies, meshes, mannequin.faces())

"""Approach C for one incident frame: approach A's bodies, then each fitted
(``fit``), stored as ``FrameHybrid`` with the fitted meshes."""

from __future__ import annotations

import math
import time
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from typing import Protocol

import numpy as np

from backend.vision.calibration.camera_model.camera import Camera
from backend.vision.pose.landmarks import INDEX, LANDMARKS

from ..appearance import (
    AppearanceSettings,
    BodyEstimator,
    Estimated,
    PersonInput,
    Progress,
    estimate,
    part_of,
    prompt_info,
)
from ..geometric.problem import GroundEvidence
from ..geometric.skeleton import body_frame
from ..mhr import MHR_INDEX, SUPPORT, to_canonical
from ..models import (
    FrameHybrid,
    HiddenInfo,
    HybridCorrection,
    HybridPlacement,
    HybridSettingsInfo,
    HybridStart,
    PersonHybrid,
)
from ..placement import CameraFrameBody, place
from ..scoring import landmark_errors, project, reprojection_report, silhouette, silhouette_iou
from .body import FREE_DOFS
from .hidden import Help, fit_hidden
from .fit import TERMS, FitResult, FitTarget, HybridSettings, PersonFit, Start, fit, stature_prior

#: A turn of the whole body beyond this (degrees) is reported.
LARGE_TURN_DEG = 30.0
#: The fit ending this many pixels further from the 2D landmarks than its start is reported.
WORSE_PX = 1.0


@dataclass(frozen=True)
class HybridResult:
    bodies: FrameHybrid
    meshes: list[tuple[str, np.ndarray]]
    faces: np.ndarray
    #: The fits themselves (start and fitted bodies), in ``bodies.people`` order.
    fits: list[PersonFit]


class FitMemory(Protocol):
    """Keeps fitted people. A person's fit rests on nobody else's, so when
    one person changed only they are fitted again."""

    def key(self, camera: Camera, settings: HybridSettings, target: FitTarget, estimate, fallback: np.ndarray) -> str: ...

    def get(self, key: str) -> PersonFit | None: ...

    def put(self, key: str, fit: PersonFit) -> None: ...


def _r(values, digits: int = 3):
    return tuple(round(float(v), digits) for v in values)


def _opt(v: float | None, digits: int = 3) -> float | None:
    return None if v is None or not np.isfinite(v) else round(float(v), digits)


def _lean(axis: np.ndarray) -> float | None:
    n = float(np.linalg.norm(axis))
    if n < 1e-9:
        return None
    return math.degrees(math.acos(float(np.clip(axis[1] / n, -1.0, 1.0))))


def _feet_lean(kp: np.ndarray) -> float | None:
    return _lean(kp[MHR_INDEX["neck"]] - kp[list(SUPPORT)].mean(axis=0))


def _trunk_lean(kp: np.ndarray) -> float | None:
    return _lean(kp[MHR_INDEX["neck"]] - (kp[MHR_INDEX["left_hip"]] + kp[MHR_INDEX["right_hip"]]) / 2)


def _hips(kp: np.ndarray) -> np.ndarray:
    return (kp[MHR_INDEX["left_hip"]] + kp[MHR_INDEX["right_hip"]]) / 2


def _support(kp: np.ndarray) -> np.ndarray:
    return kp[list(SUPPORT)][:, [0, 2]].mean(axis=0)


def settings_info(settings: HybridSettings, offsets_model: str | None = None) -> HybridSettingsInfo:
    values = {k: float(v) for k, v in asdict(settings).items()
              if k not in ("weights", "min_confidence", "pixel_sigma", "uncertainty", "landmark_offsets")
              and isinstance(v, (int, float)) and not isinstance(v, bool)}
    offsets = None
    if settings.landmark_offsets is not None:
        offsets = {n: round(float(v), 5) for n, v in zip(LANDMARKS, settings.landmark_offsets) if v != 0}
    return HybridSettingsInfo(weights={k: float(v) for k, v in asdict(settings.weights).items()},
                              min_confidence=settings.min_confidence, pixel_sigma=settings.pixel_sigma, values=values,
                              free_pose_parameters=len(FREE_DOFS), landmark_offsets=offsets,
                              offsets_model=offsets_model if offsets is not None else None)


def correction(f: PersonFit, camera: Camera) -> HybridCorrection:
    """What the fit changed (``HybridCorrection``)."""
    h0, h1 = _hips(f.start_keypoints), _hips(f.keypoints)
    ray = h0 - camera.centre
    ray /= np.linalg.norm(ray)
    c0, c1 = to_canonical(f.start_keypoints), to_canonical(f.keypoints)
    a0, a1 = body_frame(c0), body_frame(c1)

    def heading(axes):
        fwd = axes[:, 2]
        return math.atan2(fwd[0], fwd[2])

    facing = math.degrees((heading(a1) - heading(a0) + math.pi) % (2 * math.pi) - math.pi)
    tilt = math.degrees(math.acos(float(np.clip(a0[:, 1] @ a1[:, 1], -1.0, 1.0))))
    turn = math.degrees(math.acos(float(np.clip((np.trace(f.rotation) - 1) / 2, -1.0, 1.0))))
    # The pose alone: model-frame landmarks about the hips' middle, at the fitted size.
    b0, b1 = to_canonical(f.start_body_keypoints), to_canonical(f.body_keypoints)
    size = f.world_scale
    moved = np.linalg.norm((b1 - b1[INDEX["pelvis"]]) - (b0 - b0[INDEX["pelvis"]]), axis=1) * size
    ok = np.isfinite(moved)
    k = int(np.nanargmax(np.where(ok, moved, -1.0)))
    deg = np.degrees(f.delta)
    return HybridCorrection(
        moved_m=round(float(np.linalg.norm(h1 - h0)), 3), along_ray_m=round(float((h1 - h0) @ ray), 3),
        scale=round(f.scale, 4), rotation_deg=round(turn, 1), facing_deg=round(facing, 1), tilt_deg=round(tilt, 1),
        pose_median_m=round(float(np.median(moved[ok])), 3), pose_max_m=round(float(moved[k]), 3),
        pose_max_landmark=LANDMARKS[k], pose_rms_deg=round(float(np.sqrt(np.mean(deg ** 2))), 2),
        pose_max_deg=round(float(np.abs(deg).max()), 1))


def _notes(f: PersonFit, target: FitTarget, corr: HybridCorrection, start_px: float | None,
           fit_px: float | None, offset: float | None) -> list[str]:
    notes = []
    if f.self_targets:
        notes.append("No usable 2D landmarks: the body was held to its own start projection (the body model's), "
                     "and fitted to the ground and the priors.")
    if abs(corr.rotation_deg) > LARGE_TURN_DEG:
        notes.append(f"The fit turned the whole body by {corr.rotation_deg:.0f}° (facing {corr.facing_deg:+.0f}°) "
                     "from the body model's orientation: the model and the 2D landmarks disagreed about it.")
    mu, sd = stature_prior(target.class_name)
    if abs(f.stature_m - mu) > 3 * sd:
        notes.append(f"Height {f.stature_m:.2f} m is far from the usual {mu:.2f} ± {sd:.2f} m: the image and the "
                     "ground put the body there against the prior (off the ground, or the feet misread?).")
    g = target.ground
    if g is not None and offset is not None:
        spread = float(np.sqrt(np.linalg.eigvalsh(np.asarray(g.covariance_m2)).max()))
        if offset > 3 * spread + 0.3:
            notes.append(f"The fitted feet are {offset:.1f} m from the ground position ({g.method or 'unknown method'}, "
                         f"{spread:.2f} m one-sigma): the 2D feet or the ground position is wrong. So far from the "
                         "image's evidence, the ground position hardly pulls the body.")
    if start_px is not None and fit_px is not None and fit_px > start_px + WORSE_PX:
        notes.append(f"The fit is further from the 2D landmarks than its start ({start_px:.1f} → {fit_px:.1f} px): "
                     "the ground, the height or the priors pulled against them (see the energies).")
    return notes


def reconstruct(image_rgb: np.ndarray, camera: Camera, people: list[PersonInput], estimator: BodyEstimator,
                grounds: dict[str, GroundEvidence] | None = None, settings: HybridSettings = HybridSettings(),
                appearance: AppearanceSettings = AppearanceSettings(), landmark_model: str | None = None,
                offsets_model: str | None = None, progress: Progress | None = None,
                fits: FitMemory | None = None, helps: dict[str, Help] | None = None) -> HybridResult:
    """Approach C for one frame: approach A's estimate (steps 1-3) and
    ``contact`` placement as the start, then the fit. ``grounds`` are the
    people's ground positions with their spreads (by key); ``estimator``
    must offer ``posable``; people in ``fits`` are not fitted again; ``helps``:
    who is partly hidden, by key (``hidden``). Raises what the estimator raises."""
    start = time.perf_counter()
    est = estimate(image_rgb, camera, people, estimator, appearance, progress)
    return from_estimates(image_rgb.shape[:2], camera, est, estimator, grounds, settings, appearance, landmark_model,
                          start, offsets_model, progress, fits, helps)


def from_estimates(shape: tuple[int, int], camera: Camera, est: Estimated, estimator, grounds: dict[str, GroundEvidence] | None = None,
                   settings: HybridSettings = HybridSettings(), appearance: AppearanceSettings = AppearanceSettings(),
                   landmark_model: str | None = None, started: float | None = None,
                   offsets_model: str | None = None, progress: Progress | None = None,
                   fits: FitMemory | None = None, helps: dict[str, Help] | None = None) -> HybridResult:
    """The fit and the record, from the body model's estimates (``estimate``)."""
    start = time.perf_counter() if started is None else started
    targets, starts, fallback = start_targets(camera, est, grounds)
    people: list[PersonFit | None] = [None] * len(targets)
    hidden = [i for i, t in enumerate(targets) if t.key in (helps or {})]
    keys: list[str] = []
    if fits is not None:
        keys = [fits.key(camera, settings, t, e, f) for t, e, f in zip(targets, est.estimates, fallback)]
        people = [fits.get(k) for k in keys]
    todo = [i for i, f in enumerate(people) if f is None and i not in hidden]
    result = (fit(lambda rows: estimator.posable([est.estimates[todo[r]] for r in rows]), camera,
                  [targets[i] for i in todo], settings, [fallback[i] for i in todo],
                  part_of(progress, "fitting")) if todo else FitResult([], 0, 0.0))
    for i, f in zip(todo, result.people):
        people[i] = f
        if fits is not None:
            fits.put(keys[i], f)
    about = {}
    for i in hidden:
        people[i], about[targets[i].key] = _hidden(estimator, camera, targets[i], est.estimates[i], fallback[i], helps[targets[i].key],
                                                   settings, fits)
    return build(shape, camera, est, targets, starts, people, settings, appearance, landmark_model, start,
                 offsets_model, result.elapsed_s, result.evaluations, hidden=about)


def _hidden(estimator, camera: Camera, target: FitTarget, estimate_, fallback: np.ndarray, help_: Help, settings: HybridSettings,
            fits: FitMemory | None = None) -> tuple[PersonFit, HiddenInfo]:
    """Someone partly hidden (``hidden.fit_hidden``), and what the record says of it."""
    known = help_.known
    about = HiddenInfo() if known is None else HiddenInfo(
        frames=list(known.frames), stature_m=round(known.stature_m, 3), stature_sigma_m=round(known.stature_sigma_m, 3))
    key = fits.key(camera, settings, (target, help_), estimate_, fallback) if fits is not None else None
    found = fits.get(key) if fits is not None else None
    if found is None:
        found = fit_hidden(estimator, camera, target, estimate_, fallback, help_, settings)
        if fits is not None:
            fits.put(key, found)
    return found, about


def start_targets(camera: Camera, est: Estimated, grounds: dict[str, GroundEvidence] | None = None):
    """Each estimated person's fit target, approach A's ``contact``
    placement of them (the start) and its projection (the 2D stand-in)."""
    grounds = grounds or {}
    targets: list[FitTarget] = []
    starts, fallback = [], []
    for p, e in zip(est.people, est.estimates):
        body = CameraFrameBody(e.vertices, e.keypoints, e.rest_height_m)
        placed = place(camera, body, "contact", p.anchor)
        translation = e.translation if e.translation is not None else np.zeros(3)
        # The shift ``anchored`` added after scaling (zero for ``contact``).
        shift = placed.shift
        starts.append(placed)
        fallback.append(to_canonical(project(camera, placed.keypoints)))
        targets.append(FitTarget(key=p.key, class_name=p.class_name, box=p.box, landmarks=p.landmarks,
                                 ground=grounds.get(p.key), start=Start(translation=np.asarray(translation, np.float64),
                                                                        scale=placed.scale, shift=shift,
                                                                        rest_height_m=e.rest_height_m)))
    return targets, starts, fallback


def build(shape: tuple[int, int], camera: Camera, est: Estimated, targets: list[FitTarget], starts: list,
          fits: list[PersonFit], settings: HybridSettings, appearance: AppearanceSettings, landmark_model: str | None,
          started: float, offsets_model: str | None, fit_elapsed_s: float, evaluations: int,
          sequences: dict | None = None, sequence_info=None, hidden: dict[str, HiddenInfo] | None = None) -> HybridResult:
    """The record and meshes of fitted people (``fits`` in ``est.people``
    order); ``sequences`` is per key what a fit over neighbouring frames
    adds (``PersonSequenceInfo``), ``sequence_info`` the record's."""
    h, w = shape
    faces = est.faces
    sequences = sequences or {}
    records: list[PersonHybrid] = []
    meshes: list[tuple[str, np.ndarray]] = []
    for i, (p, e, req, mask, t, placed, f) in enumerate(zip(est.people, est.estimates, est.requests, est.refined,
                                                             targets, starts, fits)):
        box_height = p.box[3] - p.box[1]
        clicked = set(e.clicks)
        start_err = landmark_errors(to_canonical(project(camera, f.start_keypoints)), p.landmarks, box_height,
                                    settings.min_confidence, clicked)
        world26 = to_canonical(f.keypoints)
        image26 = to_canonical(project(camera, f.keypoints))
        errors = landmark_errors(image26, p.landmarks, box_height, settings.min_confidence, clicked)
        iou0 = iou1 = None
        if mask is not None:
            occ = est.occluders(i)
            drawn, origin = silhouette(camera, f.start_vertices, faces, p.box, (h, w))
            iou0 = silhouette_iou(drawn, origin, mask, occ)
            drawn, origin = silhouette(camera, f.vertices, faces, p.box, (h, w))
            iou1 = silhouette_iou(drawn, origin, mask, occ)
        g = t.ground
        support = _support(f.keypoints)
        offset = None if g is None else float(np.hypot(*(support - np.asarray(g.pitch_m))))
        offset0 = None if g is None else float(np.hypot(*(_support(f.start_keypoints) - np.asarray(g.pitch_m))))
        corr = correction(f, camera)
        _, start_px = start_err.summary()
        _, fit_px = errors.summary()
        rotation = f.world_rotation
        params = {**f.params,
                  "world_pivot": [round(float(v), 6) for v in f.pivot],
                  "body_pivot": [round(float(v), 6) for v in f.body_pivot],
                  "world_scale": [round(f.world_scale, 6)],
                  "world_rotation": [round(float(v), 6) for v in rotation.ravel()]}
        records.append(PersonHybrid(
            key=p.key, class_name=p.class_name, mesh=p.key, box=_r(p.box, 2), clicks=list(e.clicks),
            prompt_note=req.candidates.reason if not e.clicks else None,
            masked=req.mask is not None and est.info.uses_mask,
            placement=HybridPlacement(
                stature_m=round(f.stature_m, 3), stature_sigma_m=_opt(f.stature_sigma_m),
                depth_sigma_m=_opt(f.depth_sigma_m), position_sigma_m=_opt(f.position_sigma_m),
                model_stature_m=round(e.rest_height_m, 3), support_pitch_m=_r(support),
                ground_pitch_m=None if g is None else _r(g.pitch_m), ground_method=None if g is None else g.method,
                ground_offset_m=_opt(offset), lowest_m=round(float(f.vertices[:, 1].min()), 3),
                lean_deg=_opt(_feet_lean(f.keypoints), 1), trunk_lean_deg=_opt(_trunk_lean(f.keypoints), 1)),
            start=HybridStart(
                mode=placed.mode, stature_m=round(placed.stature_m, 3), ground_offset_m=_opt(offset0),
                lean_deg=_opt(_feet_lean(f.start_keypoints), 1), trunk_lean_deg=_opt(_trunk_lean(f.start_keypoints), 1),
                lowest_m=round(float(f.start_vertices[:, 1].min()), 3), reprojection_median_px=_opt(start_px, 2),
                silhouette_iou=_opt(iou0), energies={k: round(v, 3) for k, v in f.start_energies.items()},
                energy=round(sum(f.start_energies.values()), 3)),
            correction=corr,
            energies={k: round(f.energies[k], 3) for k in TERMS}, energy=round(sum(f.energies.values()), 3),
            reprojection=reprojection_report(errors, box_height), silhouette_iou=_opt(iou1),
            keypoints_world=[None if not np.isfinite(q).all() else _r(q) for q in world26],
            keypoints_image=[None if not np.isfinite(q).all() else _r(q, 2) for q in image26],
            params=params, notes=_notes(f, t, corr, start_px, fit_px, offset), sequence=sequences.get(p.key),
            hidden=(hidden or {}).get(p.key)))
        meshes.append((p.key, f.vertices.astype(np.float32)))
    bodies = FrameHybrid(
        approach="hybrid", created_at=datetime.now(timezone.utc), width=w, height=h, model=est.info,
        prompts=prompt_info(appearance.prompts, est.info, landmark_model),
        settings=settings_info(settings, offsets_model),
        people=records, skipped=est.skipped, landmarks=list(LANDMARKS), elapsed_s=round(time.perf_counter() - started, 3),
        fit_elapsed_s=round(fit_elapsed_s, 3), evaluations=evaluations, sequence=sequence_info)
    return HybridResult(bodies, meshes, faces, fits)


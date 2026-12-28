"""Approach C for the incident frame, fitted over the person's neighbouring
frames (``fit``): the app's use of the temporal fit.

The neighbouring frames come from the caller (``backend.api.body_sequences``:
the video, the player tracks, the camera track): per frame its image,
camera and the people in it as approach A's inputs (box, mask, 2D
landmarks, ground anchor) with their tracked ground evidence. SAM 3D Body
is run on each; every person's estimates form their sequence, fitted
together (one height, the landmarks' acceleration); the incident frame's
fitted body is stored as approach C's record (``FrameHybrid``), with what
the sequence changed (``PersonSequenceInfo``).

The record's start (``HybridStart``) stays approach A's placement of the
incident frame, so the panel shows what the whole fit changed. Its
energies are the person's over all their frames.

Someone partly hidden behind another person is hidden in the neighbouring frames too,
so those say nothing more of them: they are fitted from frames in which they are in the
clear (``hybrid.hidden``), and not over these.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field

import numpy as np
import torch

from backend.vision.calibration.camera_model.camera import Camera

from ..appearance import AppearanceSettings, PersonInput, Progress, estimate, part_of
from ..geometric.problem import GroundEvidence
from ..hybrid.fit import PersonFit, rotation_matrix
from ..hybrid.frame import HybridResult, _hidden, build, start_targets
from ..hybrid.hidden import Help
from ..mhr import MHR_INDEX, to_canonical
from ..models import PersonSequenceInfo, SequenceInfo
from . import metrics
from .fit import TemporalSettings, fit_sequences
from .methods import per_frame_appearance, temporal_starts
from .placement import PlacementSettings
from .sequence import BodySequence, FrameInput, PersonSequence


@dataclass(frozen=True)
class NeighbourFrame:
    frame_index: int
    time_s: float
    image_rgb: np.ndarray
    camera: Camera
    #: The people of the incident frame seen in this one (keys as there).
    people: list[PersonInput]
    grounds: dict[str, GroundEvidence | None] = field(default_factory=dict)


def _median(values: np.ndarray) -> float | None:
    v = np.asarray(values, np.float64)
    v = v[np.isfinite(v)]
    return None if len(v) == 0 else round(float(np.median(v)), 2)


def reconstruct(image_rgb: np.ndarray, camera: Camera, people: list[PersonInput], estimator,
                grounds: dict[str, GroundEvidence | None], incident_frame: int, incident_time_s: float,
                neighbours: list[NeighbourFrame], settings: TemporalSettings = TemporalSettings(),
                appearance: AppearanceSettings = AppearanceSettings(), landmark_model: str | None = None,
                offsets_model: str | None = None, info: SequenceInfo | None = None,
                placement: PlacementSettings = PlacementSettings(), progress: Progress | None = None,
                helps: dict[str, Help] | None = None) -> HybridResult:
    """Approach C over each person's frames; the incident frame's record."""
    started = time.perf_counter()

    def seen(frame: int) -> Progress | None:
        # The bodies of every frame are one part, a frame after another.
        if progress is None:
            return None

        def tell(part: str, done: int, total: int) -> None:
            if part == "loading" and frame == 0:
                progress(part, done, total)
            else:
                progress("bodies", 1000 * frame + 1000 * done // max(1, total), 1000 * (1 + len(neighbours)))
        return tell

    helps = helps or {}
    est = estimate(image_rgb, camera, people, estimator, appearance, seen(0))
    per_key: dict[str, list[tuple[float, FrameInput, object]]] = {}
    for p, e in zip(est.people, est.estimates):
        per_key[p.key] = [(incident_time_s, FrameInput(incident_frame, incident_time_s, camera, p.box, p.landmarks,
                                                       grounds.get(p.key)), e)]
    bodies = 0
    for k, nb in enumerate(neighbours, 1):
        inputs = [q for q in nb.people if q.key in per_key and q.key not in helps]
        if not inputs:
            continue
        ne = estimate(nb.image_rgb, nb.camera, inputs, estimator, appearance, seen(k))
        for q, e in zip(ne.people, ne.estimates):
            per_key[q.key].append((nb.time_s, FrameInput(nb.frame_index, nb.time_s, nb.camera, q.box, q.landmarks,
                                                         nb.grounds.get(q.key)), e))
            bodies += 1
    sequences, estimates = [], []
    followed = [i for i, p in enumerate(est.people) if p.key not in helps]
    for p in (est.people[i] for i in followed):
        items = sorted(per_key[p.key], key=lambda x: (x[0], x[1].frame_index))
        frames = tuple(fr for _, fr, _ in items)
        centre = next(i for i, fr in enumerate(frames) if fr.frame_index == incident_frame)
        sequences.append(PersonSequence(p.key, p.class_name, frames, centre))
        estimates.append([e for _, _, e in items])
    targets, starts, fallback = start_targets(camera, est, grounds)
    seq_starts = temporal_starts(estimator.posable, sequences, estimates, placement)
    res = fit_sequences(estimator.posable, seq_starts, settings, part_of(progress, "fitting")) if seq_starts else None
    fits: list[PersonFit | None] = [None] * len(est.people)
    extra: dict[str, PersonSequenceInfo] = {}
    about = {}
    for i, p in enumerate(est.people):
        if p.key in helps:
            fits[i], about[p.key] = _hidden(estimator, camera, targets[i], est.estimates[i], fallback[i], helps[p.key], settings.hybrid)
    for n, (i, seq, st, sf) in enumerate(zip(followed, sequences, seq_starts, res.people if res else [])):
        p, c = est.people[i], seq.centre
        placed = starts[i]
        e = est.estimates[i]
        translation = np.zeros(3) if e.translation is None else np.asarray(e.translation, np.float64)
        locked = st.estimates[c]
        params = estimator.posable([locked]).params(sf.delta[c][None])[0]
        R = rotation_matrix(torch.as_tensor(sf.turn[c][None])).numpy()[0]
        hips0 = (placed.keypoints[MHR_INDEX["left_hip"]] + placed.keypoints[MHR_INDEX["right_hip"]]) / 2
        fits[i] = PersonFit(
            vertices=sf.vertices[c], keypoints=sf.keypoints[c], start_vertices=placed.vertices,
            start_keypoints=placed.keypoints, body_keypoints=sf.body_keypoints[c],
            start_body_keypoints=np.asarray(e.keypoints, np.float64) - translation, stature_m=sf.stature_m,
            scale=sf.stature_m / max(placed.stature_m, 1e-6), rotation=R, move=sf.pivots[c] - hips0,
            delta=sf.delta[c], pivot=sf.pivots[c], body_pivot=sf.body_pivots[c], world_scale=float(sf.world_scales[c]),
            world_rotation=R @ camera.rotation.T, energies=sf.energies, start_energies=sf.start_energies,
            params=params, self_targets=not _has_2d(seq.frames[c].landmarks, settings.hybrid.min_confidence))
        a = per_frame_appearance(seq, estimates[n])
        fitted = BodySequence("fit", np.stack([to_canonical(k) for k in sf.keypoints]), sf.vertices[:, :, 1].min(1),
                              np.full(len(seq.frames), sf.stature_m))
        ma, mf = metrics.stability(a, seq), metrics.stability(fitted, seq)
        extra[p.key] = PersonSequenceInfo(
            frames=[f.frame_index for f in seq.frames], stature_m=round(sf.stature_m, 3),
            per_frame_stature_m=round(float(np.median(a.stature_m)), 3),
            per_frame_stature_sd_m=round(float(np.std(a.stature_m)), 3),
            pose_accel_start=_median(ma["pose_accel"]), pose_accel=_median(mf["pose_accel"]),
            root_accel_start=_median(ma["root_accel"]), root_accel=_median(mf["root_accel"]))
    if info is None:
        info = SequenceInfo(used=any(len(s.frames) > 1 for s in sequences))
    info = info.model_copy(update={"bodies": bodies, "accel_sigma": settings.accel_sigma})
    return build(image_rgb.shape[:2], camera, est, targets, starts, fits, settings.hybrid, appearance, landmark_model,
                 started, offsets_model, res.elapsed_s if res else 0.0, res.evaluations if res else 0, extra, info, about)


def _has_2d(landmarks: np.ndarray | None, min_confidence: float) -> bool:
    if landmarks is None:
        return False
    lm = np.asarray(landmarks, np.float64)
    return bool((np.isfinite(lm[:, 0]) & (lm[:, 2] >= min_confidence)).any())


__all__ = ["NeighbourFrame", "reconstruct"]

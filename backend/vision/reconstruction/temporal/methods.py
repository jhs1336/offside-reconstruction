"""Every way of reconstructing a person over their frames, each giving a
``BodySequence``, from the same per-frame SAM 3D Body estimates.

- ``per_frame_appearance``: approach A in every frame on its own (its own
  shape, size and contact placement): the baseline.
- ``smoothed_appearance``: A made consistent over time without a fit
  (``smoothing``): locked shape, smoothed pose and orientation, one size,
  smoothed depth. Its settings turn each part on or off.
- ``per_frame_hybrid``: approach C in every frame on its own.
- ``temporal_hybrid``: C over the sequence (``fit``).

``estimates[t]`` is the body model's estimate of the person in frame ``t``
of the sequence (``sam3d.BodyEstimate``, camera frame) or ``None`` where
there is none (too small); a sequence with a missing estimate is cut to
the frames that have one by the caller.
"""

from __future__ import annotations

import numpy as np

from backend.vision.world.frames import camera_vectors_to_world

from ..hybrid.fit import FitTarget, HybridSettings, Start
from ..hybrid.fit import fit as fit_frame
from ..mhr import MHR_INDEX, to_canonical
from ..placement import CameraFrameBody, place
from ..scoring import project
from .fit import SequenceStart, TemporalSettings, fit_sequences
from .placement import PlacementSettings, place_sequence
from .sequence import BodySequence, PersonSequence
from .smoothing import SmoothingSettings, evaluate, rest_heights, smooth_params

_HIPS = (MHR_INDEX["left_hip"], MHR_INDEX["right_hip"])


def _pivot(kp: np.ndarray) -> np.ndarray:
    return kp[list(_HIPS)].mean(0)


def _airborne_anchor(seq: PersonSequence, t: int):
    from ..placement import GroundAnchor

    g = seq.frames[t].ground
    if g is None:
        return None
    return GroundAnchor(tuple(g.pitch_m), g.airborne_height_m)


def per_frame_appearance(seq: PersonSequence, estimates: list, method: str = "A, per frame") -> BodySequence:
    """A in every frame: the model's own body, contact placement."""
    kps, lowest, stature, verts = [], [], [], []
    for t, (f, e) in enumerate(zip(seq.frames, estimates)):
        placed = place(f.camera, CameraFrameBody(e.vertices, e.keypoints, e.rest_height_m), "contact",
                       _airborne_anchor(seq, t))
        kps.append(to_canonical(placed.keypoints))
        lowest.append(placed.lowest_m)
        stature.append(placed.stature_m)
        verts.append(placed.vertices)
    return BodySequence(method, np.stack(kps), np.array(lowest), np.array(stature), verts)


def _camera_bodies(seq: PersonSequence, verts: list[np.ndarray], kps: list[np.ndarray]):
    """World-axes bodies about their pivots, rays and image-consistent distances."""
    local_v, local_k, rays, dist, low = [], [], [], [], []
    for f, v, k in zip(seq.frames, verts, kps):
        piv = _pivot(k)
        local_v.append(camera_vectors_to_world(f.camera, v - piv))
        local_k.append(camera_vectors_to_world(f.camera, k - piv))
        d = camera_vectors_to_world(f.camera, piv)[0]
        n = float(np.linalg.norm(d))
        rays.append(d / n)
        dist.append(n)
        low.append(float(local_v[-1][:, 1].min()))
    return local_v, local_k, np.array(rays), np.array(dist), np.array(low)


def _place(seq: PersonSequence, verts, kps, rest: float, settings: PlacementSettings):
    local_v, local_k, rays, dist, low = _camera_bodies(seq, verts, kps)
    centre = np.stack([f.camera.centre for f in seq.frames])
    heights = np.nan_to_num(seq.airborne(), nan=0.0)
    placed = place_sequence(centre, rays, dist, low, heights, seq.times, rest, settings)
    return placed, local_v, local_k


def smoothed_appearance(posable, seq: PersonSequence, estimates: list, settings: SmoothingSettings = SmoothingSettings(),
                        method: str = "A, smoothed") -> BodySequence:
    """A made consistent over the sequence (``smoothing``), placed with one size."""
    cameras = [f.camera for f in seq.frames]
    changed = settings.lock_shape or settings.pose_cutoff_hz is not None or settings.rotation_cutoff_hz is not None
    est = smooth_params(estimates, cameras, seq.times, settings) if changed else list(estimates)
    if changed:
        verts, kps = evaluate(posable, est)
    else:
        verts, kps = [e.vertices for e in est], [e.keypoints for e in est]
    rest = (float(rest_heights(posable, est[:1])[0]) if settings.lock_shape
            else float(np.median([e.rest_height_m for e in est])))
    placed, local_v, local_k = _place(seq, verts, kps, rest, settings.placement)
    wv = [placed.world(t, v) for t, v in enumerate(local_v)]
    wk = [placed.world(t, k) for t, k in enumerate(local_k)]
    stature = placed.sizes * (rest if settings.lock_shape else np.array([e.rest_height_m for e in est]))
    return BodySequence(method, np.stack([to_canonical(k) for k in wk]), np.array([v[:, 1].min() for v in wv]),
                        np.asarray(stature, np.float64), wv, notes=list(placed.notes))


def per_frame_hybrid(posable, sequences: list[PersonSequence], estimates: list[list],
                     settings: HybridSettings = HybridSettings(uncertainty=False),
                     method: str = "C, per frame") -> list[BodySequence]:
    """C in every frame on its own; the frames' people fitted together, as the app does."""
    by_frame: dict[int, list[tuple[int, int]]] = {}
    for p, seq in enumerate(sequences):
        for t, f in enumerate(seq.frames):
            by_frame.setdefault(f.frame_index, []).append((p, t))
    out = {(p, t): None for p, seq in enumerate(sequences) for t in range(len(seq.frames))}
    for frame_index, items in sorted(by_frame.items()):
        camera = sequences[items[0][0]].frames[items[0][1]].camera
        targets, fallback, ests = [], [], []
        for p, t in items:
            seq, e = sequences[p], estimates[p][t]
            fr = seq.frames[t]
            placed = place(camera, CameraFrameBody(e.vertices, e.keypoints, e.rest_height_m), "contact",
                           _airborne_anchor(seq, t))
            shift = placed.shift
            translation = e.translation if e.translation is not None else np.zeros(3)
            targets.append(FitTarget(key=seq.key, class_name=seq.class_name, box=fr.box, landmarks=fr.landmarks,
                                     ground=fr.ground, start=Start(np.asarray(translation, np.float64), placed.scale,
                                                                   shift, e.rest_height_m)))
            fallback.append(to_canonical(project(camera, placed.keypoints)))
            ests.append(e)
        res = fit_frame(lambda rows, ests=ests: posable([ests[r] for r in rows]), camera, targets, settings, fallback)
        for (p, t), f in zip(items, res.people):
            out[(p, t)] = f
    result = []
    for p, seq in enumerate(sequences):
        fits = [out[(p, t)] for t in range(len(seq.frames))]
        result.append(BodySequence(method, np.stack([to_canonical(f.keypoints) for f in fits]),
                                   np.array([f.vertices[:, 1].min() for f in fits]),
                                   np.array([f.stature_m for f in fits]), [f.vertices for f in fits]))
    return result


def temporal_starts(posable, sequences: list[PersonSequence], estimates: list[list],
                    placement: PlacementSettings = PlacementSettings()) -> list[SequenceStart]:
    """Each person's locked-shape estimates and the shared-size start."""
    from .smoothing import lock_shapes

    starts = []
    for seq, est in zip(sequences, estimates):
        locked = lock_shapes(est)
        verts, kps = evaluate(posable, locked)
        rest = float(rest_heights(posable, locked[:1])[0])
        placed, _, local_k = _place(seq, verts, kps, rest, placement)
        world_k = [placed.world(t, k) for t, k in enumerate(local_k)]
        fallback = np.stack([to_canonical(project(f.camera, k)) for f, k in zip(seq.frames, world_k)])
        body_pivots = np.stack([_pivot(k) - (np.zeros(3) if e.translation is None else e.translation)
                                for k, e in zip(kps, locked)])
        starts.append(SequenceStart(sequence=seq, estimates=locked, pivots=placed.pivots, body_pivots=body_pivots,
                                    fallback_2d=fallback, stature_m=float(placed.sizes[0] * rest), rest_height_m=rest))
    return starts


def temporal_hybrid(posable, sequences: list[PersonSequence], estimates: list[list],
                    settings: TemporalSettings = TemporalSettings(), placement: PlacementSettings = PlacementSettings(),
                    method: str = "C, temporal") -> tuple[list[BodySequence], object]:
    """C over each sequence (``fit``); also returns the fit result."""
    starts = temporal_starts(posable, sequences, estimates, placement)
    res = fit_sequences(posable, starts, settings)
    out = []
    for f, st in zip(res.people, starts):
        T = len(st.sequence.frames)
        out.append(BodySequence(method, np.stack([to_canonical(k) for k in f.keypoints]),
                                f.vertices[:, :, 1].min(1), np.full(T, f.stature_m), list(f.vertices)))
    return out, res

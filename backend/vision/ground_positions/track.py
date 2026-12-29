"""Ground positions of tracked people, frame by frame (see ``temporal``)."""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass, field

import numpy as np

from .contact import (
    DEFAULT_CONTACT,
    ContactSettings,
    FootEstimate,
    best_estimate,
    candidates,
    covariance,
    error_of,
    position_model,
)
from .flights import Flight, Seen, camera_moved, find_flights, lower_foot, seen_along
from .models import AirborneSpan, FootPosition, GroundMethod, TrackGroundPosition
from .projection import GroundProjector
from .temporal import (
    DEFAULT_TEMPORAL,
    TemporalSettings,
    away_from_camera,
    fill_gaps,
    ground_path,
)


@dataclass
class TrackInput:
    """One observation of a tracked person."""

    track_id: int
    frame_index: int
    time_s: float
    box: np.ndarray
    #: Keypoints ``(K, 3)``, or ``None`` when the pose was not estimated.
    points: np.ndarray | None
    #: The frame's calibration; ``None``: not calibrated (no position).
    projector: GroundProjector | None
    #: The mask's contact point (image), when there is one.
    mask_point: np.ndarray | None = None
    key: str = ""
    #: Which keypoints lie on someone nearer the camera (``flights.covered``):
    #: they may be that person's. ``None``: not known.
    hidden: np.ndarray | None = None
    #: Whether their body is over someone else's in the image, in front or behind
    #: (``flights.over_someone``): the network may give either the other's points.
    mixed: bool = False


#: A chance of being in the air below this is not recorded.
MENTIONED = 0.02


def crowding(boxes: np.ndarray) -> np.ndarray:
    """For each box (``x_min, y_min, x_max, y_max``), the share of its lower
    half that other boxes of the same frame cover (their union, counted on a
    grid of points)."""
    boxes = np.asarray(boxes, np.float64).reshape(-1, 4)
    out = np.zeros(len(boxes))
    for i, (x0, y0, x1, y1) in enumerate(boxes):
        xs = np.linspace(x0, x1, 12)
        ys = np.linspace((y0 + y1) / 2, y1, 8)
        gx, gy = np.meshgrid(xs, ys)
        covered = np.zeros(gx.shape, bool)
        for j, (a0, b0, a1, b1) in enumerate(boxes):
            if j != i:
                covered |= (gx >= a0) & (gx <= a1) & (gy >= b0) & (gy <= b1)
        out[i] = covered.mean()
    return out


@dataclass
class TrackResult:
    """One track's frames, in time order, as arrays (for the benchmark) and
    the per-frame details the models need."""

    inputs: list[TrackInput]
    pitch: np.ndarray  # (n, 2), nan where none
    cov: np.ndarray  # (n, 2, 2)
    method: list[GroundMethod | None]
    feet: list[list[FootEstimate]]
    #: The ground path through the feet (nan without a camera).
    path: np.ndarray
    #: Each seen foot's height over the path: {side: height} per frame.
    heights: list[dict[str, float]]
    #: Lowest seen foot's height per frame (nan: no foot, or no camera).
    low: np.ndarray
    airborne: np.ndarray  # (n,) bool
    #: Each frame's chance of being in the air (``flights``; 0 without a camera),
    #: and how much further from the camera the person looks if they are.
    chance: np.ndarray
    shift: np.ndarray  # (n, 2), pitch metres
    spans: list[tuple[int, int]] = field(default_factory=list)
    flights: list[Flight] = field(default_factory=list)
    #: What the jumps were read from (``None``: no camera, or too short).
    seen: Seen | None = None
    #: Per frame: each foot's horizontal position (lifted feet at the path's
    #: depth) and world position.
    foot_positions: list[list[FootPosition]] = field(default_factory=list)


def _var(cov: np.ndarray) -> float:
    return float(np.trace(cov) / 2)


def locate_track(inputs: list[TrackInput], contact: ContactSettings = DEFAULT_CONTACT,
                 temporal: TemporalSettings = DEFAULT_TEMPORAL,
                 barred: tuple[tuple[float, float], ...] = ()) -> TrackResult:
    """One track, frame by frame; ``barred`` are stretches (s) it does not jump in."""
    inputs = sorted((o for o in inputs if o.projector is not None), key=lambda o: o.time_s)
    n = len(inputs)
    times = np.array([o.time_s for o in inputs], np.float64)
    cands = [candidates(o.points, o.box, o.projector, None, contact, o.mask_point) for o in inputs]
    feet = [c.feet for c in cands]

    # One frame's view of each foot: its ground point and where it meets the pitch in the image.
    near = np.full((n, 2), np.nan)
    near_sigma = np.full(n, np.nan)
    cam_ground = []
    for i, (o, c) in enumerate(zip(inputs, cands)):
        under = o.projector.camera_ground()
        cam_ground.append(under)
        if c.feet:
            if under is not None:
                k = int(np.argmin([np.linalg.norm(f.pitch - under) for f in c.feet]))
            else:
                k = 0
            near[i] = c.feet[k].pitch
            image = o.projector.to_image(near[i])[0]
            err = error_of("feet", 1, contact)
            near_sigma[i] = np.sqrt(_var(covariance(o.projector, image, float(o.box[3] - o.box[1]), err)))
    chance, shift = np.zeros(n), np.zeros((n, 2))
    flights: list[Flight] = []
    seen: Seen | None = None
    has_camera = n > 0 and all(g is not None for g in cam_ground)
    path = np.full((n, 2), np.nan)
    heights: list[dict[str, float]] = [{} for _ in range(n)]
    low = np.full(n, np.nan)
    airborne = np.zeros(n, bool)
    spans: list[tuple[int, int]] = []
    if has_camera and np.isfinite(near).all(axis=1).sum() >= 2:
        away = np.array([away_from_camera(near[i] if np.isfinite(near[i]).all() else np.zeros(2), cam_ground[i])
                         for i in range(n)])
        path = ground_path(times, near, near_sigma, away, temporal)
        seen = seen_along(inputs, feet, path, contact, temporal.flights)
        air = find_flights(seen, temporal.flights, barred)
        chance, flights = air.probability, air.found
        spans = [(f.first, f.last) for f in flights]
        if spans:
            # The path without the flights: across each one it runs straight,
            # at constant speed, from take-off to landing (``ground_path``
            # interpolates in time where it has no points).
            free = near.copy()
            for i0, i1 in spans:
                free[i0:i1 + 1] = np.nan
                airborne[i0:i1 + 1] = True
            path = ground_path(times, free, near_sigma, away, temporal)
        _heights(inputs, cands, path, heights, low)
        low = np.where(airborne, lower_foot(low, air.lift, seen.foot_sigma, temporal.flights), low)
        shift = (seen.slant * air.lift)[:, None] * np.array(
            [away_from_camera(p, g) for p, g in zip(path, cam_ground)])
        shift = np.nan_to_num(shift)

    pitch = np.full((n, 2), np.nan)
    cov = np.full((n, 2, 2), np.nan)
    method: list[GroundMethod | None] = [None] * n
    foot_positions: list[list[FootPosition]] = [[] for _ in range(n)]
    for i, (o, c) in enumerate(zip(inputs, cands)):
        proj = o.projector
        box_h = float(o.box[3] - o.box[1])
        if c.feet:
            horizontal = []
            for f in c.feet:
                h = heights[i].get(f.side)
                image = proj.to_image(f.pitch)[0]
                lifted = h is not None and (airborne[i] or h >= temporal.lifted_m)
                if lifted:
                    world = proj.world_above(image, path[i])[0]
                    where = world[[0, 2]]
                else:
                    where = f.pitch
                    world = np.array([f.pitch[0], 0.0, f.pitch[1]]) if h is not None else None
                horizontal.append(where)
                foot_positions[i].append(FootPosition(
                    side=f.side, keypoints=list(f.names), image=(float(image[0]), float(image[1])),
                    pitch_m=(float(where[0]), float(where[1])),
                    world_m=None if world is None else tuple(float(v) for v in world),
                    planted=None if h is None else not lifted,
                    height_m=None if h is None else (float(max(h, 0.0)) if lifted else 0.0)))
            if not airborne[i]:
                p = np.mean(horizontal, axis=0)
                pitch[i] = p
                cov[i] = covariance(proj, proj.to_image(p)[0], box_h, error_of("feet", len(c.feet), contact))
                method[i] = "feet"
    # Frames without (grounded) feet: the gap filled along the track, or the
    # frame's own fallback, whichever is surer.
    anchor_var = np.array([_var(cov[i]) if method[i] == "feet" else np.nan for i in range(n)])
    filled, filled_var, kind = fill_gaps(times, np.where(np.array([m == "feet" for m in method])[:, None],
                                                         pitch, np.nan), anchor_var, temporal)
    for i, (o, c) in enumerate(zip(inputs, cands)):
        if method[i] is not None:
            continue
        if airborne[i] and np.isfinite(path[i]).all():
            pitch[i] = path[i]
            v = np.nanmean(anchor_var[max(i - 3, 0):i + 4]) if np.isfinite(anchor_var[max(i - 3, 0):i + 4]).any() \
                else 0.05
            cov[i] = np.eye(2) * (v + 0.1 ** 2)
            method[i] = "temporal"
            continue
        fallback = best_estimate(c, o.box, o.projector, contact, skip_feet=True)
        if kind[i] > 0 and (fallback is None or filled_var[i] < _var(fallback[2])):
            pitch[i] = filled[i]
            cov[i] = np.eye(2) * filled_var[i]
            method[i] = "temporal"
        elif fallback is not None:
            method[i], pitch[i], cov[i] = fallback
    # In the air or not is itself in doubt: where it would put them, weighed by
    # its chance.
    cov = cov + (chance * (1 - chance))[:, None, None] * np.einsum("ni,nj->nij", shift, shift)
    return TrackResult(inputs, pitch, cov, method, feet, path, heights, low, airborne, chance, shift, spans, flights,
                       seen, foot_positions)


def _heights(inputs, cands, path, heights, low) -> None:
    for i, (o, c) in enumerate(zip(inputs, cands)):
        if not c.feet or not np.isfinite(path[i]).all():
            continue
        image = np.array([o.projector.to_image(f.pitch)[0] for f in c.feet])
        h = o.projector.height_above(image, np.repeat(path[i][None], len(c.feet), axis=0))
        heights[i].clear()
        heights[i].update({f.side: float(v) for f, v in zip(c.feet, h) if np.isfinite(v)})
        low[i] = min(heights[i].values()) if heights[i] else np.nan


def locate_tracks(inputs: list[TrackInput], contact: ContactSettings = DEFAULT_CONTACT,
                  temporal: TemporalSettings = DEFAULT_TEMPORAL) -> dict[int, TrackResult]:
    by_track: dict[int, list[TrackInput]] = defaultdict(list)
    for o in inputs:
        by_track[o.track_id].append(o)
    out = {t: locate_track(obs, contact, temporal) for t, obs in sorted(by_track.items())}
    # A jump that the others in view make too is the camera's.
    for t, r in list(out.items()):
        others = [q.seen for k, q in out.items() if k != t and q.seen is not None]
        shared = tuple((f.take_off_s, f.landing_s) for f in r.flights if camera_moved(f, others, temporal.flights))
        if shared:
            out[t] = locate_track(by_track[t], contact, temporal, barred=shared)
    return out


def to_models(results: dict[int, TrackResult]) -> tuple[list[TrackGroundPosition], list[AirborneSpan]]:
    positions, jumps = [], []
    for track_id, r in results.items():
        for i, o in enumerate(r.inputs):
            if r.method[i] is None or not np.isfinite(r.pitch[i]).all():
                continue
            notes = []
            if r.method[i] == "temporal":
                notes.append("In the air: under the straight line from take-off to landing." if r.airborne[i]
                             else "The feet are not seen; interpolated along the track.")
            elif r.method[i] != "feet":
                notes.append("The feet are not seen; from the " + {"mask": "mask's lowest part.", "hips": "hips.",
                                                                    "box": "box's bottom edge."}[r.method[i]])
            confidence = None
            if r.method[i] == "temporal":
                confidence = "medium" if np.sqrt(np.linalg.eigvalsh(r.cov[i]).max()) <= 0.5 else "low"
            extra = {"confidence": confidence} if confidence else {}
            model = position_model(o.key or f"{track_id}", r.method[i], r.pitch[i], r.cov[i], o.projector, [],
                                   notes, airborne=bool(r.airborne[i]) if np.isfinite(r.path[i]).all() else None,
                                   airborne_height_m=float(r.low[i]) if r.airborne[i] and np.isfinite(r.low[i])
                                   else None, **extra)
            if r.chance[i] >= MENTIONED:
                model = model.model_copy(update={"airborne_probability": round(float(r.chance[i]), 3),
                                                 "airborne_shift_m": (float(r.shift[i][0]), float(r.shift[i][1]))})
            model = model.model_copy(update={"feet": r.foot_positions[i], "feet_count": len(r.feet[i])})
            positions.append(TrackGroundPosition(track_id=track_id, frame_index=o.frame_index, time_s=o.time_s,
                                                 position=model))
        for i0, i1 in r.spans:
            a, b = max(i0 - 1, 0), min(i1 + 1, len(r.inputs) - 1)
            jumps.append(AirborneSpan(
                track_id=track_id, take_off_frame=r.inputs[a].frame_index, landing_frame=r.inputs[b].frame_index,
                duration_s=float(r.inputs[b].time_s - r.inputs[a].time_s),
                peak_height_m=float(np.nanmax(r.low[i0:i1 + 1])),
                take_off_m=(float(r.path[a][0]), float(r.path[a][1])),
                landing_m=(float(r.path[b][0]), float(r.path[b][1]))))
    positions.sort(key=lambda p: (p.frame_index, p.track_id))
    return positions, jumps

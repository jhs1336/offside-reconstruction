"""Does reconstructing a person over consecutive frames beat reconstructing
each frame on its own? (``reconstruction.temporal``)

**Data** (``prepare``). Incidents with a full calibration, a camera track
and player tracks with tracked ground positions; one per stretch of
footage whose windows do not overlap. For each person tracked through the
incident frame (and matched to its detection), the frames of their track
within ``CONTEXT`` frames of it, without gaps or repeated video frames,
each with the camera track's camera, the tracked ground position, and the
default 2D model's landmarks on the track's box (run here, every frame).
Within ``WINDOW`` frames of the incident frame, the detector's mask
(matched to the track's box) and SAM 3D Body's estimate, prompted with the
box and the mask only (``prompts=none``): its estimates do not depend on
which landmarks are hidden, so they are made once. Cached per incident in
``data/reports/body-cache/temporal/``.

**Held-out landmarks** (``holdout``). As approach C's test, every method
is scored on 2D landmarks (confidence at least 0.5) it was not given, as a
share of the box height, on the landmarks all methods have (``COMMON``),
in every window frame, in two ways of hiding them, each in three folds:

- ``landmarks``: the same landmarks of a person hidden in every frame (an
  occlusion that lasts): can the body and the sequence fill them in?
- ``bursts``: each landmark hidden in runs of ``BURST`` consecutive frames
  (a flicker or a short occlusion): can the frames around fill them in?

A fold hides its landmarks whatever their confidence (and is scored on
the confident ones): otherwise the same landmark would stay visible in the
frames where it is less sure.

Stability and geometry (``reconstruction.temporal.metrics``) are pooled
over every run. *vs A* is the mean, over people, of each person's mean
hidden error minus approach A's (per frame), with a 95% interval from
resampling people.
"""

from __future__ import annotations

import json
import pickle
import time
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np

from ..pose.landmarks import LANDMARKS
from ..reconstruction.temporal.sequence import COMMON, FrameInput, PersonSequence

REPO_ROOT = Path(__file__).resolve().parents[3]
CACHE = REPO_ROOT / "data" / "reports" / "body-cache" / "temporal"
#: SAM 3D Body frames each side of the incident frame.
WINDOW = 8
#: 2D landmark frames each side, cached (folds are drawn over them, so it
#: stays as the reported runs had it).
CONTEXT = 100
FOLDS = 3
BURST = 4
REFERENCE_CONFIDENCE = 0.5
PCK = 0.05
#: A track's box and a detection's must overlap this much to be the same person.
MATCH_IOU = 0.9
MASK_IOU = 0.5
PERSON_CLASSES = ("player", "goalkeeper", "referee")


# ------------------------------------------------------------------ data


def usable_incidents(store, window: int = WINDOW) -> list[str]:
    """Incidents with what the methods need, windows not overlapping."""
    from backend.api import selection as selection_api

    keyed = []
    for folder in sorted(store.root.iterdir()):
        need = ("calibration.json", "camera_track.json", "player_tracks.json", "player_track_positions.json")
        if not all((folder / n).exists() for n in need):
            continue
        try:
            ctx = selection_api._context(store, folder.name)
        except Exception:  # noqa: BLE001, S112 - an incident the context cannot read is not usable
            continue
        if isinstance(ctx, str) or ctx.calibration.camera is None:
            continue
        data = json.loads((folder / "incident.json").read_text(encoding="utf-8"))
        keyed.append((data["video"]["video_id"], int(data["timing"]["frame_index"]), folder.name))
    out, taken = [], []
    for video, frame, name in sorted(keyed):
        if any(v == video and abs(f - frame) <= 2 * window for v, f in taken):
            continue
        taken.append((video, frame))
        out.append(name)
    return out


def _iou(a, b) -> float:
    from ..detection.masks import iou

    return float(iou(np.array([a]), np.array([b]))[0, 0])


def prepare(store, incident_id: str, estimator, pose_model, detector, window: int = WINDOW,
            context: int = CONTEXT) -> dict:
    """The incident's people as sequences, with SAM 3D Body's estimates in
    the window (see the module docstring)."""
    from backend.api import selection as selection_api
    from backend.api.body_windows import ground_evidence

    from ..calibration.camera_tracking.models import camera_at
    from ..detection.masks import decode
    from ..pose.frame import estimate_frame
    from ..reconstruction.appearance import AppearanceSettings, PersonInput, estimate
    from ..reconstruction.placement import GroundAnchor
    from ..reconstruction.prompts import PromptSettings
    from ..video import FrameReader, probe_video

    ctx = selection_api._ready(store, incident_id)
    tracks, camera, positions = (store.get_player_tracks(incident_id), store.get_camera_track(incident_id),
                                 store.get_track_positions(incident_id))
    fi = tracks.incident_frame_index
    obs = {(o.track_id, o.frame_index): o for o in tracks.result.observations}
    track_ground = {}
    if positions.tracks_created_at == tracks.created_at and positions.camera_track_created_at == camera.created_at:
        track_ground = {(p.track_id, p.frame_index): p.position for p in positions.result.positions}
    repeated = set(camera.track.repeated_frames)
    # Each incident person's track.
    people = []
    for d in ctx.people:
        if d.class_name not in PERSON_CLASSES:
            continue
        best = max(((o.track_id, _iou(o.detection.box.as_list(), d.box.as_list()))
                    for (t, f), o in obs.items() if f == fi), key=lambda x: x[1], default=(None, 0.0))
        if best[0] is None or best[1] < MATCH_IOU:
            continue
        frames = [fi]
        for step in (-1, 1):
            f = fi + step
            while abs(f - fi) <= context:
                if f in repeated:
                    f += step
                    continue
                if (best[0], f) not in obs or camera.track.frame(f) is None:
                    break
                frames.append(f)
                f += step
        people.append((d.id, d.class_name, best[0], sorted(frames)))
    data = json.loads((store.root / incident_id / "incident.json").read_text(encoding="utf-8"))
    reader = FrameReader(probe_video(data["video"]["source_path"]))
    by_frame: dict[int, list[tuple[str, int]]] = {}
    for key, _, track, frames in people:
        for f in frames:
            by_frame.setdefault(f, []).append((key, track))
    landmarks: dict[tuple[str, int], np.ndarray] = {}
    estimates: dict[tuple[str, int], object] = {}
    appearance = AppearanceSettings(prompts=PromptSettings(mode="none"))
    cameras = {f: camera_at(camera.track, camera.track.frame(f)) for f in by_frame}
    start = time.perf_counter()
    for f in sorted(by_frame):
        items = by_frame[f]
        pts = obs[(items[0][1], f)].pts
        image = reader.frame(pts).image
        dets = [obs[(t, f)].detection for _, t in items]
        lm = estimate_frame(image, dets, pose_model)
        by_id = {p.id: p for p in lm.people}
        for (key, t), d in zip(items, dets):
            p = by_id.get(d.id)
            if p is not None:
                landmarks[(key, f)] = np.array([(np.nan, np.nan, 0.0) if q is None else q for q in p.points],
                                               np.float64)
        if abs(f - fi) > window:
            continue
        found = detector.detect(image).detections
        inputs = []
        for (key, t), d in zip(items, dets):
            box = d.box.as_list()
            mask = None
            scored = [(m, _iou(box, m.box.as_list())) for m in found if m.mask is not None]
            if scored:
                m, v = max(scored, key=lambda x: x[1])
                mask = decode(m.mask) if v >= MASK_IOU else None
            g = track_ground.get((t, f))
            inputs.append(PersonInput(key=key, class_name=d.class_name, box=tuple(box), mask=mask,
                                      landmarks=landmarks.get((key, f)),
                                      anchor=None if g is None else GroundAnchor(tuple(g.pitch_m),
                                                                                 g.airborne_height_m if g.airborne else None)))
        est = estimate(image, cameras[f], inputs, estimator, appearance)
        for p, e in zip(est.people, est.estimates):
            estimates[(p.key, f)] = replace(e, vertices=np.zeros((0, 3)))  # re-made from the parameters
        print(f"    frame {f}: {len(est.people)} bodies", flush=True)
    sequences = []
    times = {f: obs[(by_frame[f][0][1], f)].time_s for f in by_frame}
    for key, class_name, track, frames in people:
        fr = tuple(FrameInput(frame_index=f, time_s=float(times[f]), camera=cameras[f],
                              box=tuple(obs[(track, f)].detection.box.as_list()), landmarks=landmarks.get((key, f)),
                              ground=ground_evidence(track_ground.get((track, f)))) for f in frames)
        sequences.append(PersonSequence(key, class_name, fr, frames.index(fi)))
    return {"incident": incident_id, "incident_frame": fi, "window": window, "context": context,
            "prompts": "none", "sequences": sequences, "estimates": estimates,
            "landmark_model": pose_model.spec.name if hasattr(pose_model, "spec") else None,
            "seconds": round(time.perf_counter() - start, 1)}


def cache_path(incident_id: str, window: int = WINDOW) -> Path:
    return CACHE / f"{incident_id}-w{window}.pkl"


def run_prepare(incidents: list[str] | None = None, window: int = WINDOW, context: int = CONTEXT) -> list[Path]:
    from backend.api.incident_store import IncidentStore

    from ..detection.detector import RFDetrDetector
    from ..detection.detector import default_settings as detector_settings
    from ..pose.estimators import DEFAULT_MODEL, load_model
    from ..pose.labels import INCIDENTS
    from ..reconstruction.sam3d import SamBodyEstimator

    store = IncidentStore(INCIDENTS)
    incidents = incidents or usable_incidents(store, window)
    CACHE.mkdir(parents=True, exist_ok=True)
    estimator, pose_model, detector = SamBodyEstimator(), load_model(DEFAULT_MODEL), RFDetrDetector(detector_settings())
    out = []
    for incident_id in incidents:
        path = cache_path(incident_id, window)
        if path.exists():
            out.append(path)
            continue
        print(f"  {incident_id}", flush=True)
        data = prepare(store, incident_id, estimator, pose_model, detector, window, context)
        path.write_bytes(pickle.dumps(data))
        print(f"  {incident_id}: {len(data['sequences'])} people, {len(data['estimates'])} bodies, "
              f"{data['seconds']} s", flush=True)
        out.append(path)
    return out


# -------------------------------------------------------------- methods


@dataclass(frozen=True)
class Method:
    name: str
    kind: str  # "per_frame", "smoothed", "hybrid", "temporal"
    settings: object = None
    #: Uses the 2D landmarks (so is run per fold).
    uses_landmarks: bool = True


def methods() -> dict[str, Method]:
    from ..reconstruction.hybrid.fit import HybridSettings
    from ..reconstruction.temporal import (
        PlacementSettings,
        SmoothingSettings,
        TemporalSettings,
    )

    fixed = PlacementSettings(depth_cutoff_hz=None)
    return {m.name: m for m in [
        Method("A, per frame", "per_frame", uses_landmarks=False),
        Method("A, one size", "smoothed", SmoothingSettings(pose_cutoff_hz=None, rotation_cutoff_hz=None,
                                                            placement=fixed), False),
        Method("A, one size, depth 2 Hz", "smoothed", SmoothingSettings(pose_cutoff_hz=None, rotation_cutoff_hz=None),
               False),
        Method("A, smoothed 8 Hz", "smoothed", SmoothingSettings(pose_cutoff_hz=8.0, rotation_cutoff_hz=8.0), False),
        Method("A, smoothed 4 Hz", "smoothed", SmoothingSettings(), False),
        Method("A, smoothed 2 Hz", "smoothed", SmoothingSettings(pose_cutoff_hz=2.0, rotation_cutoff_hz=2.0), False),
        Method("C, per frame", "hybrid", HybridSettings(uncertainty=False)),
        Method("C, one size, no motion terms", "temporal", TemporalSettings(w_temporal=0.0)),
        Method("C, temporal 30 m/s²", "temporal", TemporalSettings(accel_sigma=30.0)),
        Method("C, temporal 100 m/s²", "temporal", TemporalSettings(accel_sigma=100.0)),
        Method("C, temporal 300 m/s²", "temporal", TemporalSettings(accel_sigma=300.0)),
        Method("C, temporal 100 m/s², skate", "temporal", TemporalSettings(accel_sigma=100.0, w_skate=1.0)),
    ]}


def _hide(seq: PersonSequence, hidden: np.ndarray) -> PersonSequence:
    """The sequence with ``hidden`` ``(T, 26)`` landmarks removed."""
    frames = []
    for f, h in zip(seq.frames, hidden):
        if f.landmarks is None or not h.any():
            frames.append(f)
            continue
        lm = np.asarray(f.landmarks, np.float64).copy()
        lm[h] = (np.nan, np.nan, 0.0)
        frames.append(replace(f, landmarks=lm))
    return replace(seq, frames=tuple(frames))


def _subset(seq: PersonSequence, keep: list[int]) -> PersonSequence:
    return PersonSequence(seq.key, seq.class_name, tuple(seq.frames[i] for i in keep),
                          keep.index(seq.centre) if seq.centre in keep else 0)


def references(seq: PersonSequence) -> np.ndarray:
    """``(T, 26)``: the 2D landmarks scored against (common, confident)."""
    lm = seq.landmarks()
    ref = np.isfinite(lm[..., 0]) & (lm[..., 2] >= REFERENCE_CONFIDENCE)
    ref[:, [j for j in range(len(LANDMARKS)) if j not in COMMON]] = False
    return ref


def folds(seq: PersonSequence, design: str, seed: int) -> np.ndarray:
    """``(T, 26)`` fold of every common landmark in every frame (-1: not a
    common landmark). A fold hides its landmarks whatever their confidence:
    hiding only the confident ones would leave the same landmark visible in
    the frames where it is less sure (a leak through time)."""
    T = len(seq.frames)
    rng = np.random.default_rng(seed * 7919 + sum(map(ord, seq.key)) + 31 * seq.frames[seq.centre].frame_index)
    out = np.full((T, len(LANDMARKS)), -1)
    if design == "landmarks":
        order = rng.permutation(len(COMMON))
        for i, j in enumerate(order):
            out[:, COMMON[j]] = i % FOLDS
    else:
        for j in COMMON:
            phase = rng.integers(0, FOLDS * BURST)
            out[:, j] = ((np.arange(T) + phase) // BURST) % FOLDS
    return out


# ------------------------------------------------------------- holdout


def _load(path: Path, posable) -> dict:
    """A prepared incident, with each estimate's vertices re-made from its
    parameters (they were dropped to keep the cache small)."""
    from ..reconstruction.temporal.smoothing import evaluate

    data = pickle.loads(path.read_bytes())
    keys = list(data["estimates"])
    est = [data["estimates"][k] for k in keys]
    verts, kps = evaluate(posable, est)
    gap = max((float(np.abs(k - e.keypoints).max()) for k, e in zip(kps, est)), default=0.0)
    if gap > 1e-3:
        raise RuntimeError(f"re-made keypoints differ from the cached ones by {gap:.4f} m")
    data["estimates"] = {k: replace(e, vertices=v) for k, e, v in zip(keys, est, verts)}
    return data


def run_holdout(incidents: list[str] | None = None, names: list[str] | None = None, designs=("landmarks", "bursts"),
                seed: int = 0, window: int = WINDOW, n_folds: int = FOLDS) -> dict:
    from backend.api.incident_store import IncidentStore

    from ..pose.labels import INCIDENTS
    from ..reconstruction.sam3d import SamBodyEstimator
    from ..reconstruction.temporal import methods as run
    from ..reconstruction.temporal import metrics

    store = IncidentStore(INCIDENTS)
    incidents = incidents or usable_incidents(store, window)
    table = methods()
    names = names or list(table)
    if "A, per frame" not in names:
        names = ["A, per frame", *names]
    estimator = SamBodyEstimator()
    estimator.load()
    posable = estimator.posable
    rows = {n: _row() for n in names}
    by_design: dict[str, dict[str, dict]] = {}
    reference = []
    summary = {}
    for incident_id in incidents:
        path = cache_path(incident_id, window)
        if not path.exists():
            print(f"  {incident_id}: not prepared (run `temporal-bodies prepare`)")
            continue
        data = _load(path, posable)
        longs, wins, ests, rows_of = [], [], [], []
        for seq in data["sequences"]:
            keep = [t for t, f in enumerate(seq.frames) if (seq.key, f.frame_index) in data["estimates"]]
            if len(keep) < 3 or seq.centre not in keep:
                continue
            longs.append(seq)
            rows_of.append(keep)
            wins.append(_subset(seq, keep))
            ests.append([data["estimates"][(seq.key, seq.frames[t].frame_index)] for t in keep])
        summary[incident_id] = {"people": len(wins), "frames": int(sum(len(w.frames) for w in wins))}
        print(f"  {incident_id}: {len(wins)} people, {summary[incident_id]['frames']} person-frames", flush=True)
        for w in wins:
            reference.append(metrics.reference_image_accel(w))
        # Methods that do not use the landmarks: once.
        fixed: dict[str, list] = {}
        for name in names:
            m = table[name]
            if m.uses_landmarks:
                continue
            t0 = time.perf_counter()
            if m.kind == "per_frame":
                fixed[name] = [run.per_frame_appearance(w, e, name) for w, e in zip(wins, ests)]
            else:
                fixed[name] = [run.smoothed_appearance(posable, w, e, m.settings, name) for w, e in zip(wins, ests)]
            rows[name]["seconds"] += time.perf_counter() - t0
        for design in designs:
            fold_maps = [folds(s, design, seed) for s in longs]
            refs = [references(s) for s in longs]
            for k in range(n_folds):
                hide_long = [fm == k for fm in fold_maps]
                hidden_long = [h & r for h, r in zip(hide_long, refs)]
                seen_long = [(fm >= 0) & (fm != k) & r for fm, r in zip(fold_maps, refs)]
                longs_h = [_hide(s, h) for s, h in zip(longs, hide_long)]
                wins_h = [_subset(s, keep) for s, keep in zip(longs_h, rows_of)]
                results: dict[str, list] = {}
                for name in names:
                    m = table[name]
                    t0 = time.perf_counter()
                    if not m.uses_landmarks:
                        results[name] = fixed[name]
                        continue
                    if m.kind == "hybrid":
                        results[name] = run.per_frame_hybrid(posable, wins_h, ests, m.settings, name)
                    elif m.kind == "temporal":
                        results[name], _ = run.temporal_hybrid(posable, wins_h, ests, m.settings, method=name)
                    rows[name]["seconds"] += time.perf_counter() - t0
                for name in names:
                    rows[name]["runs"] += 1
                    by = by_design.setdefault(design, {}).setdefault(name, _row())
                    by["runs"] += 1
                    for p, (w, body) in enumerate(zip(wins, results[name])):
                        keep = rows_of[p]
                        lm = w.landmarks()
                        pix = metrics.projected(body, w)
                        hid = metrics.image_errors(body, w, hidden_long[p][keep], lm, pix)
                        sen = metrics.image_errors(body, w, seen_long[p][keep], lm, pix)
                        stab = metrics.stability(body, w, pix)
                        for row in (rows[name], by):
                            row["hidden"] += list(hid[np.isfinite(hid)])
                            row["seen"] += list(sen[np.isfinite(sen)])
                            c = hid[w.centre]
                            row["centre"] += list(c[np.isfinite(c)])
                            if np.isfinite(hid).any():
                                row["per"][(incident_id, w.key, design, k)] = float(np.nanmean(hid))
                            for metric, values in stab.items():
                                row["stab"].setdefault(metric, []).extend(list(values))
                print(f"    {design} fold {k} done", flush=True)
    base = rows["A, per frame"]["per"]
    return {"incidents": summary, "window": window, "folds": n_folds, "designs": list(designs), "seed": seed,
            "reference_image_accel": _med(np.concatenate(reference) if reference else []),
            "methods": {n: _summary(r) | {"paired": _paired(r["per"], base, seed)} for n, r in rows.items()},
            "by_design": {d: {n: _summary(r) | {"paired": _paired(r["per"], v["A, per frame"]["per"], seed)}
                              for n, r in v.items()} for d, v in by_design.items()}}


def _row() -> dict:
    return {"hidden": [], "seen": [], "centre": [], "per": {}, "stab": {}, "seconds": 0.0, "runs": 0}


#: The methods cached for ``body report`` (``labelled``).
LABELLED = ("A, per frame", "A, one size, depth 2 Hz", "A, smoothed 4 Hz", "C, per frame", "C, temporal 100 m/s²")


def _slug(name: str) -> str:
    keep = "".join(c.lower() if c.isalnum() else "-" for c in name.replace("m/s²", "ms2"))
    return "-".join(p for p in keep.split("-") if p)


def run_labelled(names: tuple[str, ...] = LABELLED, window: int = WINDOW) -> list[Path]:
    """Each method's incident-frame landmarks, projected, on the hand-label
    sample's people of incidents with tracks and a camera track (all their
    2D landmarks given), cached as ``body-cache/labelled/temporal-*.npz``
    for ``body report``, which scores them on the people they cover. The
    incidents are prepared first if they are not (``prepare``)."""
    from ..pose.labels import INCIDENTS, load_sample
    from ..reconstruction.sam3d import SamBodyEstimator
    from ..reconstruction.temporal import methods as run
    from ..reconstruction.temporal import metrics
    from .body_benchmark import CACHE as BODY_CACHE

    sample = load_sample()
    if sample is None:
        raise FileNotFoundError("no pose-label sample yet: open the Pose labels view, or run `pose sample`")
    wanted = sorted({t.incident_id for t in sample.tasks})
    usable = [i for i in wanted if all((INCIDENTS / i / n).exists() for n in (
        "calibration.json", "camera_track.json", "player_tracks.json", "player_track_positions.json"))]
    missing = [i for i in usable if not cache_path(i, window).exists()]
    if missing:
        run_prepare(missing, window)
    table = methods()
    estimator = SamBodyEstimator()
    estimator.load()
    posable = estimator.posable
    out = {n: np.full((len(sample.tasks), len(LANDMARKS), 3), np.nan) for n in names}
    index = {(t.incident_id, t.detection_id): i for i, t in enumerate(sample.tasks)}
    for incident_id in usable:
        data = _load(cache_path(incident_id, window), posable)
        wins, ests = [], []
        for seq in data["sequences"]:
            if (incident_id, seq.key) not in index:
                continue
            keep = [t for t, f in enumerate(seq.frames) if (seq.key, f.frame_index) in data["estimates"]]
            if len(keep) < 3 or seq.centre not in keep:
                continue
            wins.append(_subset(seq, keep))
            ests.append([data["estimates"][(seq.key, seq.frames[t].frame_index)] for t in keep])
        if not wins:
            continue
        a = [run.per_frame_appearance(w, e) for w, e in zip(wins, ests)]
        for name in names:
            m = table[name]
            if m.kind == "per_frame":
                bodies = a
            elif m.kind == "smoothed":
                bodies = [run.smoothed_appearance(posable, w, e, m.settings, name) for w, e in zip(wins, ests)]
            elif m.kind == "hybrid":
                bodies = run.per_frame_hybrid(posable, wins, ests, m.settings, name)
            else:
                bodies, _ = run.temporal_hybrid(posable, wins, ests, m.settings, method=name)
            for w, body in zip(wins, bodies):
                i = index[(incident_id, w.key)]
                out[name][i, :, :2] = metrics.projected(body, w)[w.centre]
                out[name][i, :, 2] = 1.0
        print(f"  {incident_id}: {len(wins)} labelled people", flush=True)
    paths = []
    target = BODY_CACHE / "labelled"
    target.mkdir(parents=True, exist_ok=True)
    for name in names:
        path = target / f"temporal-{_slug(name)}.npz"
        np.savez_compressed(path, pred=out[name], ids=np.array([t.id for t in sample.tasks]),
                            landmarks="rtmpose-l-halpe26 (on the tracks' boxes)", method=name, window=window)
        paths.append(path)
    return paths


def _med(values) -> float | None:
    v = np.asarray([x for x in values if x is not None and np.isfinite(x)], np.float64)
    return None if len(v) == 0 else round(float(np.median(v)), 4)


def _summary(row: dict) -> dict:
    hidden, seen, centre = (np.asarray(row[k]) for k in ("hidden", "seen", "centre"))
    stab = row["stab"]
    low = np.asarray(stab.get("lowest", []))

    def pct(x, q):
        return None if len(x) == 0 else round(float(np.percentile(x, q)), 4)

    return {
        "hidden_n": len(hidden), "hidden_median": _med(hidden),
        "hidden_pck5": None if not len(hidden) else round(float((hidden <= PCK).mean()), 4),
        "centre_median": _med(centre), "seen_median": _med(seen),
        "root_accel": _med(stab.get("root_accel", [])), "root_accel_p90": pct(np.asarray(stab.get("root_accel", [])), 90),
        "pose_accel": _med(stab.get("pose_accel", [])), "pose_accel_p90": pct(np.asarray(stab.get("pose_accel", [])), 90),
        "bone_cv": _med(stab.get("bone_cv", [])), "stature_sd": _med(stab.get("stature_sd", [])),
        "skate": _med(stab.get("skate", [])), "contact_share": _med(stab.get("contact_share", [])),
        "image_accel": _med(stab.get("image_accel", [])),
        "lowest_abs": _med(np.abs(low)), "floating": None if not len(low) else round(float((low > 0.05).mean()), 4),
        "ground": _med(stab.get("ground", [])),
        "seconds_per_run": round(row["seconds"] / max(row["runs"], 1), 1),
    }


def _paired(per: dict, base: dict, seed: int, draws: int = 2000) -> dict | None:
    keys = sorted(set(per) & set(base))
    if not keys:
        return None
    people: dict[tuple, list[float]] = {}
    for key in keys:
        people.setdefault(key[:2], []).append(per[key] - base[key])
    d = np.array([np.mean(v) for v in people.values()])
    rng = np.random.default_rng(seed)
    boot = d[rng.integers(0, len(d), (draws, len(d)))].mean(axis=1)
    lo, hi = np.percentile(boot, [2.5, 97.5])
    return {"people": len(d), "mean": round(float(d.mean()), 5), "low": round(float(lo), 5),
            "high": round(float(hi), 5), "better_share": round(float((d < 0).mean()), 3)}


def print_holdout(result: dict) -> None:
    _print_table(result, result["methods"], "Both designs")
    for design, table in result.get("by_design", {}).items():
        _print_table(result, table, f"Design: {design}", header=False)


def _print_table(result: dict, table: dict, title: str, header: bool = True) -> None:
    inc = result["incidents"]
    if header:
        print(f"{len(inc)} incidents, {sum(v['people'] for v in inc.values())} people, "
              f"{sum(v['frames'] for v in inc.values())} person-frames (window +-{result['window']}); "
              f"designs {', '.join(result['designs'])}, {result['folds']} folds. Image errors are shares of the box "
              f"height; the 2D model's own image acceleration is {result['reference_image_accel']} box heights/s².")
    print(f"\n{title}")

    def f(x, d=3):
        return "—" if x is None else f"{x:.{d}f}"

    print(f"  {'':<30} {'hidden':>7} {'pck5':>6} {'centre':>7} {'vs A (95%)':>24} {'seen':>6} | {'root a':>7} "
          f"{'pose a':>7} {'p90':>6} {'bone cv':>7} {'h sd':>6} {'skate':>6} {'img a':>6} | {'|low|':>6} {'float':>6} "
          f"{'ground':>6} {'s/run':>6}")
    for name, v in table.items():
        p = v.get("paired")
        vs = "" if not p or name == "A, per frame" else f"{p['mean']:+.4f} [{p['low']:+.4f}, {p['high']:+.4f}]"
        print(f"  {name:<30} {f(v['hidden_median'], 4):>7} {f(v['hidden_pck5']):>6} {f(v['centre_median'], 4):>7} "
              f"{vs:>24} {f(v['seen_median'], 4):>6} | {f(v['root_accel'], 1):>7} {f(v['pose_accel'], 1):>7} "
              f"{f(v['pose_accel_p90'], 0):>6} {f(v['bone_cv']):>7} {f(v['stature_sd']):>6} {f(v['skate'], 2):>6} "
              f"{f(v['image_accel'], 2):>6} | {f(v['lowest_abs']):>6} {f(v['floating']):>6} {f(v['ground'], 2):>6} "
              f"{f(v['seconds_per_run'], 0):>6}")


def main(args) -> int:
    incidents = None if not args.incidents else args.incidents.split(",")
    if args.action == "prepare":
        for path in run_prepare(incidents, args.window, args.context):
            print(f"  {path}")
    elif args.action == "holdout":
        names = None if args.methods == "all" else [v.strip() for v in args.methods.split(";")]
        designs = tuple(args.designs.split(","))
        result = run_holdout(incidents, names, designs, args.seed, args.window, args.folds)
        print_holdout(result)
        if args.report:
            Path(args.report).parent.mkdir(parents=True, exist_ok=True)
            Path(args.report).write_text(json.dumps(result, indent=2), encoding="utf-8")
    elif args.action == "labelled":
        for path in run_labelled(window=args.window):
            print(f"  wrote {path}")
    elif args.action == "report":
        print_holdout(json.loads(Path(args.report).read_text(encoding="utf-8")))
    return 0


def add_parser(sub) -> None:
    p = sub.add_parser("temporal-bodies", help="Temporal 3D bodies: per-frame vs sequence methods on held-out "
                       "landmarks, stability and geometry.")
    p.add_argument("action", choices=("prepare", "holdout", "labelled", "report"))
    p.add_argument("--incidents", default="", help="Comma-separated incident IDs (default: every usable one).")
    p.add_argument("--methods", default="all", help="Semicolon-separated method names (see methods()), or all.")
    p.add_argument("--designs", default="landmarks,bursts")
    p.add_argument("--folds", type=int, default=FOLDS)
    p.add_argument("--window", type=int, default=WINDOW)
    p.add_argument("--context", type=int, default=CONTEXT)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--report", help="Write (holdout) or read (report) the JSON report.")
    p.set_defaults(func=main)


__all__ = ["CACHE", "methods", "run_holdout", "run_labelled", "run_prepare", "usable_incidents"]

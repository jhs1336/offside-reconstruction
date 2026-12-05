"""Approach B's bone proportions for a 2D model, measured on real footage
(``reconstruction.geometric.proportions``), and checked.

**Clips.** One incident per stretch of footage (incidents of the same
stretch share frames, so their players would count twice), each with
player tracks, a camera track and tracked ground positions (``CLIPS``).
No calibration is needed: every frame has the camera track's camera.

**2D.** The model (default RTMPose-l, the 2D landmark default) is run on
every tracked observation, the frames decoded from the incident's source
video (``collect``, cached under ``data/reports/body-cache/proportions``).

**Windows.** Along each track, one every ``EVERY`` frames: the frames
within ``HALF`` on either side that have 2D and a camera (repeated frames
left out), at least ``MIN_FRAMES`` of them, the centre's box at least
``MIN_BOX`` px tall.

**Measuring** (``measure``): each window fitted with the proportion
priors' spreads multiplied by ``PRIOR_SCALE``, no hypotheses. A window
counts if its centre is within ``MAX_PX`` of the 2D and its feet within
``MAX_GROUND_M`` of the ground position. Shares: median over tracks of
each track's median (``proportions.shares``); intervals by resampling
tracks.

**Checks:**

- ``synthetic``: sequences built with known, non-template proportions
  (SAM 3D Body's keypoints', far from the template at the hips, torso,
  upper arm and shank), projected with 2% noise: does the measurement
  find them?
- ``validate``: leave one clip out. Measure on the other clips, then fit
  the held-out clip's windows with normal priors, once with the template
  and once with the measured proportions: off the 2D (px), how far the
  fit pulled the lengths from their priors, the trunk's lean towards the
  camera (a sign of mismatch: a tilt along the ray is invisible, so bones
  too long or too short tip there), and the uncertain joints.

Commands (``python -m backend.vision.evaluation geometric ...``):
``proportions-collect``, ``proportions``, ``proportions-validate``,
``proportions-synthetic``.
"""

from __future__ import annotations

import json
import os
import time
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np

from ..pose.landmarks import INDEX, LANDMARKS
from ..reconstruction.geometric import FrameObservation, GeometricSettings, GroundEvidence, PersonWindow
from ..reconstruction.geometric import proportions as P
from ..reconstruction.geometric.initial import yaw_axes
from ..reconstruction.geometric.skeleton import BONES, GROUPS, SUPPORT, TEMPLATE, TREE
from ..reconstruction.geometric.solve import fit
from .body_benchmark import CACHE as BODY_CACHE

REPO_ROOT = Path(__file__).resolve().parents[3]
INCIDENTS = REPO_ROOT / "data" / "incidents"
CACHE = BODY_CACHE / "proportions"
MODEL = "rtmpose-l-halpe26"
#: One incident per stretch of footage.
CLIPS: dict[str, str] = {
    "leicester-0": "inc_f1a5232d9aa34de296a02c46aeb68f20",
    "leicester-724": "inc_c9f6c89401d84ba3947f380d051d31e2",
    "leicester-1647": "inc_daaec3d52dce438590e9928852ab97d1",
    "chelsea-118": "inc_dec52462563a4254b5017a0d7581ebee",
}
HALF, EVERY, MIN_FRAMES, MIN_BOX = 3, 10, 5, 40.0
PRIOR_SCALE = 5.0
MAX_PX, MAX_GROUND_M = 3.0, 1.0
#: Groups whose bones are all in the skeleton's tree: the synthetic check
#: builds those exactly (the braces follow from them).
TREE_GROUPS = tuple(dict.fromkeys(b.group for b in TREE))


# ------------------------------------------------------------------ 2D


def collect(incident_id: str, model: str = MODEL, cache: Path = CACHE) -> Path:
    """The 2D model on every tracked observation of the incident."""
    from backend.api.incident_store import IncidentStore

    from ..pose.estimators import MODELS, load_model
    from ..pose.landmarks import to_landmarks
    from ..video.frames import FrameReader
    from ..video.probe import probe_video

    path = cache / f"{incident_id}-{model}.npz"
    if path.exists():
        return path
    store = IncidentStore(INCIDENTS)
    tracks = store.get_player_tracks(incident_id)
    source = store.get(incident_id).video.source_path
    estimator = load_model(model)
    by_frame: dict[int, list] = {}
    for o in tracks.result.observations:
        by_frame.setdefault(o.pts, []).append(o)
    rows = {"track": [], "frame": [], "landmarks": [], "box": [], "class_name": []}
    start = time.perf_counter()
    with FrameReader(probe_video(source)) as reader:
        for pts in sorted(by_frame):
            obs = by_frame[pts]
            image = reader.frame(pts).image
            boxes = np.array([o.detection.box.as_list() for o in obs], np.float64)
            points = estimator.estimate(image, boxes)
            lm, _ = to_landmarks(points, MODELS[model].keypoints)
            for o, q, b in zip(obs, lm, boxes):
                rows["track"].append(o.track_id)
                rows["frame"].append(o.frame_index)
                rows["landmarks"].append(q)
                rows["box"].append(b)
                rows["class_name"].append(o.detection.class_name)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, **{k: np.array(v) for k, v in rows.items()}, seconds=time.perf_counter() - start)
    return path


# -------------------------------------------------------------- windows


@dataclass(frozen=True)
class Window:
    clip: str
    track: str
    person: PersonWindow


def windows(clip: str, model: str = MODEL, every: int = EVERY, half: int = HALF) -> list[Window]:
    from backend.api.body_windows import ground_evidence
    from backend.api.incident_store import IncidentStore

    from ..calibration.camera_tracking.models import camera_at

    incident_id = CLIPS[clip]
    store = IncidentStore(INCIDENTS)
    tracks = store.get_player_tracks(incident_id)
    camera = store.get_camera_track(incident_id).track
    try:
        positions = store.get_track_positions(incident_id)
        current = positions.tracks_created_at == tracks.created_at
    except Exception:  # no tracked ground positions: no ground evidence
        positions, current = None, False
    ground = {(p.track_id, p.frame_index): p.position for p in positions.result.positions} if current else {}
    times = {(o.track_id, o.frame_index): o.time_s for o in tracks.result.observations}
    z = np.load(collect(incident_id, model))
    obs = {(int(t), int(f)): (lm, b, str(c)) for t, f, lm, b, c in
           zip(z["track"], z["frame"], z["landmarks"], z["box"], z["class_name"])}
    repeated = set(camera.repeated_frames)
    cams = {}
    out = []
    for t in sorted({k[0] for k in obs}):
        frames = sorted(f for (tt, f) in obs if tt == t)
        for c in frames[::every]:
            lm, box, cls = obs[(t, c)]
            if box[3] - box[1] < MIN_BOX:
                continue
            fos = []
            for f in range(c - half, c + half + 1):
                if (t, f) not in obs or f in repeated:
                    continue
                if f not in cams:
                    tf = camera.frame(f)
                    cams[f] = camera_at(camera, tf) if tf is not None else None
                if cams[f] is None:
                    continue
                lmf, bf, _ = obs[(t, f)]
                fos.append(FrameObservation(f, times[(t, f)], cams[f], lmf, tuple(bf),
                                            ground_evidence(ground.get((t, f)))))
            centre = next((i for i, fo in enumerate(fos) if fo.frame_index == c), None)
            if centre is None or len(fos) < MIN_FRAMES:
                continue
            out.append(Window(clip, str(t), PersonWindow(f"{t}@{c}", cls, tuple(fos), centre)))
    return out


# ------------------------------------------------------------------ fit


def _summary(w: Window, settings: GeometricSettings) -> dict | None:
    try:
        f = fit(w.person, settings)
    except ValueError:
        return None
    c = w.person.centre
    fo = w.person.frames[c]
    X = f.best.X[c]
    cam = fo.camera
    lm = fo.landmarks
    ok = np.isfinite(lm[:, 0]) & (lm[:, 2] >= settings.min_confidence)
    proj = cam.project(X)[0]
    px = float(np.median(np.linalg.norm(proj[ok] - lm[ok, :2], axis=1))) if ok.any() else float("nan")
    support = X[list(SUPPORT)][:, [0, 2]].mean(axis=0)
    gnd = None if fo.ground is None else float(np.hypot(*(support - np.asarray(fo.ground.pitch_m))))
    sh = (X[INDEX["left_shoulder"]] + X[INDEX["right_shoulder"]]) / 2
    hp = (X[INDEX["left_hip"]] + X[INDEX["right_hip"]]) / 2
    up = (sh - hp) / np.linalg.norm(sh - hp)
    ray = hp - cam.centre
    ray[1] = 0.0
    ray /= np.linalg.norm(ray)
    pose_sigma = np.sqrt(np.maximum(np.trace(f.pose_covariance, axis1=1, axis2=2), 0.0))
    uncertain = int(sum(e == "prior" or a > 0.15 or not np.isfinite(s) or s > 0.15
                        for e, a, s in zip(f.evidence, f.ambiguity_m, pose_sigma)))
    seen = P.seen_groups([fr.landmarks for fr in w.person.frames], settings.min_confidence)
    ratio = np.array(f.best.lengths_m) / f.best.stature_m
    return {"clip": w.clip, "track": w.track, "key": w.person.key, "frames": len(w.person.frames),
            "stature_m": f.best.stature_m, "lengths_m": [float(v) for v in f.best.lengths_m],
            "seen": seen.tolist(), "px": px, "ground_m": gnd,
            "lean_toward_deg": float(-np.degrees(np.arcsin(np.clip(up @ ray, -1, 1)))),
            "bone_energy": f.best.energies["bone"], "uncertain": uncertain,
            "log_ratio_shift": [float(v) for v in np.log(ratio / P_ratio(settings))]}


def P_ratio(settings: GeometricSettings) -> np.ndarray:
    from ..reconstruction.geometric.problem import group_ratios

    return group_ratios(settings.proportions)


def _work(args):
    return _summary(*args)


def fit_windows(ws: list[Window], settings: GeometricSettings, workers: int | None = None) -> list[dict]:
    workers = workers or max(1, (os.cpu_count() or 2) - 2)
    with ProcessPoolExecutor(workers) as pool:
        out = list(pool.map(_work, [(w, settings) for w in ws], chunksize=4))
    return [r for r in out if r is not None]


def good(rows: list[dict]) -> list[dict]:
    return [r for r in rows if np.isfinite(r["px"]) and r["px"] <= MAX_PX
            and (r["ground_m"] is None or r["ground_m"] <= MAX_GROUND_M)]


def lengths_of(rows: list[dict]) -> list[P.WindowLengths]:
    return [P.WindowLengths(r["clip"], r["track"], r["stature_m"], np.array(r["lengths_m"]),
                            np.array(r["seen"]) >= P.MIN_SEEN_FRAMES) for r in rows]


MEASURE = GeometricSettings(hypotheses=False, proportion_prior_scale=PRIOR_SCALE)


def measure(clips: list[str] | None = None, model: str = MODEL, cache: Path = CACHE) -> dict:
    """Fit every clip's windows with weak proportion priors (cached per
    clip) and measure the shares on ``clips`` (default all)."""
    rows = []
    for clip in (clips or list(CLIPS)):
        path = cache / f"measure-{clip}-{model}.json"
        if not path.exists():
            ws = windows(clip, model)
            start = time.perf_counter()
            found = fit_windows(ws, MEASURE)
            path.write_bytes(json.dumps({"windows": len(ws), "seconds": time.perf_counter() - start,
                                         "rows": found}).encode("utf-8"))
            print(f"  {clip}: {len(ws)} windows fitted in {time.perf_counter() - start:.0f} s", flush=True)
        rows += json.loads(path.read_text(encoding="utf-8"))["rows"]
    kept = good(rows)
    wl = lengths_of(kept)
    groups, counts = P.shares(wl)
    return {"windows": len(rows), "kept": len(kept), "tracks": len({(r["clip"], r["track"]) for r in kept}),
            "groups": groups, "tracks_per_group": counts, "interval": P.bootstrap(wl), "rows": kept}


def per_clip(model: str = MODEL) -> dict[str, dict[str, float]]:
    return {clip: measure([clip], model)["groups"] for clip in CLIPS}


# ------------------------------------------------------------ validate


VALIDATE_EVERY = 2  # every 2nd measured window, to save time


def validate(model: str = MODEL, cache: Path = CACHE) -> dict:
    result = {}
    for held in CLIPS:
        train = [c for c in CLIPS if c != held]
        all_groups = measure(train, model, cache)["groups"]
        measured = {g: v for g, v in all_groups.items() if g in P.RELIABLE}
        stored = {g: v for g, v in all_groups.items() if g in P.STORED}
        # With the arms too (``proportions.STORED``).
        ws = windows(held, model)[::VALIDATE_EVERY]
        out = {}
        for name, props in (("template", None), ("measured", measured), ("measured + arms", stored)):
            rows = fit_windows(ws, GeometricSettings(hypotheses=False, proportions=props))
            out[name] = _stats(rows)
        result[held] = out
        print(f"  held out {held}: " + "; ".join(f"{k} {_line(v)}" for k, v in out.items()), flush=True)
    return result


def _stats(rows: list[dict]) -> dict:
    kept = good(rows)
    shift = np.array([r["log_ratio_shift"] for r in kept])
    seen = np.array([r["seen"] for r in kept]) >= P.MIN_SEEN_FRAMES
    tree = [GROUPS.index(g) for g in TREE_GROUPS]
    moved = np.abs(shift[:, tree])[seen[:, tree]] if len(kept) else np.array([])
    return {"windows": len(rows), "kept": len(kept),
            "px": float(np.nanmedian([r["px"] for r in rows])),
            "length_shift": float(np.median(moved)) if moved.size else None,
            "lean_toward_deg": float(np.median([r["lean_toward_deg"] for r in rows])),
            "uncertain": float(np.median([r["uncertain"] for r in rows])),
            "stature_m": float(np.median([r["stature_m"] for r in rows]))}


def _line(s: dict) -> str:
    return (f"{s['px']:.2f} px, lengths moved {s['length_shift']:.3f} (log), lean {s['lean_toward_deg']:+.1f} deg, "
            f"uncertain {s['uncertain']:.0f}, stature {s['stature_m']:.2f}")


# ------------------------------------------------------------ synthetic


def sam_shares() -> dict[str, float]:
    """SAM 3D Body's keypoints' proportions (``geometric truth``)."""
    z = np.load(BODY_CACHE / "synthetic" / "truth.npz")
    W, H = z["world"], z["stature"]
    out = {}
    for g in TREE_GROUPS:
        v = np.concatenate([np.linalg.norm(W[:, b.ij[1]] - W[:, b.ij[0]], axis=1) / H for b in BONES if b.group == g])
        v = v[np.isfinite(v)]
        if len(v):
            out[g] = float(np.median(v))
    return out


def running_pose(ratios: dict[str, float], stature: float, origin: np.ndarray, axes: np.ndarray,
                 phase: float) -> np.ndarray:
    """A skeleton of given group shares, the template's directions with the
    thighs, shanks and arms swinging in the running plane, its lower sole
    on the pitch at ``origin``."""
    ref = {b.ij: TEMPLATE[b.ij[1]] - TEMPLATE[b.ij[0]] for b in TREE}
    X = np.zeros((len(LANDMARKS), 3))
    X[INDEX["pelvis"]] = TEMPLATE[INDEX["pelvis"]]
    swing = 0.5 * np.sin(phase)

    def rot(v, a):  # about the body's left axis (x in the template)
        c, s = np.cos(a), np.sin(a)
        return np.array([v[0], c * v[1] - s * v[2], s * v[1] + c * v[2]])

    for b in TREE:
        i, j = b.ij
        d = ref[(i, j)] / np.linalg.norm(ref[(i, j)])
        side = 1.0 if b.child.startswith("left") else -1.0
        if b.group == "thigh":
            d = rot(d, side * swing)
        elif b.group == "shank":
            d = rot(d, side * swing - 0.3 - 0.3 * max(0.0, -side * np.sin(phase)))
        elif b.group in ("upper_arm", "forearm"):
            d = rot(d, -side * swing + (0.6 if b.group == "forearm" else 0.0))
        elif b.group in ("ankle_heel", "ankle_toe", "ankle_small_toe"):
            d = rot(d, side * swing - 0.3)
        X[j] = X[i] + ratios.get(b.group, b.ratio) * d
    X[:, 1] -= X[:, 1].min()
    return origin + stature * X @ axes.T


def synthetic(n: int = 40, noise: float = 0.02, seed: int = 0) -> dict:
    """Does ``measure``'s procedure find known proportions? Sequences of
    7 frames, SAM's proportions, a 1.80 m player 60-90 m from a broadcast
    camera, noise of a share of the box height, ground positions moved by
    0.3 m."""
    from ..calibration.camera_model.camera import look_at

    truth = sam_shares()
    rng = np.random.default_rng(seed)
    ws = []
    for k in range(n):
        yaw = rng.uniform(0, 2 * np.pi)
        speed = rng.uniform(2, 7)
        axes = yaw_axes(yaw)
        stature = float(rng.normal(1.80, 0.05))
        start = np.array([rng.uniform(25, 80), 0.0, rng.uniform(10, 58)])
        phase0 = rng.uniform(0, 2 * np.pi)
        frames = []
        for t in range(7):
            pos = start + speed * 0.04 * (t - 3) * axes[:, 2]
            cam = look_at(np.array([52.5, 16.0, -40.0]), pos, 4000, 1280, 720, lens_k=-0.02)
            X = running_pose(truth, stature, pos, axes, phase0 + 0.5 * t)
            pix = cam.project(X)[0]
            h = pix[:, 1].max() - pix[:, 1].min()
            lm = np.column_stack([pix + rng.normal(0, noise * h, pix.shape), np.full(len(LANDMARKS), 0.9)])
            g = X[list(SUPPORT)][:, [0, 2]].mean(axis=0) + rng.normal(0, 0.3, 2)
            box = (pix[:, 0].min(), pix[:, 1].min(), pix[:, 0].max(), pix[:, 1].max())
            frames.append(FrameObservation(t, 0.04 * t, cam, lm, box,
                                           GroundEvidence((float(g[0]), float(g[1])), ((0.09, 0.0), (0.0, 0.09)))))
        ws.append(Window("synthetic", str(k), PersonWindow(str(k), "player", tuple(frames), 3)))
    rows = good(fit_windows(ws, MEASURE))
    found, _ = P.shares(lengths_of(rows))
    template = {g: float(next(b.ratio for b in BONES if b.group == g)) for g in TREE_GROUPS}
    return {"people": n, "kept": len(rows), "noise": noise,
            "groups": {g: {"truth": truth.get(g), "template": template[g], "found": found.get(g)} for g in TREE_GROUPS}}


# ----------------------------------------------------------------- CLI


def main(args) -> int:
    report = Path(args.report) if args.report else None
    if args.action == "proportions-collect":
        for clip, inc in CLIPS.items():
            print(f"  {clip}: {collect(inc, args.model)}", flush=True)
        return 0
    if args.action == "proportions-synthetic":
        r = synthetic(noise=args.noise)
        print(f"{r['kept']} of {r['people']} synthetic players kept; shares truth / template / found:")
        for g, v in r["groups"].items():
            if v["truth"] is None:
                continue
            found = "-" if v["found"] is None else f"{v['found']:.3f}"
            print(f"  {g:<16} {v['truth']:.3f} / {v['template']:.3f} / {found}")
        result = r
    elif args.action == "proportions":
        r = measure(model=args.model)
        clips = per_clip(args.model)
        print(f"{r['kept']} of {r['windows']} windows kept, {r['tracks']} tracks; share (95% interval) [template]:")
        for g in GROUPS:
            if g in r["groups"]:
                lo, hi = r["interval"].get(g, (np.nan, np.nan))
                per = " ".join(f"{clips[c].get(g, float('nan')):.3f}" for c in CLIPS)
                tmpl = next(b.ratio for b in BONES if b.group == g)
                print(f"  {g:<16} {r['groups'][g]:.3f} ({lo:.3f}-{hi:.3f}) [{tmpl:.3f}]  per clip {per}  "
                      f"tracks {r['tracks_per_group'][g]}")
        if args.save:
            path = P.save(args.model, {g: round(v, 4) for g, v in r["groups"].items() if g in P.STORED}, {
                "measured_on": {c: CLIPS[c] for c in CLIPS}, "windows": r["kept"], "tracks": r["tracks"],
                "tracks_per_group": r["tracks_per_group"],
                "interval_95": {g: [round(a, 4), round(b, 4)] for g, (a, b) in r["interval"].items()},
                "per_clip": {c: {g: round(v, 4) for g, v in s.items()} for c, s in clips.items()},
                "how": "evaluation geometric proportions (see backend/vision/evaluation/geometric_proportions.py)",
            })
            print(f"  wrote {path}")
        result = {k: v for k, v in r.items() if k != "rows"} | {"per_clip": clips}
    else:
        result = validate(args.model)
    if report:
        report.parent.mkdir(parents=True, exist_ok=True)
        report.write_bytes(json.dumps(result, indent=2, default=float).encode("utf-8"))
    return 0


__all__ = ["CLIPS", "collect", "windows", "measure", "validate", "synthetic", "replace"]

"""People and balls in the air: are jumps found, is nobody lifted who stands, and is
the ball as high as it was?

    uv run --no-sync python -m backend.vision.evaluation airborne build [--clips ...]
    uv run --no-sync python -m backend.vision.evaluation airborne jumps [--split train]
    uv run --no-sync python -m backend.vision.evaluation airborne lifted [--clips SNGS-021,...] [--hard]
    uv run --no-sync python -m backend.vision.evaluation airborne ball [--cameras 3,4] [--alone]

``jumps``
    Real set pieces of SoccerNet GSR (corners, clearances, free kicks: 8 s where the
    ball comes in), every moment that may be a jump judged by eye from pictures
    locked to the pitch, so that a player who leaves it is seen to
    (``data/labels/airborne/gsr.json``). Counts the jumps found, the others that
    are called one, and the seconds of play in which nothing else is.
``lifted``
    Real tracked players lifted by a jump of a known height, for how far off the
    place, height and stated error are, which no real clip can tell. ``--hard``: a
    crouch before and after, legs tucked, keypoints a centimetre or two worse, and
    the feet unseen in a third of the frames.
``ball``
    ISSIA (``issia``): the height read from *one* camera against where two opposite
    ones put the ball. The ball's pixels are the labelled ones; its sizes are drawn
    with the detector's measured error (10%). ``--alone``: without the players.
    Balls held in the hands (two throw-ins) are left out: they neither roll nor
    fly, and nobody is offside from a throw-in.

``build`` runs the app's pose network on both sets (about an hour on the GPU, block
by block; what is there is skipped). What was measured: docs/experiments/airborne.md.
"""

from __future__ import annotations

import json
import math
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from pathlib import Path

import numpy as np

from ..ground_positions import GroundProjector, TrackInput, covered, locate_track, locate_tracks, over_someone, pose_network
from ..ground_positions.skeleton import FOOT_POINTS, INDEX
from .ground_position_benchmark import track_inputs
from .ground_position_cache import REPO_ROOT, action_frame, build_clip, load_split
from .soccernet_gsr import DEFAULT_GSR, GsrSplit

CACHE = REPO_ROOT / "data" / "reports" / "airborne-cache"
LABELS = REPO_ROOT / "data" / "labels" / "airborne" / "gsr.json"
GRAVITY = 9.81
#: Frames of a window, and how many of them are before the clip's action.
WINDOW, BEFORE, BEFORE_CLEARANCE = 200, 40, 100
#: Common frames of ISSIA's two throw-ins, the ball in the hands.
HELD = ((1496, 1519), (2740, 2868))
#: One sigma of ISSIA's own height (m): two cameras' rays pass 6 cm apart.
TRUTH_M = 0.08
BLOCK = 240


# --- building ----------------------------------------------------------------------


def build_gsr(names: list[str]) -> None:
    """Set-piece windows with the app's keypoints and each frame's reference camera."""
    from . import ground_position_cache as cache

    estimator = pose_network().factory()
    with ProcessPoolExecutor(max_workers=4) as pool:
        for name in names:
            split, clip_name = name.split("/")
            path = CACHE / "gsr" / split / f"{clip_name}.npz"
            if path.exists():
                continue
            start = time.perf_counter()
            folder = next(f for f in GsrSplit(DEFAULT_GSR, split).sequences() if f.name == clip_name)
            info, images, pitch, people = cache._labels(folder)
            images = [i for i in images if i.get("is_labeled", True)]
            before = BEFORE_CLEARANCE if info.get("action_class") == "Clearance" else BEFORE
            first = min(max(0, action_frame(info) - before), max(0, len(images) - WINDOW))
            window = (info, images[first:first + WINDOW], pitch, people)
            read, cache._labels = cache._labels, lambda _folder, window=window: window
            try:
                clip = build_clip(folder, None, estimator, pool)
            finally:
                cache._labels = read
            clip["first_frame"] = first
            path.parent.mkdir(parents=True, exist_ok=True)
            np.savez_compressed(path, **clip)
            print(f"  {name}: {len(clip['frame'])} people, {time.perf_counter() - start:.0f} s", file=sys.stderr, flush=True)


def build_issia(cameras: list[int]) -> None:
    """The app's keypoints on ISSIA's labelled people, in blocks of frames."""
    import cv2

    from . import issia

    data, estimator = issia.load(), pose_network().factory()
    for camera in cameras:
        frames = sorted(data.people[camera])
        for a in range(360, frames[-1], BLOCK):
            path = CACHE / "issia" / f"cam{camera}-{a}.npz"
            if path.exists():
                continue
            rows: dict[str, list] = {"frame": [], "label": [], "box": [], "pose": []}
            for f in (f for f in frames if a <= f < a + BLOCK):
                image = data.image(camera, f)
                if image is None:
                    continue
                boxes = np.array(list(data.people[camera][f].values()), np.float64)
                rows["frame"] += [f] * len(boxes)
                rows["label"] += list(data.people[camera][f])
                rows["box"].append(boxes)
                rows["pose"].append(estimator.estimate(cv2.cvtColor(image, cv2.COLOR_BGR2RGB), boxes).astype(np.float32))
            if rows["frame"]:
                path.parent.mkdir(parents=True, exist_ok=True)
                np.savez_compressed(path, frame=rows["frame"], label=rows["label"], box=np.concatenate(rows["box"]),
                                    pose=np.concatenate(rows["pose"]))
                print(f"  camera {camera}, frame {a}: {len(rows['frame'])} people", file=sys.stderr, flush=True)


# --- real jumps --------------------------------------------------------------------


def _window(name: str) -> dict:
    split, clip = name.split("/")
    return load_split(CACHE / "gsr", split, [clip])[0]


def _jumps_of(job: tuple[str, list[dict]]) -> dict:
    name, labels = job
    network = pose_network()
    results = locate_tracks(track_inputs(_window(name)), network.contact, network.temporal)
    found, seconds = [], 0.0
    for track, r in results.items():
        seconds += len(r.inputs) / 25
        found += [(track, r.inputs[f.first].frame_index, r.inputs[f.last].frame_index, round(f.probability, 2)) for f in r.flights]
    out = {"clip": name, "seconds": seconds, "found": [], "missed": [], "false": [], "unsure": 0}
    used = set()
    for label in labels:
        hits = [f for f in found if f[0] == label["track"] and f[1] <= label["last"] and f[2] >= label["first"]]
        used |= set(hits)
        if label["jump"] is None:
            out["unsure"] += bool(hits)
        elif label["jump"]:
            out["found" if hits else "missed"].append(label)
        else:
            out["false"] += hits
    out["false"] += [f for f in found if f not in used]
    return out


def jumps(split: str | None, workers: int) -> dict:
    labels = json.loads(LABELS.read_text(encoding="utf-8"))["moments"]
    by: dict[str, list[dict]] = {}
    for m in labels:
        if split is None or m["clip"].startswith(f"{split}/"):
            by.setdefault(m["clip"], []).append(m)
    with ProcessPoolExecutor(max_workers=workers) as pool:
        rows = list(pool.map(_jumps_of, by.items()))
    total = {k: sum(len(r[k]) for r in rows) for k in ("found", "missed", "false")}
    return {"clips": rows, "jumps": total["found"] + total["missed"], "found": total["found"], "false": total["false"],
            "unsure_called": sum(r["unsure"] for r in rows), "seconds": round(sum(r["seconds"] for r in rows))}


# --- lifted players ------------------------------------------------------------------


def lifted_track(track: list[TrackInput], at: int, height: float, path: np.ndarray, rng, hard: bool) -> list[TrackInput]:
    """A person's track with them jumping ``height`` at frame ``at`` of it: every
    keypoint and the box moved as far up as gravity has them, over the ground path."""
    half, middle = math.sqrt(2 * height / GRAVITY), track[at].time_s
    feet = [INDEX[n] for names in FOOT_POINTS.values() for n in names]
    tuck, crouch, unseen = rng.uniform(0, 0.25), rng.uniform(0.05, 0.2), rng.random(len(track)) < 0.35
    out = []
    for j, o in enumerate(track):
        t = o.time_s - middle
        flying = height > 0 and abs(t) < half
        if not np.isfinite(path[j]).all() or not (flying or (hard and abs(t) < half + 0.24)):
            out.append(o)
            continue
        points, over = o.points.copy(), np.repeat(path[j][None], len(o.points), axis=0)
        own = o.projector.height_above(points[:, :2], over)
        up = np.full(len(points), height - GRAVITY / 2 * t ** 2 if flying else 0.0)
        body = max(float(up[0]), 0.0)
        if hard and flying:
            up[feet] += tuck * math.sin(math.pi * (t + half) / (2 * half))
        elif hard and height > 0:
            up = -crouch * math.sin(math.pi * (abs(t) - half) / 0.24) * np.clip(own / 0.9, 0, 1)
        points[:, :2] += np.nan_to_num(o.projector.to_image(over, own + up) - o.projector.to_image(over, own))
        if hard:
            points[:, :2] += rng.normal(0, 0.01 * (o.box[3] - o.box[1]), (len(points), 2))
            if unseen[j]:
                points[feet, 2] = 0.0
        moved = o.projector.to_image(path[j][None], body)[0] - o.projector.to_image(path[j][None], 0.0)[0]
        out.append(replace(o, points=points, box=o.box + np.array([*moved, *moved]), mask_point=None))
    return out


def _lifted_of(job: tuple[str, bool, int]) -> list[dict]:
    name, hard, people = job
    split, clip_name = name.split("/")
    from .ground_position_cache import DEFAULT_CACHE, use_network

    network = pose_network()
    clip = use_network(load_split(DEFAULT_CACHE, split, [clip_name]), network.name, split)[0]
    by: dict[int, list[TrackInput]] = {}
    for o in track_inputs(clip):
        if o.projector is not None:
            by.setdefault(o.track_id, []).append(o)
    rng, rows = np.random.default_rng(int(clip_name[-3:]) + 1000 * hard), []
    for track in rng.permutation(sorted(by)):
        obs = sorted(by[int(track)], key=lambda o: o.time_s)
        if len(obs) < 100 or len(rows) >= 6 * people:
            continue
        base = locate_track(obs, network.contact, network.temporal)
        good = [i for i in range(35, len(obs) - 35) if len(base.feet[i]) == 2 and np.isfinite(base.pitch[i]).all() and base.low[i] < 0.1]
        if base.chance.max() > 0.2 or not good:
            continue
        i = int(rng.choice(good))
        a, b = max(0, i - 60), min(len(obs), i + 61)
        for height in (0.0, 0.2, 0.3, 0.4, 0.5, 0.7):
            r = locate_track(lifted_track(obs[a:b], i - a, height, base.path[a:b], rng, hard), network.contact, network.temporal)
            miss = r.pitch[i - a] - base.pitch[i]
            rows.append({"height": height, "found": bool(r.airborne[i - a] if height else r.airborne.any()),
                         "error_m": float(np.linalg.norm(miss)), "sigma_m": float(np.sqrt(np.linalg.eigvalsh(r.cov[i - a]).max())),
                         "sigmas": float(np.sqrt(miss @ np.linalg.solve(r.cov[i - a], miss)))})
    return rows


def lifted(clips: list[str], hard: bool, people: int, workers: int) -> dict:
    with ProcessPoolExecutor(max_workers=workers) as pool:
        rows = [r for part in pool.map(_lifted_of, [(c, hard, people) for c in clips]) for r in part]
    out = {}
    for height in sorted({r["height"] for r in rows}):
        q = [r for r in rows if r["height"] == height]
        missed = [r for r in q if height and not r["found"]]
        out[str(height)] = {
            "people": len(q), "found": round(float(np.mean([r["found"] for r in q])), 3),
            "error_median_m": round(float(np.median([r["error_m"] for r in q])), 3),
            "error_p90_m": round(float(np.percentile([r["error_m"] for r in q], 90)), 3),
            "missed_error_median_m": round(float(np.median([r["error_m"] for r in missed])), 3) if missed else None,
            "within_2_sigma": round(float(np.mean([r["sigmas"] <= 2 for r in q])), 3)}
    return out


# --- the ball ------------------------------------------------------------------------


def _placed(data, camera: int, first: int, last: int) -> dict[int, list[tuple]]:
    """Everyone in a camera's frames, placed as the app places them: ``(label, box,
    points, place, one sigma)`` by frame."""
    network, projector, by = pose_network(), GroundProjector.of_camera(data.cameras[camera]), {}
    for path in (CACHE / "issia").glob(f"cam{camera}-*.npz"):
        if not first - BLOCK <= int(path.stem.split("-")[1]) <= last:
            continue
        with np.load(path) as z:
            frame, label, box, pose = z["frame"], z["label"], z["box"].astype(np.float64), z["pose"].astype(np.float64)
        for f in np.unique(frame):
            if first <= f <= last:
                rows = np.flatnonzero(frame == f)
                hidden, mixed = covered(box[rows], pose[rows]), over_someone(box[rows], pose[rows])
                for i, h, m in zip(rows, hidden, mixed):
                    by.setdefault(int(label[i]), []).append(TrackInput(
                        int(label[i]), int(f), f / 25, box[i], pose[i], projector, hidden=h, mixed=bool(m)))
    out: dict[int, list[tuple]] = {}
    for label, obs in by.items():
        if len(obs) < 10:
            continue
        r = locate_track(obs, network.contact, network.temporal)
        for i, o in enumerate(r.inputs):
            if np.isfinite(r.pitch[i]).all():
                out.setdefault(o.frame_index, []).append(
                    (label, o.box, o.points, r.pitch[i], float(np.sqrt(np.linalg.eigvalsh(r.cov[i]).max()))))
    return out


def _ball_of(job: tuple[int, int, int, int, bool]) -> list[dict]:
    from ..world.ball import SIZE_DEPTH_FACTOR, SIZE_LOG_SIGMA
    from ..world.ball_path import DEFAULT_PATH, Sighting, about, meeting, read_path
    from ..world.models import BALL_DIAMETER_M
    from . import issia

    camera_id, step, part, parts, alone = job
    data = issia.load()
    camera, seen = data.cameras[camera_id], data.ball_px[camera_id]
    # Any moment, not only a pass: nothing says that the ball is played just then.
    settings, rng, rows = replace(DEFAULT_PATH, played_gain=0.0), np.random.default_rng(camera_id), []
    size = {f: camera.focal_px * BALL_DIAMETER_M * SIZE_DEPTH_FACTOR * math.exp(rng.normal(0, SIZE_LOG_SIGMA))
            / float(camera.rotation[2] @ (p - camera.centre)) for f, p in sorted(data.ball.items())}
    moments = [f for f in sorted(data.ball) if f in seen and not any(a <= f <= b for a, b in HELD)][::step][part::parts]
    for f in moments:
        around = [g for g in range(f - 30, f + 31) if g in seen]
        met = []
        if not alone:
            for g, people in _placed(data, camera_id, f - 45, f + 45).items():
                if g in seen:
                    met += [m for label, box, points, place, sigma in people
                            if (m := meeting((g - f) / 25, camera, seen[g], str(label), box, points, place, sigma)) is not None]
        reading = read_path([Sighting((g - f) / 25, seen[g], camera, size.get(g)) for g in around], camera,
                            lambda t, met=met: about(met, t, 0.04), settings, SIZE_DEPTH_FACTOR)
        if isinstance(reading, str):
            continue
        rows.append({"camera": camera_id, "frame": f, "truth_m": float(data.ball[f][1]), "height_m": reading.height_m,
                     "sigma_m": reading.sigma_m, "off_pitch": reading.off_pitch, "path": reading.best.label})
    return rows


def ball(cameras: list[int], step: int, alone: bool, workers: int) -> dict:
    with ProcessPoolExecutor(max_workers=workers) as pool:
        rows = [r for part in pool.map(_ball_of, [(c, step, k, 2, alone) for c in cameras for k in range(2)]) for r in part]
    truth, height, sigma = (np.array([r[k] for r in rows]) for k in ("truth_m", "height_m", "sigma_m"))
    out = {}
    for low, high in ((-1.0, 0.3), (0.3, 1.0), (1.0, 2.0), (2.0, 3.5), (3.5, 10.0)):
        m = (truth >= low) & (truth < high)
        if m.any():
            error = np.abs(height[m] - truth[m])
            out[f"{max(low, 0.0)}-{high}"] = {
                "balls": int(m.sum()), "called_off_the_pitch": round(float(np.mean([r["off_pitch"] >= 0.5 for r, k in zip(rows, m) if k])), 3),
                "error_median_m": round(float(np.median(error)), 3), "error_p90_m": round(float(np.percentile(error, 90)), 3),
                "within_2_sigma": round(float(np.mean(error <= 2 * np.hypot(sigma[m], TRUTH_M))), 3)}
    return {"by_true_height": out, "rows": rows}


# --- command line ----------------------------------------------------------------------


def main(args) -> int:
    if args.action == "build":
        names = args.clips.split(",") if args.clips else sorted({m["clip"] for m in json.loads(LABELS.read_text("utf-8"))["moments"]})
        build_gsr(names)
        build_issia([int(c) for c in args.cameras.split(",")])
        return 0
    if args.action == "jumps":
        result = jumps(args.split, args.workers)
        shown = {k: v for k, v in result.items() if k != "clips"} | {
            "missed": [m for r in result["clips"] for m in r["missed"]],
            "called_wrongly": [(r["clip"], *f) for r in result["clips"] for f in r["false"]]}
    elif args.action == "lifted":
        clips = args.clips.split(",") if args.clips else ["SNGS-021", "SNGS-029", "SNGS-054", "SNGS-087"]
        shown = result = lifted([f"valid/{c}" for c in clips], args.hard, args.people, args.workers)
    else:
        result = ball([int(c) for c in args.cameras.split(",")], args.step, args.alone, args.workers)
        shown = result["by_true_height"]
    print(json.dumps(shown, indent=1))
    if args.report:
        Path(args.report).write_text(json.dumps(result, indent=1, default=float), encoding="utf-8")
    return 0


def add_parser(sub) -> None:
    p = sub.add_parser("airborne", help="Jumps found and the ball's height, against labelled jumps, lifted players and a "
                                        "ball seen by two cameras.")
    p.add_argument("action", choices=("build", "jumps", "lifted", "ball"))
    p.add_argument("--split", choices=("train", "valid", "test"), help="jumps: one split's clips (default: all).")
    p.add_argument("--clips", help="lifted: GSR valid clips; build: split/clip names. Comma-separated.")
    p.add_argument("--hard", action="store_true", help="lifted: crouch, tuck, worse keypoints and unseen feet.")
    p.add_argument("--people", type=int, default=10, help="lifted: people per clip.")
    p.add_argument("--cameras", default="3,4", help="ball, build: ISSIA cameras.")
    p.add_argument("--step", type=int, default=20, help="ball: every Nth frame with a true height.")
    p.add_argument("--alone", action="store_true", help="ball: without the players.")
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--report", help="Write everything as JSON.")
    p.set_defaults(func=main)

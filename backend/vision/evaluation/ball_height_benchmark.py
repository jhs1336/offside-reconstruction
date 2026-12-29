"""How well the ball's height at the incident frame is read (``world.ball``).

There is no ball-height truth on the saved incidents or in SoccerNet GSR,
so two checks:

``synthetic``
    Balls simulated through the *real* cameras of the saved incidents'
    camera tracks (their pan, tilt and zoom frame by frame), started where
    the tracked ball was at the incident frame, in five kinds of play: a
    ground pass, a lofted pass from the ground, a volley (0.4-1 m), a
    header (1.8-2.6 m) and a ball in mid-flight (2-10 m, no break). The
    flight has gravity and quadratic drag integrated step by step, with a
    drag coefficient drawn from 0.008-0.024 1/m (the fit assumes 0.015 and
    holds it constant over a piece), bounces, rolling friction, and the
    pass may be a frame off the incident frame. The detections get the
    scatter and size bias measured on the saved incidents (1.1 px; sizes
    1.75% small, ±9.7% in log), 10% are missed and 3% are wild (15 px
    off). ``--no-size`` drops the sizes: gravity alone. ``--contact`` puts a
    player on the ball, as at a pass: their ground position is off by their reach
    and its own error. Scores per kind: how often it
    is called airborne, the height error at the incident frame, and how
    often the truth is within two sigmas. And for every ball called on the
    pitch, by what the call rests on (``offside.ball_height``): how far up
    it really was.
``incidents``
    The saved incidents with a ball track and a camera track: which path
    each gets and what it says at the incident frame, and the apparent
    size's distance against the pitch's (``SIZE_DEPTH_FACTOR``,
    ``SIZE_LOG_SIGMA``).

    uv run --no-sync python -m backend.vision.evaluation ball-height synthetic [--trials 40] [--seed 0]
    uv run --no-sync python -m backend.vision.evaluation ball-height incidents
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np

from backend.vision.ball.models import BallTrack
from backend.vision.calibration.camera_tracking.models import CameraTrack, camera_at
from backend.vision.offside.ball_height import GROUND_SIGMA_M, ground_sigma
from backend.vision.world.ball import (
    CONTACT_REACH_M,
    BallContact,
    BallInputs,
    BallObservation,
    observations_from_track,
    reconstruct_ball,
    size_depth_m,
)
from backend.vision.world.frames import image_to_world_at_height
from backend.vision.world.models import BALL_DIAMETER_M, BALL_RADIUS_M

INCIDENTS = Path("data/incidents")
KINDS = ("ground pass", "lofted pass", "volley", "header", "mid-flight")
DRAG_RANGE = (0.008, 0.024)
PIXEL_NOISE = 1.1
SIZE_BIAS = 1.0175
SIZE_NOISE = 0.097
MISS = 0.1
WILD = 0.03
#: One sigma of a player's ground position (m), with ``--contact``.
PLAYER_SIGMA = 0.08
FRAMES = 20


def _sources() -> list[tuple[str, BallTrack, CameraTrack, int]]:
    out = []
    for path in sorted(INCIDENTS.glob("*/ball_track.json")):
        cam_path = path.parent / "camera_track.json"
        if not cam_path.exists():
            continue
        record = json.loads(path.read_text())
        camera = CameraTrack.model_validate(json.loads(cam_path.read_text())["track"])
        if camera.status != "ok" or camera.position_m is None:
            continue
        out.append((path.parent.name, BallTrack.model_validate(record["result"]), camera,
                    int(record["incident_frame_index"])))
    return out


# --- synthetic -----------------------------------------------------------------


def _simulate(p0, v0, duration: float, flying: bool, drag: float, backwards: bool = False, h: float = 0.002):
    """The centre ``s`` seconds after (or before) passing ``p0`` with velocity
    ``v0``: in flight with gravity and quadratic drag (bouncing, damped, off
    the pitch going forwards), or rolling with drag and rolling friction."""
    step = -h if backwards else h
    times, points = [0.0], [np.array(p0, float)]
    p, v = np.array(p0, float), np.array(v0, float)
    s = 0.0
    while s < duration:
        speed = float(np.linalg.norm(v))
        a = -drag * speed * v
        if flying:
            a[1] -= 9.81
        else:
            a[1] = 0.0
            if speed > 1e-6:
                a -= 0.6 * v / speed
        v = v + a * step
        p = p + v * step
        if flying and not backwards and p[1] < BALL_RADIUS_M:
            p[1] = 2 * BALL_RADIUS_M - p[1]
            v[1] = -0.6 * v[1]
        s += h
        times.append(s)
        points.append(p.copy())
    times_a, points_a = np.array(times), np.array(points)
    return lambda q: np.array([np.interp(q, times_a, points_a[:, k]) for k in range(3)])


def _scenario(kind: str, rng: np.random.Generator, centre: np.ndarray):
    """The ball's centre as a function of time (s from the incident frame)
    and its true height at the incident frame."""
    ang = rng.uniform(0, 2 * math.pi, 2)
    out_dir = np.array([math.cos(ang[0]), 0.0, math.sin(ang[0])])
    in_dir = np.array([math.cos(ang[1]), 0.0, math.sin(ang[1])])
    up = np.array([0.0, 1.0, 0.0])
    k = rng.uniform(*DRAG_RANGE)
    if kind == "mid-flight":
        start = centre + up * rng.uniform(2.0, 10.0)
        v = out_dir * rng.uniform(10, 25) + up * rng.uniform(-6, 6)
        after = _simulate(start, v, 1.0, True, k)
        before = _simulate(start, v, 1.0, True, k, backwards=True)
        return (lambda t: after(t) if t >= 0 else before(-t)), float(start[1])
    t_kick = float(rng.choice([-1, 0, 0, 0, 1])) * 0.04
    if kind == "ground pass":
        h = BALL_RADIUS_M
        v_in, v_out = in_dir * rng.uniform(0.5, 4), out_dir * rng.uniform(5, 20)
        fly_in = fly_out = False
    elif kind == "lofted pass":
        h = BALL_RADIUS_M
        v_in = in_dir * rng.uniform(0.5, 4)
        v_out = out_dir * rng.uniform(8, 20) + up * rng.uniform(3, 10)
        fly_in, fly_out = False, True
    else:
        h = rng.uniform(0.4, 1.0) if kind == "volley" else rng.uniform(1.8, 2.6)
        v_in = in_dir * rng.uniform(5, 15) + up * rng.uniform(-6, -1)
        v_out = out_dir * rng.uniform(8, 20) + up * rng.uniform(-1, 6)
        fly_in = fly_out = True
    start = centre + up * h
    after = _simulate(start, v_out, 1.0, fly_out, k)
    before = _simulate(start, v_in, 1.0, fly_in, k, backwards=True)

    def at(t):
        return after(t - t_kick) if t >= t_kick else before(t_kick - t)

    return at, float(at(0.0)[1])


def synthetic(trials: int, seed: int, sizes: bool = True, contact: bool = False) -> dict:
    rng = np.random.default_rng(seed)
    sources = _sources()
    rows = {k: [] for k in KINDS}
    for kind in KINDS:
        for i in range(trials):
            name, track, cam_track, fi = sources[i % len(sources)]
            frame = cam_track.frame(fi)
            if frame is None:
                continue
            centre_cam = camera_at(cam_track, frame)
            seen = track.at(fi)
            if seen is None:
                continue
            centre = image_to_world_at_height(centre_cam, np.array([[seen.x, seen.y]]), 0.0)[0]
            if not np.isfinite(centre).all():
                continue
            centre[1] = 0.0
            at, truth = _scenario(kind, rng, centre)
            fps = track.fps or 25.0
            obs, incident = [], None
            for k in range(-FRAMES, FRAMES + 1):
                f = cam_track.frame(fi + k)
                if f is None:
                    continue
                cam = camera_at(cam_track, f)
                t = k / fps
                p = at(t)
                pix, front = cam.project(p[None])
                if not front[0] or not np.isfinite(pix).all():
                    continue
                u, v = pix[0]
                if not (0 <= u < cam.width and 0 <= v < cam.height):
                    continue
                depth = float(cam.rotation[2] @ (p - cam.centre))
                size = cam.focal_px * BALL_DIAMETER_M / depth / SIZE_BIAS * math.exp(rng.normal(0, SIZE_NOISE))
                if not sizes:
                    size = None
                noisy = pix[0] + rng.normal(0, PIXEL_NOISE, 2)
                if rng.random() < WILD:
                    noisy = noisy + rng.normal(0, 15, 2)
                if k == 0:
                    incident = (cam, tuple(noisy), size)
                if rng.random() < MISS and k != 0:
                    continue
                obs.append(BallObservation(frame_index=fi + k, time_s=t, image=tuple(noisy), camera=cam,
                                           sigma_px=3.5, size_px=size))
            if incident is None:
                continue
            cam, image, size = incident
            on = None
            if contact and kind != "mid-flight":
                stands = at(0.0)[[0, 2]] + rng.normal(0, math.hypot(CONTACT_REACH_M, PLAYER_SIGMA), 2)
                on = BallContact(key="player", pitch_m=(float(stands[0]), float(stands[1])), sigma_m=PLAYER_SIGMA)
            got = reconstruct_ball(BallInputs(image=image, camera=cam, size_px=size, observations=tuple(obs), contact=on))
            rows[kind].append({"incident": name, "truth": truth, "height": got.automatic_height_m,
                               "sigma": got.automatic_sigma_m, "state": got.automatic_state,
                               "ground_sigma": ground_sigma(got) if got.automatic_state == "ground" else None,
                               "path": got.trajectory.pieces if got.trajectory else None})
    summary = {}
    for kind, r in rows.items():
        if not r:
            continue
        err = np.array([x["height"] - x["truth"] for x in r])
        air = np.array([x["state"] == "airborne" for x in r])
        covered = [abs(x["height"] - x["truth"]) <= 2 * x["sigma"] for x in r if x["sigma"] is not None]
        summary[kind] = {
            "n": len(r), "airborne_share": round(float(air.mean()), 3),
            "truth_median_m": round(float(np.median([x["truth"] for x in r])), 2),
            "abs_error_median_m": round(float(np.median(np.abs(err))), 3),
            "abs_error_p90_m": round(float(np.percentile(np.abs(err), 90)), 3),
            "within_2_sigma": round(float(np.mean(covered)), 3) if covered else None,
        }
    called = {}
    for basis, sigma in GROUND_SIGMA_M.items():
        up = [x["truth"] - BALL_RADIUS_M for kind, r in rows.items() if kind != "mid-flight" for x in r
              if x["ground_sigma"] == sigma]
        if up:
            called[basis] = {"n": len(up), "assumed_m": sigma, "rms_m": round(float(np.sqrt(np.mean(np.square(up)))), 3)}
    return {"summary": summary, "called_on_the_pitch": called, "rows": rows}


# --- the saved incidents --------------------------------------------------------


def incidents() -> dict:
    out = {}
    ratios = []
    for name, track, camera, fi in _sources():
        obs = observations_from_track(track, camera, fi)
        for o in obs:
            if o.size_px is None:
                continue
            g = image_to_world_at_height(o.camera, np.array([o.image]), BALL_RADIUS_M)[0]
            if np.isfinite(g).all():
                ratios.append(size_depth_m(o.camera, o.size_px) / float(o.camera.rotation[2] @ (g - o.camera.centre)))
        seen, frame = track.at(fi), camera.frame(fi)
        if seen is None or frame is None:
            out[name] = {"fitted": False, "reason": "no ball or no camera at the incident frame"}
            continue
        # Without the players: what the path alone says.
        got = reconstruct_ball(BallInputs(image=(seen.x, seen.y), camera=camera_at(camera, frame), size_px=None,
                                          observations=tuple(obs)))
        if got.trajectory is None:
            out[name] = {"fitted": False, "reason": "; ".join(got.notes)}
            continue
        path = got.trajectory
        out[name] = {"fitted": True, "detections": path.observations, "outliers": path.outliers, "rms_px": path.rms_px,
                     "pieces": path.pieces, "changes": [(c.kind, c.time_s) for c in path.changes], "off_pitch": got.off_pitch,
                     "height_m": got.automatic_height_m, "sigma_m": got.automatic_sigma_m}
    lr = np.log(np.array(ratios))
    size = {"detections": len(ratios), "median_ratio": round(float(np.exp(np.median(lr))), 4),
            "robust_log_sigma": round(float(1.4826 * np.median(np.abs(lr - np.median(lr)))), 4)}
    return {"incidents": out, "size_vs_pitch_distance": size}


def main(args) -> int:
    if args.action == "synthetic":
        result = synthetic(args.trials, args.seed, sizes=not args.no_size, contact=args.contact)
        print(f"{'kind':12s} {'n':>4s} {'airborne':>9s} {'truth h':>8s} {'|err| med':>10s} {'p90':>7s} {'in 2sd':>6s}")
        for kind, s in result["summary"].items():
            print(f"{kind:12s} {s['n']:4d} {s['airborne_share']:9.2f} {s['truth_median_m']:8.2f} "
                  f"{s['abs_error_median_m']:10.3f} {s['abs_error_p90_m']:7.3f} "
                  f"{s['within_2_sigma'] if s['within_2_sigma'] is not None else '-':>6}")
        for basis, s in result["called_on_the_pitch"].items():
            print(f"called on the pitch, {basis}: {s['n']} balls, really {s['rms_m']} m up (RMS), assumed {s['assumed_m']}")
    else:
        result = incidents()
        for name, r in result["incidents"].items():
            if not r["fitted"]:
                print(f"{name[:8]}  not fitted: {r['reason']}")
                continue
            print(f"{name[:8]}  {r['detections']} detections, {r['outliers']} off the path ({r['rms_px']} px): off the pitch "
                  f"{r['off_pitch']}, h {r['height_m']} +- {r['sigma_m']} m, {' / '.join(r['pieces'])}")
        print("size distance / pitch distance:", result["size_vs_pitch_distance"])
    if args.report:
        Path(args.report).write_text(json.dumps(result, indent=1, default=float))
    return 0


def add_parser(sub) -> None:
    p = sub.add_parser("ball-height", help="How well the ball's height at the incident frame is read "
                       "(synthetic flights through real camera tracks; the saved incidents).")
    p.add_argument("action", choices=("synthetic", "incidents"))
    p.add_argument("--trials", type=int, default=40, help="Synthetic balls per kind of play.")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--no-size", action="store_true", help="Synthetic detections without their sizes.")
    p.add_argument("--contact", action="store_true", help="Synthetic balls with a player on them, as at a pass.")
    p.add_argument("--report", help="Write the results as JSON.")
    p.set_defaults(func=main)

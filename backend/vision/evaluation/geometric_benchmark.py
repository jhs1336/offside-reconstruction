"""Approach B (geometry first) measured where it can be without 3D truth
of broadcast footballers.

**Synthetic poses** (``truth``, ``synthetic``). Approach A's model (SAM 3D
Body) gives realistic 3D poses of the real people of the calibrated
incidents, placed on the pitch by ground contact (``placement``). Those
are taken as truth: projected through the incident's own camera (lens
included), with Gaussian pixel noise of a share of the box height and
landmarks dropped at random, and with the ground position moved by
``GROUND_NOISE_M``, they are what approach B is given. B never sees the
3D, and its proportions (``skeleton.TEMPLATE``) are not SAM's, so the
test is not circular; but the poses are SAM's idea of these people, and
the 2D errors are white noise, not a 2D model's (swaps, borrowed limbs,
definition offsets). Single frames only: there is no truth of motion.

Measured per variant (B in full; without hypotheses; without the pose
term; without the ground term; and the flat baseline, every landmark's
ray met at the vertical plane through the ground position, square to the
camera):

- MPJPE, over the 25 landmarks SAM has (no top of the head), and after
  removing the mean offset (the shape alone);
- the error along the camera ray (depth) apart;
- depth order: per limb bone, whether the far end is nearer or further
  from the camera than the near end, where the truth differs by 5 cm;
- the uncertainty: the share of joints inside their Laplace 95% ellipsoid,
  and the share within 10 cm in the best fit or a plausible alternative.

**Hand labels** (``labelled``). B's projected landmarks on the sample's
people (``pose.labels``) in incidents with a full calibration, cached as
``data/reports/body-cache/labelled/geometric-w{window}.npz`` (NaN for
people B cannot fit). ``body report`` scores them, and the 2D models on
the same people, once enough people are labelled.

Commands (``python -m backend.vision.evaluation geometric ...``):
``truth``, ``synthetic``, ``labelled``; and the bone proportions of a 2D
model (``geometric_proportions``): ``proportions-collect``,
``proportions``, ``proportions-validate``, ``proportions-synthetic``.
"""

from __future__ import annotations

import json
import time
from dataclasses import replace
from pathlib import Path

import cv2
import numpy as np

from ..calibration.camera_model.camera import Camera
from ..pose.landmarks import INDEX, LANDMARKS
from ..reconstruction.geometric import FrameObservation, GeometricSettings, GroundEvidence, PersonWindow, Weights
from ..reconstruction.geometric.skeleton import SUPPORT, TREE
from ..reconstruction.geometric.solve import fit
from .body_benchmark import CACHE, _frame_inputs, _mask

REPO_ROOT = Path(__file__).resolve().parents[3]
SYNTHETIC = CACHE / "synthetic"
MIN_BOX = 40.0
NOISE_LEVELS = (0.01, 0.02, 0.04)
DROP_RATE = 0.15
GROUND_NOISE_M = 0.3
SEED = 0
#: Limb bones whose depth order is scored.
ORDER_BONES = [b for b in TREE if b.group in ("upper_arm", "forearm", "thigh", "shank")]


def _incidents() -> list[Path]:
    from ..pose.labels import INCIDENTS

    return sorted(p for p in INCIDENTS.iterdir() if (p / "calibration.json").exists())


def run_truth(variant: str | None = None, out: Path = SYNTHETIC / "truth.npz") -> Path:
    """SAM 3D Body (unprompted) on every detected person at least
    ``MIN_BOX`` px tall in the calibrated incidents, placed by contact."""
    from ..reconstruction.appearance import AppearanceSettings, PersonInput, model_requests
    from ..reconstruction.inputs import pinhole_frame, refine_masks
    from ..reconstruction.mhr import to_canonical
    from ..reconstruction.placement import CameraFrameBody, place
    from ..reconstruction.prompts import PromptSettings
    from ..reconstruction.sam3d import DEFAULT_VARIANT, SamBodyEstimator

    estimator = SamBodyEstimator(variant or DEFAULT_VARIANT)
    settings = AppearanceSettings(prompts=PromptSettings(mode="none"))
    rows = {"incident": [], "box": [], "world": [], "stature": []}
    cameras = {}
    for folder in _incidents():
        camera, detected = _frame_inputs(folder)
        if camera is None:
            continue
        detected = [(b, m) for b, m in detected if b[3] - b[1] >= MIN_BOX]
        if not detected:
            continue
        image = cv2.imread(str(folder / "frame.png"))[..., ::-1].copy()
        frame = pinhole_frame(image, camera)
        boxes = np.array([b for b, _ in detected], np.float64)
        refined = refine_masks(boxes, [_mask(m) for _, m in detected])
        people = [PersonInput(key=str(i), class_name="player", box=tuple(b), mask=m)
                  for i, ((b, _), m) in enumerate(zip(detected, refined))]
        requests = model_requests(frame, people, refined, settings)
        estimates = estimator.estimate(frame.image, camera.intrinsic_matrix, requests, settings.prompts)
        for p, est in zip(people, estimates):
            placed = place(camera, CameraFrameBody(est.vertices, est.keypoints, est.rest_height_m), "contact")
            if placed.mode != "contact" or not 1.45 <= placed.stature_m <= 2.15:
                continue
            rows["incident"].append(folder.name)
            rows["box"].append(p.box)
            rows["world"].append(to_canonical(placed.keypoints))
            rows["stature"].append(placed.stature_m)
        cameras[folder.name] = _camera_dict(camera)
        print(f"  {folder.name}: {len(people)} people", flush=True)
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out, incident=np.array(rows["incident"]), box=np.array(rows["box"]),
                        world=np.array(rows["world"]), stature=np.array(rows["stature"]),
                        cameras=json.dumps(cameras))
    return out


def _camera_dict(c: Camera) -> dict:
    return {"focal_px": c.focal_px, "rotation": c.rotation.tolist(), "centre": c.centre.tolist(), "width": c.width,
            "height": c.height, "lens_k": c.lens_k}


def _camera(d: dict) -> Camera:
    return Camera(d["focal_px"], np.array(d["rotation"]), np.array(d["centre"]), d["width"], d["height"], d["lens_k"])


def flat_baseline(frame: FrameObservation, ground: np.ndarray) -> np.ndarray:
    """Every landmark's ray met at the vertical plane through the ground
    position, square to the camera's horizontal view of it."""
    cam = frame.camera
    n = ground - cam.centre
    n[1] = 0.0
    n /= np.linalg.norm(n)
    out = np.full((len(LANDMARKS), 3), np.nan)
    lm = frame.landmarks
    ok = np.isfinite(lm[:, 0])
    rays = cam.rays(lm[ok, :2])
    s = ((ground - cam.centre) @ n) / (rays @ n)
    out[ok] = cam.centre + s[:, None] * rays
    return out


def _variants(base: GeometricSettings) -> dict[str, GeometricSettings | None]:
    return {
        "full": base,
        "no hypotheses": replace(base, hypotheses=False),
        "no pose term": replace(base, weights=replace(base.weights, pose=0.0)),
        "no ground term": replace(base, weights=replace(base.weights, ground=0.0)),
        "flat baseline": None,
    }


def run_synthetic(truth: Path = SYNTHETIC / "truth.npz", noise: tuple[float, ...] = NOISE_LEVELS,
                  limit: int | None = None) -> dict:
    z = np.load(truth)
    cameras = {k: _camera(v) for k, v in json.loads(str(z["cameras"])).items()}
    rng = np.random.default_rng(SEED)
    n = len(z["incident"]) if limit is None else min(limit, len(z["incident"]))
    scored = np.array([j for j, name in enumerate(LANDMARKS) if name != "head_top"])
    results: dict = {"people": n, "noise": {}}
    for level in noise:
        per: dict[str, dict[str, list]] = {}
        for i in range(n):
            cam = cameras[str(z["incident"][i])]
            truth3 = z["world"][i]
            pix = cam.project(truth3)[0]
            ok = np.isfinite(pix).all(axis=1) & np.isfinite(truth3).all(axis=1)
            if ok.sum() < 15:
                continue
            x0, y0 = pix[ok].min(axis=0)
            x1, y1 = pix[ok].max(axis=0)
            box = (float(x0), float(y0), float(x1), float(y1))
            h = y1 - y0
            seen = ok & (rng.random(len(LANDMARKS)) >= DROP_RATE)
            lm = np.full((len(LANDMARKS), 3), np.nan)
            lm[seen, :2] = pix[seen] + rng.normal(0, level * h, (int(seen.sum()), 2))
            lm[seen, 2] = 0.9
            support = truth3[list(SUPPORT)]
            g = support[:, [0, 2]].mean(axis=0) + rng.normal(0, GROUND_NOISE_M, 2)
            ge = GroundEvidence((float(g[0]), float(g[1])), ((GROUND_NOISE_M ** 2, 0.0), (0.0, GROUND_NOISE_M ** 2)))
            frame = FrameObservation(0, 0.0, cam, lm, box, ge)
            person = PersonWindow(str(i), "player", (frame,), 0)
            rays = truth3 - cam.centre
            rays /= np.linalg.norm(rays, axis=1, keepdims=True)
            for name, settings in _variants(GeometricSettings()).items():
                start = time.perf_counter()
                if settings is None:
                    X = flat_baseline(frame, np.array([g[0], 0.0, g[1]]))
                    f = None
                else:
                    f = fit(person, settings)
                    X = f.best.X[0]
                elapsed = time.perf_counter() - start
                rec = per.setdefault(name, {k: [] for k in ("mpjpe", "shape", "depth", "lateral", "order", "inside",
                                                             "covered", "stature", "seconds", "groups")})
                use = scored[np.isfinite(X[scored]).all(axis=1) & np.isfinite(truth3[scored]).all(axis=1)]
                err = X[use] - truth3[use]
                rec["mpjpe"].append(float(np.linalg.norm(err, axis=1).mean()))
                off = err.mean(axis=0)
                rec["shape"].append(float(np.linalg.norm(err - off, axis=1).mean()))
                depth = (err * rays[use]).sum(axis=1)
                rec["depth"].append(float(np.abs(depth).mean()))
                rec["lateral"].append(float(np.linalg.norm(err - depth[:, None] * rays[use], axis=1).mean()))
                rec["seconds"].append(elapsed)
                groups = {}
                for gname, members in (("arms", ("elbow", "wrist")), ("legs", ("knee", "ankle")),
                                       ("trunk", ("shoulder", "hip")), ("feet", ("heel", "big_toe"))):
                    idx = [INDEX[f"{s}_{m}"] for s in ("left", "right") for m in members]
                    groups[gname] = float(np.linalg.norm(X[idx] - truth3[idx], axis=1).mean())
                rec["groups"].append(groups)
                for b in ORDER_BONES:
                    a, c = b.ij
                    t = (truth3[c] - truth3[a]) @ rays[c]
                    if abs(t) >= 0.05 and np.isfinite(X[[a, c]]).all():
                        rec["order"].append(bool(np.sign((X[c] - X[a]) @ rays[c]) == np.sign(t)))
                if f is not None:
                    rec["stature"].append(f.best.stature_m - float(z["stature"][i]))
                    cov = f.covariance[use]
                    for e, C in zip(err, cov):
                        try:
                            rec["inside"].append(bool(e @ np.linalg.solve(C, e) <= 7.81))
                        except np.linalg.LinAlgError:
                            pass
                    best = np.linalg.norm(err, axis=1)
                    alts = [np.linalg.norm(a.joints[use] - truth3[use], axis=1) for a in f.alternatives]
                    near = np.minimum.reduce([best, *alts]) if alts else best
                    rec["covered"].append(float((near <= 0.10).mean()))
        summary = {}
        for name, rec in per.items():
            summary[name] = {
                "mpjpe_m": float(np.mean(rec["mpjpe"])), "shape_m": float(np.mean(rec["shape"])),
                "depth_m": float(np.mean(rec["depth"])), "lateral_m": float(np.mean(rec["lateral"])),
                "depth_order": float(np.mean(rec["order"])) if rec["order"] else None,
                "inside_95": float(np.mean(rec["inside"])) if rec["inside"] else None,
                "within_10cm_best_or_alternative": float(np.mean(rec["covered"])) if rec["covered"] else None,
                "stature_error_m": float(np.mean(rec["stature"])) if rec["stature"] else None,
                "stature_abs_error_m": float(np.mean(np.abs(rec["stature"]))) if rec["stature"] else None,
                "groups_m": {g: float(np.mean([r[g] for r in rec["groups"]])) for g in rec["groups"][0]},
                "seconds": float(np.mean(rec["seconds"])),
                "people": len(rec["mpjpe"]),
            }
        results["noise"][str(level)] = summary
        print(f"noise {level:.0%} of the box height", flush=True)
        _print(summary)
    return results


def _print(summary: dict) -> None:
    for name, s in summary.items():
        extra = ""
        if s["inside_95"] is not None:
            extra = (f"  inside 95% {s['inside_95']:.2f}  best-or-alt within 10 cm "
                     f"{s['within_10cm_best_or_alternative']:.2f}  stature {s['stature_error_m']:+.3f}")
        groups = " ".join(f"{g} {v:.3f}" for g, v in s["groups_m"].items())
        print(f"  {name:<16} MPJPE {s['mpjpe_m']:.3f}  shape {s['shape_m']:.3f}  depth {s['depth_m']:.3f}  "
              f"lateral {s['lateral_m']:.3f}  order {s['depth_order']:.2f}  {s['seconds']:.2f}s{extra}")
        print(f"  {'':<16} {groups}")


# ------------------------------------------------------------ hand labels


def run_labelled(window: int = 0, landmarks: str = "rtmpose-l-halpe26", cache: Path = CACHE,
                 proportions: str = "measured") -> Path:
    """B on every sample person in an incident with a full calibration;
    their projected landmarks cached (NaN where B was not run). With
    ``window``, neighbouring frames are used where the incident has
    tracks, keypoints and a camera track (``api.body_windows``)."""
    from backend.api.body_windows import PersonEntry, TrackSources, build_windows, ground_evidence
    from backend.api.incident_store import IncidentStore

    from ..ground_positions.models import FrameGroundPositions
    from ..pose.labels import INCIDENTS, load_sample
    from .pose_benchmark import CACHE as POSE_CACHE

    from ..reconstruction.geometric.proportions import load as load_proportions

    sample = load_sample()
    if sample is None:
        raise FileNotFoundError("no pose-label sample yet: open the Pose labels view, or run `pose sample`")
    settings = GeometricSettings(proportions=load_proportions(landmarks) if proportions == "measured" else None)
    z = np.load(POSE_CACHE / "labelled" / f"{landmarks}.npz")
    pred = dict(zip([str(i) for i in z["ids"]], z["pred"]))
    store = IncidentStore(INCIDENTS)
    out = np.full((len(sample.tasks), len(LANDMARKS), 3), np.nan)
    by_incident: dict[str, list[int]] = {}
    for i, t in enumerate(sample.tasks):
        by_incident.setdefault(t.incident_id, []).append(i)
    seconds, fitted, used_window = 0.0, 0, 0
    for incident_id, rows in by_incident.items():
        folder = INCIDENTS / incident_id
        camera, _ = _frame_inputs(folder)
        if camera is None:
            continue
        ground = {}
        gp = folder / "ground_positions.json"
        if gp.exists():
            result = FrameGroundPositions.model_validate(json.loads(gp.read_text(encoding="utf-8"))["result"])
            ground = {g.id: g for g in result.positions}

        def _get(read):
            try:
                return read(incident_id)
            except Exception:  # missing or older record: no neighbours
                return None

        sources = TrackSources(tracks=_get(store.get_player_tracks), poses=_get(store.get_track_poses),
                               camera=_get(store.get_camera_track), positions=_get(store.get_track_positions))
        entries = [PersonEntry(key=sample.tasks[i].detection_id, class_name=sample.tasks[i].class_name,
                               box=tuple(sample.tasks[i].box), landmarks=pred[sample.tasks[i].id],
                               ground=ground_evidence(ground.get(sample.tasks[i].detection_id)))
                   for i in rows]
        windows, info, _ = build_windows(entries, camera, window, sources)
        used_window += sum(len(w.frames) > 1 for w in windows)
        for i, person in zip(rows, windows):
            start = time.perf_counter()
            try:
                f = fit(person, settings)
            except ValueError:
                continue
            seconds += time.perf_counter() - start
            fitted += 1
            out[i, :, :2] = camera.project(f.best.X[person.centre])[0]
            out[i, :, 2] = 1.0
        print(f"  {incident_id}: {len(rows)} people", flush=True)
    suffix = "" if settings.proportions else "-template"
    path = cache / "labelled" / f"geometric{suffix}-w{window}.npz"
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, pred=out, ids=np.array([t.id for t in sample.tasks]), seconds=seconds,
                        landmarks=landmarks, fitted=fitted, window_people=used_window)
    print(f"  fitted {fitted} of {len(sample.tasks)} people ({used_window} over a window)")
    return path


def main(args) -> int:
    if args.action.startswith("proportions"):
        from .geometric_proportions import main as proportions_main

        return proportions_main(args)
    if args.action == "truth":
        print(f"  wrote {run_truth()}")
    elif args.action == "synthetic":
        result = run_synthetic(limit=args.limit)
        if args.report:
            Path(args.report).parent.mkdir(parents=True, exist_ok=True)
            Path(args.report).write_text(json.dumps(result, indent=2), encoding="utf-8")
    elif args.action == "labelled":
        for w in (int(x) for x in args.window.split(",")):
            for props in args.proportions.split(","):
                print(f"labelled: geometric, window ±{w}, {props} proportions", flush=True)
                print(f"  wrote {run_labelled(w, proportions=props)}")
    return 0


def add_parser(sub) -> None:
    p = sub.add_parser("geometric", help="Measure approach B (geometry-first 3D skeletons): synthetic poses and the "
                       "hand-labelled players.")
    p.add_argument("action", choices=("truth", "synthetic", "labelled", "proportions-collect", "proportions",
                                      "proportions-validate", "proportions-synthetic"))
    p.add_argument("--model", default="rtmpose-l-halpe26", help="The 2D model whose proportions are measured.")
    p.add_argument("--noise", type=float, default=0.02, help="Synthetic 2D noise, a share of the box height.")
    p.add_argument("--save", action="store_true", help="Store the measured proportions for the 2D model.")
    p.add_argument("--limit", type=int, help="At most this many synthetic people.")
    p.add_argument("--window", default="0,3", help="Comma-separated windows (frames each side) for `labelled`.")
    p.add_argument("--proportions", default="measured,template",
                   help="`labelled`: the 2D model's measured bone proportions, the template's, or both.")
    p.add_argument("--report", help="Write the synthetic results as JSON.")
    p.set_defaults(func=main)


__all__ = ["run_truth", "run_synthetic", "run_labelled", "flat_baseline", "Weights"]

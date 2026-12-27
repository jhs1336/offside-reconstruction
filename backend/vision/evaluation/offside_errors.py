"""Measure the errors the offside margin's uncertainty is made of.

    uv run --no-sync python -m backend.vision.evaluation offside-errors calibration [--frames 200] [--workers 6]
        [--split val] [--report FILE]
    uv run --no-sync python -m backend.vision.evaluation offside-errors bodies|incidents [--report FILE]

``calibration``: how far wrong the calibration puts two people *relative to
each other* along the pitch, which is all an offside margin depends on. On
SoccerNet Camera Calibration frames, the automatic camera is compared with
the camera fitted to the frame's own annotations (``camera_ceiling``): two
points of the pitch that the frame shows, near one goal and within 3 m of
each other along the pitch, are put on the pitch through both. The error is
set against what the automatic camera's covariance predicts for the same
two points, which gives the factor the covariance has to be scaled by.
Heights are measured the same way, on points 1 m up.

``bodies``: the same people reconstructed by different approaches on the
saved incidents: how far their most forward eligible points are apart,
against what the error model expects. Not an error against the truth: what
the approaches share (the 2D landmarks, the calibration, for A and C the
body model) does not show.

``incidents``: every saved incident's boundary, margins and uncertainties.
"""

from __future__ import annotations

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

DATA = Path("data/samples/camera-callibration-frames/train")
#: Points this near the goal line (m), in pairs at most this far apart along the pitch.
NEAR_GOAL_M = 40.0
ALONG_M = 3.0
#: Pairs by their distance across the pitch (m).
ACROSS_M = ((0.0, 5.0), (5.0, 15.0), (15.0, 30.0), (30.0, 60.0))
#: The annotations have to agree with their own camera this well (median
#: marking error, px at 960 wide) to judge another.
JUDGE_PX = 3.0
PAIRS = 400
#: Lines this near the annotated ones (median, px at 960 wide) look to sit on them.
FITS_PX = 2.0


def pair_errors(reference, automatic, parameters, covariance, length: float, width: float, seed: int = 0) -> dict | None:
    """One frame's relative errors: per distance across the pitch, the RMS
    error of a pair along it (m) and the RMS the covariance predicts, on
    the ground and per metre of height. ``None``: too little pitch in view."""
    from backend.vision.offside.uncertainty import camera_modes, camera_shift

    x, z = np.meshgrid(np.arange(0.5, length, 1.0), np.arange(0.5, width, 1.0))
    grid = np.column_stack([x.ravel(), np.zeros(x.size), z.ravel()])
    image, front = reference.project(grid)
    seen = front & np.all((image >= 0) & (image <= [reference.width, reference.height]), axis=1)
    left = grid[seen][:, 0].mean() < length / 2 if seen.any() else True
    depth = grid[:, 0] if left else length - grid[:, 0]
    p = grid[seen & (depth <= NEAR_GOAL_M)]
    if len(p) < 50 or not np.isfinite(automatic.to_plane(reference.project(p)[0])).all():
        return None
    raised = p + [0.0, 1.0, 0.0]
    ground, _ = camera_shift(reference, automatic, p)
    _, up = camera_shift(reference, automatic, raised)
    # The ground under a raised point is the point itself.
    modes = camera_modes(automatic, parameters, covariance, raised)
    rng = np.random.default_rng(seed)
    out = {}
    for lo, hi in ACROSS_M:
        a, b = rng.integers(0, len(p), (2, 60 * PAIRS))
        across = np.abs(p[a, 2] - p[b, 2])
        ok = (across >= lo) & (across < hi) & (np.abs(p[a, 0] - p[b, 0]) <= ALONG_M) & (a != b)
        a, b = a[ok][:PAIRS], b[ok][:PAIRS]
        error = ground[a] - ground[b]
        if len(a) < 20 or not np.isfinite(error).all():
            continue
        predicted = np.sqrt(sum((g[a] - g[b]) ** 2 for g, _ in modes))
        out[f"{lo:g}-{hi:g}"] = {"error_m": float(np.sqrt(np.mean(error ** 2))),
                                 "predicted_m": float(np.sqrt(np.mean(predicted ** 2)))}
    height = np.sqrt(sum(h ** 2 for _, h in modes))
    out["height"] = {"error_m": float(np.sqrt(np.nanmean(up ** 2))), "predicted_m": float(np.sqrt(np.nanmean(height ** 2)))}
    return out


def _frame(job) -> dict | None:
    from backend.vision.calibration.camera_model.models import camera_of
    from backend.vision.calibration.hybrid_calibration.calibrator import fit_prepared, prepare_from
    from backend.vision.calibration.semantic_markings.decode import decode
    from backend.vision.calibration.semantic_markings.labels import from_soccernet
    from backend.vision.calibration.semantic_markings.models import SemanticDetection
    from backend.vision.calibration.hybrid_calibration.lens import distort

    from .camera_ceiling import annotation_camera
    from .camera_metrics import half_turned
    from .semantic_metrics import marking_errors
    from .soccernet_calibration import SoccerNetCalibrationSet

    folder, name, probs, scale, settings, model, size = job
    frame = SoccerNetCalibrationSet(Path(folder)).load(name)
    w, h = frame.width, frame.height
    probs = probs.astype(np.float32)
    keypoints, lines = decode(probs, scale, settings, frame=(w, h))
    detection = SemanticDetection(model=model, image_width=w, image_height=h, input_width=size[0], input_height=size[1],
                                  keypoints=keypoints, lines=lines)
    cal = fit_prepared(prepare_from(frame.read_image(), probs, scale, detection))
    if cal.status != "ok" or cal.camera is None or cal.camera.status != "ok":
        return None
    truth = from_soccernet(frame.polylines, w, h)
    auto = camera_of(cal.camera)
    reference, dims = annotation_camera(truth, w, h, start=np.array(cal.homography_pitch_to_image))
    if reference is None:
        return None

    def errors(cam, d):
        e = marking_errors(cam.ground_homography(), truth, d, lambda p: distort(p, cam.lens_k, w, h))
        return np.array(list(e.values())) * 960 / w

    judged = errors(reference, dims)
    if len(judged) < 2 or np.median(judged) > JUDGE_PX:
        return None
    # The pitch looks the same from both ends: compare the same end.
    turned = half_turned(reference, dims)
    centre = np.array([[w / 2, h / 2]])
    mine = auto.to_plane(centre)[0]
    if np.linalg.norm(turned.to_plane(centre)[0] - mine) < np.linalg.norm(reference.to_plane(centre)[0] - mine):
        reference = turned
    u = cal.camera.uncertainty
    pairs = pair_errors(reference, auto, u.parameters, u.covariance, dims.length, dims.width)
    if pairs is None:
        return None
    return {"name": name, "confidence": cal.confidence, "rating": cal.camera.quality.rating,
            "marking_px": float(np.median(errors(auto, cal.dimensions))), "reference_px": float(np.median(judged)),
            "pairs": pairs}


def summarise(rows: list[dict]) -> dict:
    from backend.vision.offside.uncertainty import CALIBRATION_SCALE, CONFIRMED_SCALE, RANGE_SIGMAS

    out = {}
    groups = {"all": rows, **{r: [q for q in rows if q["rating"] == r] for r in ("good", "usable", "poor")},
              "fits": [q for q in rows if q["marking_px"] <= FITS_PX]}
    for group, members in groups.items():
        per = {}
        scale = CONFIRMED_SCALE if group == "fits" else CALIBRATION_SCALE
        for key in [f"{lo:g}-{hi:g}" for lo, hi in ACROSS_M] + ["height"]:
            e = np.array([[m["pairs"][key]["error_m"], m["pairs"][key]["predicted_m"]] for m in members if key in m["pairs"]])
            if len(e) < 5:
                continue
            known = np.isfinite(e[:, 1])
            ratio = e[known, 0] / e[known, 1]
            # Frames whose camera's errors have no finite effect (a failed
            # calibration) count in the errors and not in the ratios.
            per[key] = {"frames": len(e), "no_prediction": int((~known).sum()), "median_m": float(np.median(e[:, 0])), "p68_m": float(np.quantile(e[:, 0], 0.68)),
                        "p95_m": float(np.quantile(e[:, 0], 0.95)), "predicted_median_m": float(np.median(e[known, 1])),
                        # A Gaussian's |error| / sigma has its 68% and 95% points at 1 and 2.
                        "ratio_p68": float(np.quantile(ratio, 0.683)), "ratio_p95": float(np.quantile(ratio, 0.954)),
                        "within_sigma": float(np.mean(ratio <= scale)),
                        "within_range": float(np.mean(ratio <= RANGE_SIGMAS * scale))}
        out[group] = per
    return out


def _calibration(args: argparse.Namespace) -> int:
    from backend.vision.calibration.semantic_markings.dataset import training_names
    from backend.vision.calibration.semantic_markings.detector import DEFAULT_CHECKPOINT, SemanticMarkingDetector

    from .soccernet_calibration import SoccerNetCalibrationSet

    dataset = SoccerNetCalibrationSet(args.data)
    names = training_names(dataset, "val") if args.split == "val" else dataset.names("test")
    names = list(np.random.default_rng(args.seed).permutation(names)[:args.frames])
    detector = SemanticMarkingDetector(DEFAULT_CHECKPOINT)
    rows, pending = [], []
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for name in names:
            image = dataset.load(name).read_image()
            probs, scale = detector.heatmaps([image])[0]
            pending.append(pool.submit(_frame, (str(dataset.folder), name, probs.astype(np.float16), scale,
                                                detector.settings, detector.checkpoint.name,
                                                detector.geometry.input_size(image.shape[1], image.shape[0]))))
            while len(pending) > 4 * args.workers:
                rows.append(pending.pop(0).result())
        rows += [f.result() for f in pending]
    kept = [r for r in rows if r is not None]
    summary = summarise(kept)
    print(f"{args.split}: {len(names)} frames, {len(kept)} with both cameras and a goal end in view")
    for group, per in summary.items():
        for key, s in per.items():
            what = "per metre up" if key == "height" else f"{key} m apart"
            print(f"  {group:7s} {what:>13s}: {s['frames']:4d} frames, error median {100 * s['median_m']:5.1f} "
                  f"p68 {100 * s['p68_m']:5.1f} p95 {100 * s['p95_m']:6.1f} cm; predicted {100 * s['predicted_median_m']:5.1f}; "
                  f"error/predicted p68 {s['ratio_p68']:.2f} p95 {s['ratio_p95']:.2f}; "
                  f"within the model's sigma {s['within_sigma']:.0%}, 95% range {s['within_range']:.0%}"
                  + (f"; {s['no_prediction']} without a prediction" if s["no_prediction"] else ""))
    if args.report is not None:
        args.report.write_text(json.dumps({"split": args.split, "seed": args.seed, "frames": len(names),
                                           "summary": summary, "rows": kept}, indent=1), encoding="utf-8")
    return 0


def _saved(root: Path):
    from backend.api.incident_store import IncidentStore

    store = IncidentStore(root)
    return store, sorted(d.name for d in root.iterdir() if (d / "calibration.json").exists() and (d / "detections.json").exists())


def _bodies(args: argparse.Namespace) -> int:
    from backend.api.offside import build

    store, ids = _saved(args.root)
    rows = []
    for incident in ids:
        found = {}
        for approach in ("appearance", "geometric", "hybrid"):
            if not (args.root / incident / f"bodies_{approach}.json").exists():
                continue
            status = build(store, incident, approach)
            if status.result is None or status.result.line is None or status.inputs.approach != approach:
                continue
            line = status.result.line.attack_x_m
            people = {o.key: (o.attack_x_m, o.feet_attack_x_m, o.sigma_position_m, o.sigma_pose_m, o.geometry)
                      for o in status.inputs.opponents}
            people |= {a.key: (a.margin_m + line, a.feet_margin_m + line, a.sigma_position_m, a.sigma_pose_m, a.geometry)
                       for a in status.result.attackers}
            found[approach] = {k: v for k, v in people.items() if v[4] == "mesh"}
        for a, b in (("appearance", "geometric"), ("geometric", "hybrid"), ("appearance", "hybrid")):
            for key in sorted(found.get(a, {}).keys() & found.get(b, {}).keys()):
                p, q = found[a][key], found[b][key]
                rows.append({"incident": incident, "key": key, "pair": f"{a}-{b}",
                             "reach_m": (p[0] - p[1]) - (q[0] - q[1]), "place_m": p[0] - q[0],
                             "pose_sigma_m": float(np.hypot(p[3], q[3])),
                             "sigma_m": float(np.sqrt(p[2] ** 2 + p[3] ** 2 + q[2] ** 2 + q[3] ** 2))})
    for pair in dict.fromkeys(r["pair"] for r in rows):
        mine = [r for r in rows if r["pair"] == pair]
        for what, sigma, label in (("reach_m", "pose_sigma_m", "reach from the feet"), ("place_m", "sigma_m", "position")):
            d, s = np.abs([r[what] for r in mine]), np.array([r[sigma] for r in mine])
            print(f"{pair:22s} {label:20s} {len(d):3d} people: differ by p50 {100 * np.median(d):5.1f} p68 "
                  f"{100 * np.quantile(d, 0.683):5.1f} p95 {100 * np.quantile(d, 0.954):6.1f} cm; expected sigma "
                  f"{100 * np.median(s):5.1f} cm; within 1 sigma {np.mean(d <= s):.0%}, 2 sigma {np.mean(d <= 2 * s):.0%}")
    if args.report is not None:
        args.report.write_text(json.dumps(rows, indent=1), encoding="utf-8")
    return 0


def _incidents(args: argparse.Namespace) -> int:
    from backend.api.offside import build

    store, ids = _saved(args.root)
    out = []
    for incident in ids:
        status = build(store, incident)
        if status.result is None or status.result.line is None:
            continue
        line = status.result.line
        print(f"{incident[:8]} {status.inputs.approach or 'no bodies':10s} line {line.goal_distance_m:6.2f} m out, by "
              f"{line.key or ('you' if line.set_by == 'user' else 'the ball')}{'' if line.complete else ' (incomplete)'}")
        for a in status.result.attackers:
            if a.selected or a.classification != "onside_position":
                parts = ", ".join(f"{c.source} {100 * c.sigma_m:.0f}" for c in a.uncertainty.components if c.sigma_m >= 0.005)
                print(f"    {a.key} {100 * a.margin_m:+7.0f} +/- {100 * a.uncertainty.range_m:4.0f} cm at the {a.leading.point.part}: "
                      f"{a.classification.replace('_position', '')} (one sigma, cm: {parts})")
        out.append({"incident": incident, "result": status.result.model_dump(mode="json")})
    if args.report is not None:
        args.report.write_text(json.dumps(out, indent=1), encoding="utf-8")
    return 0


def add_parser(sub) -> None:
    p = sub.add_parser("offside-errors", help="the errors the offside margin's uncertainty is made of")
    kinds = p.add_subparsers(dest="kind", required=True)
    c = kinds.add_parser("calibration", help="two people's relative error along the pitch, against annotated frames")
    c.add_argument("--data", type=Path, default=DATA)
    c.add_argument("--split", choices=("val", "test"), default="val")
    c.add_argument("--frames", type=int, default=200)
    c.add_argument("--seed", type=int, default=0)
    c.add_argument("--workers", type=int, default=6)
    c.add_argument("--report", type=Path)
    c.set_defaults(func=_calibration)
    for kind, func, text in (("bodies", _bodies, "the leading body part by different reconstructions of the same person"),
                             ("incidents", _incidents, "the saved incidents' margins and uncertainties")):
        k = kinds.add_parser(kind, help=text)
        k.add_argument("--root", type=Path, default=Path("data/incidents"))
        k.add_argument("--report", type=Path)
        k.set_defaults(func=func)

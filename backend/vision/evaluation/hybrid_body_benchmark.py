"""Approach C (hybrid) measured where it can be without 3D truth.

**Held-out landmarks** (``holdout``). Each person's usable 2D landmarks
(the default 2D model's, confidence at least 0.5) are split into three
folds at random. For each fold, its landmarks are hidden from everything:
SAM 3D Body's prompts and C's fit. The bodies are then scored on the
hidden landmarks, as a share of the box height:

- the start (approach A's ``contact`` placement of the same estimate);
- C, with its default settings and with each term changed or removed.

The 2D model is not truth (its error is 1-4% of the box height), but it is
the same reference for all, and the hidden landmarks were seen by none of
them. If the fit's corrections were only bending the body onto the
landmarks it was given, the hidden ones would not improve. Also reported,
on all people: the silhouette IoU against the refined mask (evidence the
fit never sees), the distance of the feet from the ground position, the
height, the trunk's lean and how far the fit moved the body.

**Definition offsets** (``offsets``, ``reconstruction.hybrid.offsets``).
The same held-out landmarks, against the start's projection, give each
landmark's systematic vertical offset between the 2D model and the body
model. ``--save`` stores them for the 2D model; the variants marked
``(offsets)`` use them, measured on the other stretches of footage only
(each incident is scored with offsets that no frame near it contributed
to).

It runs on the incidents with a full calibration and ground positions,
one per frame (incidents of the same frame are counted once). Incidents
within ``STRETCH_FRAMES`` of each other in the same video are one
stretch: the same players a second apart.
Their 2D landmarks are the saved ones when current, else the default
model's run in memory (nothing is saved to the incident). SAM 3D Body's
estimates are cached per incident and fold
(``data/reports/body-cache/hybrid/``).

**Hand labels** (``labelled``). C's projected landmarks on the sample
people of incidents with a full calibration, cached as
``body-cache/labelled/hybrid.npz`` for ``body report``, which scores C,
A, B and the 2D models on the same people once enough are labelled. As for
A and B, the labels check C only in the image.
"""

from __future__ import annotations

import json
import pickle
import time
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np

from ..pose.landmarks import INDEX, LANDMARKS
from ..reconstruction.appearance import AppearanceSettings, PersonInput, estimate
from ..reconstruction.hybrid.fit import HybridSettings, Weights
from ..reconstruction.hybrid.frame import from_estimates
from ..reconstruction.hybrid.offsets import load as load_offsets
from ..reconstruction.hybrid.offsets import measure as measure_offsets
from ..reconstruction.mhr import to_canonical
from ..reconstruction.prompts import PromptSettings
from ..reconstruction.scoring import project, silhouette, silhouette_iou

REPO_ROOT = Path(__file__).resolve().parents[3]
CACHE = REPO_ROOT / "data" / "reports" / "body-cache"
FOLDS = 3
#: Incidents of one video this close (frames) are one stretch of footage.
STRETCH_FRAMES = 200
#: Landmarks this confident are references (as the prompts' gate).
REFERENCE_CONFIDENCE = 0.5
PCK = 0.05

#: The variants of C compared: name -> settings. Each names its pose
#: spread, so the names stay true when the defaults change. ``C (offsets),
#: pose 0.1 rad`` is C as the app runs it.
VARIANTS: dict[str, HybridSettings] = {
    "C (offsets), pose 0.1 rad": HybridSettings(pose_sigma_rad=0.1),
    "C, pose 0.1 rad": HybridSettings(pose_sigma_rad=0.1),
    "C, pose 0.05 rad": HybridSettings(pose_sigma_rad=0.05),
    "C, pose 0.2 rad": HybridSettings(pose_sigma_rad=0.2),
    "C, pose 0.4 rad": HybridSettings(pose_sigma_rad=0.4),
    "C, place and size only": HybridSettings(pose_sigma_rad=0.005),
    "C, pose 0.2 rad, no ground position": HybridSettings(pose_sigma_rad=0.2, position_weight=0.0),
    "C, pose 0.2 rad, no ground": HybridSettings(pose_sigma_rad=0.2, weights=Weights(ground=0.0)),
    "C, pose 0.2 rad, no stature": HybridSettings(pose_sigma_rad=0.2, weights=Weights(stature=0.0)),
    "C, pose 0.2 rad, no upright": HybridSettings(pose_sigma_rad=0.2, weights=Weights(upright=0.0)),
    "C (offsets), pose 0.2 rad": HybridSettings(pose_sigma_rad=0.2),
    "C (offsets), pose 0.2 rad, no upright": HybridSettings(pose_sigma_rad=0.2, weights=Weights(upright=0.0)),
}
#: Variants given the definition offsets of the other incidents.
OFFSET_VARIANTS = frozenset(n for n in VARIANTS if "(offsets)" in n)


def _incidents(store) -> list[str]:
    from backend.api import selection as selection_api

    out, frames = [], set()
    for folder in sorted(store.root.iterdir()):
        if not (folder / "calibration.json").exists():
            continue
        try:
            ctx = selection_api._context(store, folder.name)
        except Exception:
            continue
        if isinstance(ctx, str) or ctx.ground is None or ctx.calibration.camera is None:
            continue
        if ctx.detections.frame.pixel_sha256 in frames:
            continue  # the same frame as an incident already taken
        frames.add(ctx.detections.frame.pixel_sha256)
        out.append(folder.name)
    return out


def _stretches(store, incidents: list[str]) -> dict[str, int]:
    """Each incident's stretch of footage: same video, frames within
    ``STRETCH_FRAMES`` of the previous one."""
    keyed = []
    for i in incidents:
        data = json.loads((store.root / i / "incident.json").read_text(encoding="utf-8"))
        keyed.append((data["video"]["video_id"], int(data["timing"]["frame_index"]), i))
    out, group, last = {}, -1, None
    for video, frame, i in sorted(keyed):
        if last is None or last[0] != video or frame - last[1] > STRETCH_FRAMES:
            group += 1
        out[i], last = group, (video, frame)
    return out


def _load_incident(store, incident_id: str, pose_model):
    """The camera, the frame, every scene person's inputs and ground evidence."""
    from backend.api import selection as selection_api
    from backend.api.automatic_calibration import read_frame
    from backend.api.bodies import _appearance_inputs, _ground_evidence
    from backend.api.pose_landmarks import is_current

    from ..calibration.camera_model.models import camera_of
    from ..pose.frame import estimate_frame

    ctx = selection_api._ready(store, incident_id)
    camera = camera_of(ctx.calibration.camera)
    scene = {p.key: p for p in selection_api._status(ctx).selection.people if p.origin == "detection"}
    image = cv2.cvtColor(read_frame(store.frame_path(incident_id)), cv2.COLOR_BGR2RGB)
    try:
        record = store.get_pose_landmarks(incident_id)
        record = record if is_current(record, ctx.detections) else None
    except Exception:
        record = None
    if record is None:
        record = SimpleNamespace(result=estimate_frame(image, ctx.detections.result.detections, pose_model()))
    wanted = set(scene)
    return camera, image, _appearance_inputs(ctx, scene, wanted, record), _ground_evidence(ctx, scene, wanted)


def _folds(people: list[PersonInput], seed: int) -> list[np.ndarray]:
    """Per person, each usable landmark's fold (-1: not a reference)."""
    out = []
    for i, p in enumerate(people):
        fold = np.full(len(LANDMARKS), -1)
        if p.landmarks is not None:
            lm = np.asarray(p.landmarks)
            ok = np.flatnonzero(np.isfinite(lm[:, 0]) & (lm[:, 2] >= REFERENCE_CONFIDENCE)
                                & (np.arange(len(LANDMARKS)) != INDEX["head_top"]))
            rng = np.random.default_rng(seed * 1000 + i)
            fold[rng.permutation(ok)] = np.arange(len(ok)) % FOLDS
        out.append(fold)
    return out


def _hide(p: PersonInput, hidden: np.ndarray) -> PersonInput:
    if p.landmarks is None or not hidden.any():
        return p
    lm = np.asarray(p.landmarks, np.float64).copy()
    lm[hidden] = (np.nan, np.nan, 0.0)
    return replace(p, landmarks=lm)


def _errors(camera, keypoints: np.ndarray, landmarks: np.ndarray, which: np.ndarray, height: float) -> np.ndarray:
    pix = to_canonical(project(camera, keypoints))
    d = np.linalg.norm(pix[which] - landmarks[which, :2], axis=1) / height
    return d[np.isfinite(d)]


def run_holdout(incidents: list[str] | None = None, variants: list[str] | None = None, seed: int = 0,
                prompts: str = "worst", cache: Path = CACHE / "hybrid") -> dict:
    from backend.api.incident_store import IncidentStore

    from ..pose.estimators import DEFAULT_MODEL, load_model
    from ..pose.labels import INCIDENTS
    from ..reconstruction.sam3d import SamBodyEstimator

    store = IncidentStore(INCIDENTS)
    incidents = incidents or _incidents(store)
    names = variants or list(VARIANTS)
    estimator = SamBodyEstimator()
    pose: list = []

    def pose_model():
        if not pose:
            pose.append(load_model(DEFAULT_MODEL))
        return pose[0]

    appearance = AppearanceSettings(prompts=PromptSettings(mode=prompts))
    # The body model's estimates of every incident and fold first: the
    # offsets of each incident come from the others'.
    loaded, estimates = {}, {}
    cache.mkdir(parents=True, exist_ok=True)
    for incident_id in incidents:
        camera, image, people, grounds = _load_incident(store, incident_id, pose_model)
        folds = _folds(people, seed)
        loaded[incident_id] = (camera, image, people, grounds, folds)
        for k in range(FOLDS):
            path = cache / f"{incident_id}-{prompts}-s{seed}-f{k}.pkl"
            if path.exists():
                est = pickle.loads(path.read_bytes())
            else:
                inputs = [_hide(p, f == k) for p, f in zip(people, folds)]
                est = estimate(image, camera, inputs, estimator, appearance)
                path.write_bytes(pickle.dumps(est))
            estimates[(incident_id, k)] = est
    samples = {i: offset_samples(loaded[i][0], loaded[i][2], loaded[i][4], [estimates[(i, k)] for k in range(FOLDS)])
               for i in incidents}
    rows = {name: {"hidden": [], "iou": [], "offset": [], "stature": [], "trunk": [], "moved": [], "along": [],
                   "seen": [], "fit_s": 0.0, "people": 0, "per": {}} for name in ["A (start)", *names]}
    stretch = _stretches(store, incidents)
    for incident_id in incidents:
        camera, image, people, grounds, folds = loaded[incident_id]
        others = {n: [v for i in incidents if stretch[i] != stretch[incident_id] for v in samples[i].get(n, [])]
                  for n in LANDMARKS}
        loo = load_offsets_from(measure_offsets(others))
        print(f"  {incident_id}: {len(people)} people", flush=True)
        for k in range(FOLDS):
            hidden = [f == k for f in folds]
            seen = [(f >= 0) & (f != k) for f in folds]
            est = estimates[(incident_id, k)]
            index = {p.key: i for i, p in enumerate(people)}
            for name in names:
                settings = replace(VARIANTS[name], uncertainty=False)
                if name in OFFSET_VARIANTS:
                    settings = replace(settings, landmark_offsets=tuple(loo))
                res = from_estimates(image.shape[:2], camera, est, estimator, grounds, settings, appearance)
                rows[name]["fit_s"] += res.bodies.fit_elapsed_s
                for j, (p, f, rec) in enumerate(zip(est.people, res.fits, res.bodies.people)):
                    i = index[p.key]
                    lm, h = people[i].landmarks, p.box[3] - p.box[1]
                    if lm is None:
                        continue
                    lm = np.asarray(lm)
                    for label, kp, r in (("A (start)", f.start_keypoints, None), (name, f.keypoints, rec)):
                        if label == "A (start)" and name != names[0]:
                            continue  # the start is the same estimate for every variant
                        row = rows[label]
                        errs = _errors(camera, kp, lm, hidden[i], h)
                        row["hidden"] += list(errs)
                        if len(errs):
                            row["per"][(incident_id, p.key, k)] = float(errs.mean())
                        row["seen"] += list(_errors(camera, kp, lm, seen[i], h))
                        row["people"] += 1
                        if r is None:
                            row["iou"].append(rec.start.silhouette_iou)
                            row["offset"].append(rec.start.ground_offset_m)
                            row["stature"].append(rec.start.stature_m)
                            row["trunk"].append(rec.start.trunk_lean_deg)
                        else:
                            row["iou"].append(r.silhouette_iou)
                            row["offset"].append(r.placement.ground_offset_m)
                            row["stature"].append(r.placement.stature_m)
                            row["trunk"].append(r.placement.trunk_lean_deg)
                            row["moved"].append(r.correction.moved_m)
                            row["along"].append(r.correction.along_ray_m)
            print(f"    fold {k} done", flush=True)
    base = rows["A (start)"]["per"]
    return {"incidents": incidents, "stretches": stretch, "folds": FOLDS, "seed": seed, "prompts": prompts,
            "variants": {name: _summary(row) | {"paired": _paired(row["per"], base, seed)}
                         for name, row in rows.items()}}


def _paired(per: dict, base: dict, seed: int, draws: int = 2000) -> dict | None:
    """The mean, over people, of each person's mean hidden-landmark error
    minus the start's (box heights; negative: better than A), with a 95%
    interval from resampling people (their folds together)."""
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
    return {"people": len(d), "mean": round(float(d.mean()), 5), "low": round(float(lo), 5), "high": round(float(hi), 5),
            "better_share": round(float((d < 0).mean()), 3)}


def offset_samples(camera, people: list[PersonInput], folds: list[np.ndarray], estimates) -> dict[str, list[float]]:
    """Per landmark, the vertical offsets (2D model minus the start's
    projection, box heights) where the body model did not see it: each
    fold's hidden landmarks against that fold's estimate."""
    from ..reconstruction.placement import CameraFrameBody, place

    full = {p.key: (np.asarray(p.landmarks), f) for p, f in zip(people, folds) if p.landmarks is not None}
    out: dict[str, list[float]] = {}
    for k, est in enumerate(estimates):
        for p, e in zip(est.people, est.estimates):
            if p.key not in full:
                continue
            lm, fold = full[p.key]
            placed = place(camera, CameraFrameBody(e.vertices, e.keypoints, e.rest_height_m), "contact", p.anchor)
            proj = to_canonical(project(camera, placed.keypoints))
            h = p.box[3] - p.box[1]
            for j in np.flatnonzero(fold == k):
                d = (lm[j, 1] - proj[j, 1]) / h
                if np.isfinite(d):
                    out.setdefault(LANDMARKS[j], []).append(float(d))
    return out


def load_offsets_from(measured: dict[str, dict]) -> np.ndarray:
    out = np.zeros(len(LANDMARKS))
    for name, v in measured.items():
        out[INDEX[name]] = v["dv"]
    return out


def run_offsets(incidents: list[str] | None = None, seed: int = 0, prompts: str = "worst",
                model: str = "rtmpose-l-halpe26", save: bool = False, cache: Path = CACHE / "hybrid") -> dict:
    """The definition offsets of every usable incident's held-out folds
    (``holdout`` must have cached them), per incident and pooled."""
    from backend.api.incident_store import IncidentStore

    from ..pose.estimators import load_model
    from ..pose.labels import INCIDENTS
    from ..reconstruction.hybrid.offsets import save as save_offsets

    store = IncidentStore(INCIDENTS)
    incidents = incidents or _incidents(store)
    pose: list = []

    def pose_model():
        if not pose:
            pose.append(load_model(model))
        return pose[0]

    per, pooled = {}, {}
    for incident_id in incidents:
        paths = [cache / f"{incident_id}-{prompts}-s{seed}-f{k}.pkl" for k in range(FOLDS)]
        if not all(p.exists() for p in paths):
            continue
        camera, _, people, _ = _load_incident(store, incident_id, pose_model)
        samples = offset_samples(camera, people, _folds(people, seed), [pickle.loads(p.read_bytes()) for p in paths])
        per[incident_id] = {n: round(float(np.median(v)), 5) for n, v in samples.items() if len(v) >= 5}
        for n, v in samples.items():
            pooled.setdefault(n, []).extend(v)
    measured = measure_offsets(pooled)
    result = {"model": model, "incidents": list(per), "offsets": measured, "per_incident": per}
    if save:
        source = {"incidents": list(per), "prompts": prompts, "seed": seed, "folds": FOLDS,
                  "measure": "held-out landmarks against SAM 3D Body placed by contact (evaluation hybrid-bodies)"}
        result["saved"] = str(save_offsets(model, measured, source))
    return result


def _med(values) -> float | None:
    v = np.array([x for x in values if x is not None], np.float64)
    return None if len(v) == 0 else round(float(np.median(v)), 4)


def _summary(row: dict) -> dict:
    hidden = np.array(row["hidden"])
    seen = np.array(row["seen"])
    trunk = [x for x in row["trunk"] if x is not None]
    return {
        "people_folds": row["people"],
        "hidden_landmarks": len(hidden),
        "hidden_median": _med(hidden), "hidden_mean": None if not len(hidden) else round(float(hidden.mean()), 4),
        "hidden_pck5": None if not len(hidden) else round(float((hidden <= PCK).mean()), 4),
        "seen_median": _med(seen),
        "silhouette_iou": _med(row["iou"]),
        "ground_offset_m": _med(row["offset"]),
        "stature_m": _med(row["stature"]),
        "stature_iqr_m": (None if not row["stature"] else
                          [round(float(q), 3) for q in np.percentile([s for s in row["stature"] if s], [25, 75])]),
        "trunk_lean_deg": _med(trunk),
        "trunk_lean_over_20": None if not trunk else round(float(np.mean(np.array(trunk) > 20)), 3),
        "moved_m": _med(row["moved"]), "along_ray_m": _med(row["along"]),
        "fit_s": round(row["fit_s"], 1),
    }


def print_holdout(result: dict) -> None:
    print(f"{len(result['incidents'])} incidents, {result['folds']} folds, prompts {result['prompts']}; errors are "
          "shares of the box height against the 2D model's held-out landmarks.")
    print(f"  {'':<26} {'hidden med':>10} {'mean':>6} {'pck5':>6} {'vs A (95%)':>22} {'seen med':>9} {'IoU':>6} "
          f"{'ground m':>8} {'height':>6} {'trunk':>6} {'>20°':>5} {'moved':>6} {'ray':>6}")
    for name, v in result["variants"].items():
        def f(x, d=3):
            return "—" if x is None else f"{x:.{d}f}"
        pr = v.get("paired")
        vs = "—" if not pr or name.startswith("A ") else f"{pr['mean']:+.4f} [{pr['low']:+.4f}, {pr['high']:+.4f}]"
        print(f"  {name:<26} {f(v['hidden_median'], 4):>10} {f(v['hidden_mean'], 3):>6} {f(v['hidden_pck5'], 3):>6} "
              f"{vs:>22} {f(v['seen_median'], 4):>9} {f(v['silhouette_iou']):>6} {f(v['ground_offset_m'], 2):>8} "
              f"{f(v['stature_m'], 2):>6} {f(v['trunk_lean_deg'], 1):>6} {f(v['trunk_lean_over_20'], 2):>5} "
              f"{f(v['moved_m'], 2):>6} {f(v['along_ray_m'], 2):>6}")


def run_labelled(landmarks: str = "rtmpose-l-halpe26", prompts: str = "worst", cache: Path = CACHE,
                 offsets: bool = True) -> Path:
    """C on every sample person in an incident with a full calibration;
    their projected landmarks cached (NaN where C was not run). With
    ``offsets``, the 2D model's definition offsets when measured (as the
    app runs it: ``hybrid.npz``); without, the landmarks as given
    (``hybrid-as-given.npz``)."""
    from backend.api.body_windows import ground_evidence

    from ..ground_positions.models import FrameGroundPositions
    from ..pose.labels import INCIDENTS, load_sample
    from ..reconstruction.inputs import refine_masks
    from ..reconstruction.sam3d import SamBodyEstimator
    from .body_benchmark import MATCH_IOU, _frame_inputs, _mask
    from .pose_benchmark import CACHE as POSE_CACHE
    from ..detection.masks import iou

    sample = load_sample()
    if sample is None:
        raise FileNotFoundError("no pose-label sample yet: open the Pose labels view, or run `pose sample`")
    z = np.load(POSE_CACHE / "labelled" / f"{landmarks}.npz")
    pred = dict(zip([str(i) for i in z["ids"]], z["pred"]))
    estimator = SamBodyEstimator()
    appearance = AppearanceSettings(prompts=PromptSettings(mode=prompts))
    measured = load_offsets(landmarks) if offsets else None
    # As the app runs it: the 2D model's definition offsets when measured.
    settings = HybridSettings(uncertainty=False,
                              landmark_offsets=None if measured is None else tuple(float(v) for v in measured))
    out = np.full((len(sample.tasks), len(LANDMARKS), 3), np.nan)
    by_incident: dict[str, list[int]] = {}
    for i, t in enumerate(sample.tasks):
        by_incident.setdefault(t.incident_id, []).append(i)
    seconds, fitted = 0.0, 0
    for incident_id, rows in by_incident.items():
        folder = INCIDENTS / incident_id
        camera, detected = _frame_inputs(folder)
        if camera is None:
            continue
        ground = {}
        gp = folder / "ground_positions.json"
        if gp.exists():
            result = FrameGroundPositions.model_validate(json.loads(gp.read_text(encoding="utf-8"))["result"])
            ground = {g.id: g for g in result.positions}
        image = cv2.imread(str(folder / "frame.png"))[..., ::-1].copy()
        boxes = np.array([b for b, _ in detected], np.float64).reshape(-1, 4)
        refined = refine_masks(boxes, [_mask(m) for _, m in detected]) if len(boxes) else []
        people, grounds = [], {}
        for i in rows:
            t = sample.tasks[i]
            mask = None
            if len(boxes):
                overlap = iou(np.array([t.box]), boxes)[0]
                j = int(np.argmax(overlap))
                mask = refined[j] if overlap[j] >= MATCH_IOU else None
            people.append(PersonInput(key=t.id, class_name=t.class_name, box=tuple(t.box), mask=mask,
                                      landmarks=pred[t.id]))
            grounds[t.id] = ground_evidence(ground.get(t.detection_id))
        start = time.perf_counter()
        # The masks are refined already; refining again only removes nearer people's pixels once more.
        est = estimate(image, camera, people, estimator, replace(appearance, use_mask=True))
        res = from_estimates(image.shape[:2], camera, est, estimator, grounds, settings, appearance)
        seconds += time.perf_counter() - start
        index = {sample.tasks[i].id: i for i in rows}
        for p, f in zip(est.people, res.fits):
            i = index[p.key]
            out[i, :, :2] = to_canonical(project(camera, f.keypoints))
            out[i, :, 2] = 1.0
            fitted += 1
        print(f"  {incident_id}: {len(rows)} people", flush=True)
    path = cache / "labelled" / ("hybrid.npz" if offsets else "hybrid-as-given.npz")
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, pred=out, ids=np.array([t.id for t in sample.tasks]), seconds=seconds,
                        landmarks=landmarks, fitted=fitted, offsets=measured is not None)
    print(f"  fitted {fitted} of {len(sample.tasks)} people")
    return path


def main(args) -> int:
    if args.action == "holdout":
        variants = None if args.variants == "all" else [v.strip() for v in args.variants.split(";")]
        incidents = None if not args.incidents else args.incidents.split(",")
        result = run_holdout(incidents, variants, args.seed, args.prompts)
        print_holdout(result)
        if args.report:
            Path(args.report).parent.mkdir(parents=True, exist_ok=True)
            Path(args.report).write_text(json.dumps(result, indent=2), encoding="utf-8")
    elif args.action == "labelled":
        for mode in args.offsets.split(","):
            print(f"  wrote {run_labelled(args.landmarks, args.prompts, offsets=mode == 'measured')}")
    elif args.action == "offsets":
        incidents = None if not args.incidents else args.incidents.split(",")
        result = run_offsets(incidents, args.seed, args.prompts, args.landmarks, args.save)
        names = [n for n in LANDMARKS if n in result["offsets"]]
        print(f"{len(result['incidents'])} incidents; vertical offset (2D model minus body model, box heights; "
              "down positive), pooled and per incident:")
        for n in names:
            per = " ".join(f"{result['per_incident'][i].get(n, float('nan')):+.4f}" for i in result["incidents"])
            print(f"  {n:<16} {result['offsets'][n]['dv']:+.4f} (n={result['offsets'][n]['n']})   {per}")
        if args.save:
            print(f"  saved {result['saved']}")
        if args.report:
            Path(args.report).parent.mkdir(parents=True, exist_ok=True)
            Path(args.report).write_text(json.dumps(result, indent=2), encoding="utf-8")
    elif args.action == "report":
        print_holdout(json.loads(Path(args.report).read_text(encoding="utf-8")))
    return 0


def add_parser(sub) -> None:
    p = sub.add_parser("hybrid-bodies", help="Approach C (hybrid 3D bodies): held-out landmarks, hand-label cache.")
    p.add_argument("action", choices=("holdout", "offsets", "labelled", "report"))
    p.add_argument("--offsets", default="measured,none", help="labelled: definition offsets to run (measured, none).")
    p.add_argument("--save", action="store_true", help="offsets: store them for the 2D model (--landmarks).")
    p.add_argument("--variants", default="all", help="Semicolon-separated variant names (see VARIANTS), or all.")
    p.add_argument("--incidents", default="", help="Comma-separated incident IDs (default: every usable one).")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--prompts", default="worst", choices=("none", "worst", "all"))
    p.add_argument("--landmarks", default="rtmpose-l-halpe26")
    p.add_argument("--report", help="Write (holdout) or read (report) the JSON report.")
    p.set_defaults(func=main)


__all__ = ["VARIANTS", "run_holdout", "run_labelled", "print_holdout", "silhouette", "silhouette_iou"]

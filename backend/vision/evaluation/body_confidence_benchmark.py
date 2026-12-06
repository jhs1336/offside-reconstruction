"""Does the body part confidence (``reconstruction.confidence``) know where
the reconstruction is wrong? Scored on the hand-labelled incident players.

For each person of the pose-label sample, approach A (SAM 3D Body, prompts
``worst`` from RTMPose-l's cached landmarks, as ``body labelled`` runs it)
is estimated, and each of its canonical landmarks gets the evidence the app
gives it: the 2D model's confidence, the body's projection from the 2D
landmark, and the visibility (outside the frame; behind the mask of a
detected person whose feet are lower in the frame; behind the body's own
capsules, seen from the camera). The confidence is made from it exactly as
in the app. Approach A is the one scored because it is the start of C
and its keypoints are the ones the labels were compared with first; the
visibility rules are the same for every approach.

Against the labels (``pose.labels``, done people only):

- **ranking:** AUROC of the confidence for the projected landmark being
  within 10% (and 5%) of the box height of the hand label: 0.5 is
  chance, 1 a perfect ranking. With a people bootstrap interval. The
  factors alone and in part (``VARIANTS``) are scored too, to see which
  carry the signal;
- **levels:** for high, medium and low, how many landmarks and how often
  they are within 10% (and the median error): a useful level is right
  more often the higher it is;
- **hidden:** the labeller marks each point visible or hidden (behind the
  body or another player). AUROC of ``1 - confidence`` for "hidden", and
  for each visibility the app gives, the share the labeller called hidden;
- **people:** Spearman correlation between a person's mean landmark
  confidence and their median error.

The labels are still being made (and are imprecise: treat differences
inside the intervals as ties). Below ``--min-people`` done, the report
only counts them; the cached run is kept and scored when there are enough.

Commands (``python -m backend.vision.evaluation body-confidence ...``):
``labelled`` runs the body model and caches the evidence
(``data/reports/body-cache/confidence/``); ``report`` scores the cache.
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import cv2
import numpy as np

from ..calibration.hybrid_calibration.lens import distort
from ..detection.masks import iou
from ..pose.landmarks import INDEX, LANDMARKS
from ..reconstruction.appearance import AppearanceSettings, PersonInput, model_requests
from ..reconstruction.confidence import ConfidenceSettings, LandmarkEvidence, Occluder, factors, level, visibility
from ..reconstruction.inputs import PinholeFrame, pinhole_frame, refine_masks
from ..reconstruction.mhr import to_canonical
from ..reconstruction.prompts import PromptSettings
from ..reconstruction.sam3d import DEFAULT_VARIANT, SamBodyEstimator
from .body_benchmark import CACHE as BODY_CACHE
from .body_benchmark import DEFAULT_LANDMARKS, MATCH_IOU, MIN_PEOPLE, _frame_inputs, _mask
from .pose_benchmark import CACHE as POSE_CACHE
from .pose_benchmark import _auc

CACHE = BODY_CACHE / "confidence"
VISIBILITIES = ("visible", "self_occluded", "occluded", "outside")
#: Which factors each scored variant multiplies.
VARIANTS: dict[str, tuple[str, ...]] = {
    "confidence (all factors)": ("detector", "agreement", "visibility"),
    "detector only": ("detector",),
    "detector x visibility": ("detector", "visibility"),
    "detector x agreement": ("detector", "agreement"),
    "visibility only": ("visibility",),
}
BOOTSTRAP = 1000


def run_labelled(variant: str = DEFAULT_VARIANT, landmarks: str = DEFAULT_LANDMARKS, cache: Path = CACHE) -> Path:
    """Approach A on every sample person, with the confidence evidence of
    its landmarks (see the module docstring)."""
    from ..pose.labels import INCIDENTS, load_sample

    sample = load_sample()
    if sample is None:
        raise FileNotFoundError("no pose-label sample yet: open the Pose labels view, or run `pose sample`")
    lm_path = POSE_CACHE / "labelled" / f"{landmarks}.npz"
    if not lm_path.exists():
        raise FileNotFoundError(f"no cached 2D landmarks {lm_path}: run `pose labelled --models {landmarks}` first")
    z = np.load(lm_path)
    lm_pred = dict(zip([str(i) for i in z["ids"]], z["pred"]))
    estimator = SamBodyEstimator(variant)
    settings = AppearanceSettings(prompts=PromptSettings(mode="worst"))
    n, L = len(sample.tasks), len(LANDMARKS)
    pred = np.full((n, L, 2), np.nan)
    detector = np.zeros((n, L))
    error = np.full((n, L), np.nan)
    vis = np.zeros((n, L), np.int8)
    by_incident: dict[str, list[int]] = {}
    for i, t in enumerate(sample.tasks):
        by_incident.setdefault(t.incident_id, []).append(i)
    seconds = 0.0
    for incident_id, rows in by_incident.items():
        folder = INCIDENTS / incident_id
        image = cv2.imread(str(folder / "frame.png"))[..., ::-1].copy()
        h, w = image.shape[:2]
        camera, detected = _frame_inputs(folder)
        frame = pinhole_frame(image, camera) if camera is not None else PinholeFrame(image, None, None)
        k = camera.intrinsic_matrix if camera is not None else np.array(
            [[np.hypot(w, h), 0, w / 2], [0, np.hypot(w, h), h / 2], [0, 0, 1]])
        boxes = np.array([b for b, _ in detected], np.float64).reshape(-1, 4)
        masks = [_mask(m) for _, m in detected]
        refined = refine_masks(boxes, masks) if len(boxes) else []
        people, matched = [], []
        for i in rows:
            t = sample.tasks[i]
            j = None
            if len(boxes):
                overlap = iou(np.array([t.box]), boxes)[0]
                j = int(np.argmax(overlap)) if overlap.max() >= MATCH_IOU else None
            matched.append(j)
            people.append(PersonInput(key=t.id, class_name=t.class_name, box=tuple(t.box),
                                      mask=refined[j] if j is not None else None, landmarks=lm_pred[t.id]))
        requests = model_requests(frame, people, [p.mask for p in people], settings)
        start = time.perf_counter()
        estimates = estimator.estimate(frame.image, k, requests, settings.prompts)
        seconds += time.perf_counter() - start
        for i, j, p, est in zip(rows, matched, people, estimates):
            pts = est.keypoints_2d
            if camera is not None and abs(camera.lens_k) > 0:
                pts = distort(pts, camera.lens_k, camera.width, camera.height)
            image26 = to_canonical(pts)
            camera26 = to_canonical(est.keypoints)
            box = sample.tasks[i].box
            height = box[3] - box[1]
            lm = np.asarray(p.landmarks, np.float64)
            pred[i] = image26
            detector[i] = np.nan_to_num(lm[:, 2], nan=0.0)
            ok = np.isfinite(lm[:, 0]) & (lm[:, 2] >= settings.prompts.min_confidence) & np.isfinite(image26[:, 0])
            error[i, ok] = np.linalg.norm(image26[ok] - lm[ok, :2], axis=1) / height
            # Masks of the detected people nearer the camera (lower feet), not the person's own.
            occluders = [Occluder(key=str(q), mask=masks[q]) for q in range(len(boxes))
                         if q != j and masks[q] is not None and boxes[q, 3] > box[3]]
            v, _ = visibility(image26, camera26, camera26, np.zeros(3), (h, w), occluders, est.rest_height_m)
            vis[i] = [VISIBILITIES.index(x) for x in v]
        print(f"  {incident_id}: {len(rows)} people", flush=True)
    path = cache / f"{variant}-worst.npz"
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, pred=pred, detector=detector, error=error, visibility=vis,
                        ids=np.array([t.id for t in sample.tasks]), seconds=seconds, landmarks=landmarks)
    return path


def _confidence(z, rows: np.ndarray, use: tuple[str, ...], settings: ConfidenceSettings) -> np.ndarray:
    out = np.zeros((len(rows), len(LANDMARKS)))
    for r, i in enumerate(rows):
        ev = LandmarkEvidence(present=np.isfinite(z["pred"][i, :, 0]), detector=z["detector"][i],
                              error_fraction=z["error"][i],
                              visibility=[VISIBILITIES[v] for v in z["visibility"][i]], occluder=[None] * len(LANDMARKS))
        f = factors(ev, settings)
        out[r] = np.prod([f[k] for k in use], axis=0)
    return out


def _bootstrap_auc(score: np.ndarray, good: np.ndarray, person: np.ndarray, seed: int = 0) -> list[float]:
    rng = np.random.default_rng(seed)
    people = np.unique(person)
    rows = [np.flatnonzero(person == p) for p in people]
    values = []
    for _ in range(BOOTSTRAP):
        take = np.concatenate([rows[k] for k in rng.integers(0, len(people), len(people))])
        a = _auc(score[take], good[take])
        if np.isfinite(a):
            values.append(a)
    return [round(float(np.percentile(values, q)), 3) for q in (2.5, 97.5)] if values else [float("nan")] * 2


def _paired_auc_gain(a: np.ndarray, b: np.ndarray, good: np.ndarray, person: np.ndarray, seed: int = 0) -> dict:
    """AUROC of ``a`` minus that of ``b`` on the same landmarks, with a
    people-bootstrap interval of the difference."""
    rng = np.random.default_rng(seed)
    people = np.unique(person)
    rows = [np.flatnonzero(person == p) for p in people]
    values = []
    for _ in range(BOOTSTRAP):
        take = np.concatenate([rows[k] for k in rng.integers(0, len(people), len(people))])
        d = _auc(a[take], good[take]) - _auc(b[take], good[take])
        if np.isfinite(d):
            values.append(d)
    return {"gain": round(_auc(a, good) - _auc(b, good), 3),
            "ci": [round(float(np.percentile(values, q)), 3) for q in (2.5, 97.5)] if values else None}


def _spearman(a: np.ndarray, b: np.ndarray) -> float:
    ra, rb = np.argsort(np.argsort(a)), np.argsort(np.argsort(b))
    return float(np.corrcoef(ra, rb)[0, 1])


def report(min_people: int = MIN_PEOPLE, cache: Path = CACHE, variant: str = DEFAULT_VARIANT) -> dict:
    from ..pose.labels import LABELLED, all_labels, load_sample, truth_array

    sample = load_sample()
    labels = all_labels()
    tasks, truth = truth_array(sample, labels, LANDMARKS) if sample is not None else ([], np.zeros((0, 0, 4)))
    result: dict = {"people_done": len(tasks), "min_people": min_people}
    path = cache / f"{variant}-worst.npz"
    if len(tasks) < min_people or not path.exists():
        result["cached"] = path.exists()
        return result
    z = np.load(path)
    row = {str(t): i for i, t in enumerate(z["ids"])}
    rows = np.array([row[t.id] for t in tasks])
    heights = np.array([t.box[3] - t.box[1] for t in tasks], np.float64)
    pred = z["pred"][rows]
    err = np.linalg.norm(pred - truth[..., :2], axis=2) / heights[:, None]
    scored = np.zeros_like(err, bool)
    scored[:, [INDEX[n] for n in LABELLED]] = True
    scored &= (truth[..., 2] > 0) & np.isfinite(err)
    person = np.broadcast_to(np.arange(len(tasks))[:, None], err.shape)[scored]
    e = err[scored]
    hidden = truth[..., 3][scored] == 0
    settings = ConfidenceSettings()
    out_variants = {}
    for name, use in VARIANTS.items():
        conf = _confidence(z, rows, use, settings)[scored]
        entry = {}
        for tol in (0.10, 0.05):
            good = e <= tol
            entry[f"auc{int(tol * 100)}"] = round(_auc(conf, good), 3)
            entry[f"auc{int(tol * 100)}_ci"] = _bootstrap_auc(conf, good, person)
        entry["auc_hidden"] = round(_auc(-conf, hidden), 3)
        entry["auc_hidden_ci"] = _bootstrap_auc(-conf, hidden, person)
        out_variants[name] = entry
    conf = _confidence(z, rows, VARIANTS["confidence (all factors)"], settings)
    c = conf[scored]
    d = _confidence(z, rows, VARIANTS["detector only"], settings)[scored]
    result["gain_over_detector"] = {"within10": _paired_auc_gain(c, d, e <= 0.10, person),
                                    "within5": _paired_auc_gain(c, d, e <= 0.05, person),
                                    "hidden": _paired_auc_gain(-c, -d, hidden, person)}
    levels = {}
    for lvl in ("high", "medium", "low"):
        m = np.array([level(x, settings) == lvl for x in c])
        levels[lvl] = {"landmarks": int(m.sum()),
                       "within10": None if not m.any() else round(float((e[m] <= 0.10).mean()), 3),
                       "within5": None if not m.any() else round(float((e[m] <= 0.05).mean()), 3),
                       "median_error": None if not m.any() else round(float(np.median(e[m])), 4),
                       "labelled_hidden": None if not m.any() else round(float(hidden[m].mean()), 3)}
    vis = z["visibility"][rows][scored]
    by_vis = {}
    for k, name in enumerate(VISIBILITIES):
        m = vis == k
        by_vis[name] = {"landmarks": int(m.sum()),
                        "labelled_hidden": None if not m.any() else round(float(hidden[m].mean()), 3),
                        "within10": None if not m.any() else round(float((e[m] <= 0.10).mean()), 3)}
    mean_conf = np.array([np.nanmean(np.where(scored[p], conf[p], np.nan)) for p in range(len(tasks))])
    med_err = np.array([np.nanmedian(np.where(scored[p], err[p], np.nan)) for p in range(len(tasks))])
    ok = np.isfinite(mean_conf) & np.isfinite(med_err)
    crowded = np.array([t.crowded for t in tasks])
    result.update({
        "landmarks": int(scored.sum()), "hidden_share": round(float(hidden.mean()), 3),
        "within10": round(float((e <= 0.10).mean()), 3), "variants": out_variants, "levels": levels,
        "visibility": by_vis,
        "people": {"spearman_mean_confidence_vs_median_error": round(_spearman(mean_conf[ok], med_err[ok]), 3),
                   "count": int(ok.sum()),
                   "mean_confidence_crowded": round(float(np.nanmean(mean_conf[crowded])), 3) if crowded.any() else None,
                   "mean_confidence_clear": round(float(np.nanmean(mean_conf[~crowded])), 3) if (~crowded).any() else None},
    })
    return result


def print_report(result: dict) -> None:
    done, need = result["people_done"], result["min_people"]
    if "variants" not in result:
        cached = "cached" if result.get("cached") else "not cached yet (run `body-confidence labelled`)"
        print(f"{done} people labelled done; scores wait for {need} (--min-people). The run is {cached}.")
        return
    print(f"{done} people labelled done, {result['landmarks']} landmarks scored ({100 * result['hidden_share']:.0f}% "
          f"labelled hidden); {100 * result['within10']:.0f}% of approach A's within 10% of the height.")
    print("\nAUROC (people-bootstrap 95% interval): within 10% / within 5% / labelled hidden")
    for name, v in result["variants"].items():
        print(f"  {name:<26} {v['auc10']:.3f} {v['auc10_ci']}  {v['auc5']:.3f} {v['auc5_ci']}  "
              f"{v['auc_hidden']:.3f} {v['auc_hidden_ci']}")
    g = result["gain_over_detector"]
    print("  all factors minus detector only (paired): " + ", ".join(
        f"{k} {v['gain']:+.3f} {v['ci']}" for k, v in g.items()))
    print("\nLevels: landmarks, within 10% / 5%, median error, labelled hidden")
    for name, v in result["levels"].items():
        if v["landmarks"]:
            print(f"  {name:<7} {v['landmarks']:4d}  {v['within10']:.2f} / {v['within5']:.2f}  {v['median_error']:.3f}  "
                  f"{v['labelled_hidden']:.2f}")
    print("\nVisibility given: landmarks, labelled hidden, within 10%")
    for name, v in result["visibility"].items():
        if v["landmarks"]:
            print(f"  {name:<14} {v['landmarks']:4d}  {v['labelled_hidden']:.2f}  {v['within10']:.2f}")
    p = result["people"]
    print(f"\nPeople ({p['count']}): Spearman(mean confidence, median error) {p['spearman_mean_confidence_vs_median_error']:+.3f}; "
          f"mean confidence crowded {p['mean_confidence_crowded']}, clear {p['mean_confidence_clear']}")


def main(args) -> int:
    if args.action == "labelled":
        print(f"labelled: {args.model}, prompts worst, 2D {args.landmarks}", flush=True)
        print(f"  wrote {run_labelled(args.model, args.landmarks)}")
    result = report(args.min_people, variant=args.model)
    print_report(result)
    if args.report:
        Path(args.report).parent.mkdir(parents=True, exist_ok=True)
        Path(args.report).write_text(json.dumps(result, indent=2), encoding="utf-8")
    return 0


def add_parser(sub) -> None:
    p = sub.add_parser("body-confidence", help="Does the body part confidence rank the 3D bodies' errors against the "
                       "hand-labelled players, and find the parts the labeller marked hidden?")
    p.add_argument("action", choices=("labelled", "report"))
    p.add_argument("--model", default=DEFAULT_VARIANT)
    p.add_argument("--landmarks", default=DEFAULT_LANDMARKS)
    p.add_argument("--min-people", type=int, default=MIN_PEOPLE)
    p.add_argument("--report", help="Write the scores as JSON.")
    p.set_defaults(func=main)

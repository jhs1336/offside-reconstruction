"""3D body reconstructions scored against the hand-labelled incident players.

There is no 3D truth of broadcast footballers here, so a reconstruction is
scored where it can be: projected back into the frame, against the
people labelled by hand in the **Pose labels** view (``pose.labels``),
exactly as the 2D pose models are (``pose_benchmark.labelled_scores``,
within 5% and 10% of the box height; visible, hidden and crowded
landmarks apart). The question for approach A is whether a realistic body
costs accuracy in the image, and whether its prior places hidden limbs
better than the 2D models guess them.

**Approach A** (``appearance``) is scored by its own projection of its
keypoints. With ``contact`` placement this is exactly where the placed
body projects (scaling along the camera's rays moves no pixel), so
the score holds for the scene. Frames with a full calibration use its
intrinsics and lens; the others use the model's default field of view
(their placement could not be checked anyway). ``anchored`` placement
moves the body off its rays and is not scored here.

Prompts come from a 2D model's cached predictions on the same people
(``pose labelled``, default RTMPose-l), never from the labels.

**Approach B** (``geometric``) is cached by ``geometric labelled``
(``geometric_benchmark``): its fitted skeleton projected into the frame.
It only fits people of incidents with a full calibration, so the report
scores it, the 2D models and approach A again on just those people.

**Approach C** (``hybrid``) is cached by ``hybrid-bodies labelled``
(``hybrid_body_benchmark``): its fitted body projected into the frame. Like
B, it needs a full calibration, and is scored the same way on the people
it covers.

Commands (``python -m backend.vision.evaluation body ...``):

- ``labelled``: runs the body model on all the sample's people (labelled
  yet or not), once per prompt mode, and caches the projected keypoints
  (``data/reports/body-cache/labelled``);
- ``report``: scores the cached runs and the cached 2D models side by side
  on the people labelled ``done`` so far. Until ``--min-people`` are done
  it only counts them: a handful of people would rank nothing.
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import cv2
import numpy as np

from ..calibration.camera_model.models import camera_of
from ..calibration.hybrid_calibration.lens import distort
from ..detection.masks import decode, iou
from ..pose.landmarks import LANDMARKS
from ..reconstruction.appearance import AppearanceSettings, PersonInput, model_requests
from ..reconstruction.inputs import PinholeFrame, pinhole_frame, refine_masks
from ..reconstruction.mhr import to_canonical
from ..reconstruction.prompts import PROMPT_MODES, PromptSettings
from ..reconstruction.sam3d import DEFAULT_VARIANT, VARIANTS, SamBodyEstimator
from .pose_benchmark import CACHE as POSE_CACHE
from .pose_benchmark import labelled_scores

REPO_ROOT = Path(__file__).resolve().parents[3]
CACHE = REPO_ROOT / "data" / "reports" / "body-cache"
DEFAULT_LANDMARKS = "rtmpose-l-halpe26"
#: Fewer people labelled ``done`` than this: report counts, not scores.
MIN_PEOPLE = 30
MATCH_IOU = 0.5
#: Cached runs that cover only the people of calibrated incidents (B, C,
#: and the temporal methods: incidents with tracks and a camera track).
_COVERED = ("geometric", "hybrid", "temporal")


def _frame_inputs(incident: Path):
    """The incident's camera (``None`` without a full one) and its detected people."""
    camera = None
    cal = incident / "calibration.json"
    if cal.exists():
        from backend.api.calibration_models import CalibrationRecord

        record = CalibrationRecord.model_validate_json(cal.read_text(encoding="utf-8"))
        try:
            camera = camera_of(record.camera) if record.camera is not None else None
        except ValueError:
            camera = None
    people = []
    det = incident / "detections.json"
    if det.exists():
        data = json.loads(det.read_text(encoding="utf-8"))
        for d in data["result"]["detections"]:
            if d["class_name"] in ("player", "goalkeeper", "referee", "person"):
                b = d["box"]
                people.append(((b["x_min"], b["y_min"], b["x_max"], b["y_max"]), d.get("mask")))
    return camera, people


def _mask(rle) -> np.ndarray | None:
    if rle is None:
        return None
    from ..detection.models import SegmentationMask

    return decode(SegmentationMask.model_validate(rle))


def run_labelled(variant: str = DEFAULT_VARIANT, prompts: str = "worst", landmarks: str = DEFAULT_LANDMARKS,
                 cache: Path = CACHE) -> Path:
    from ..pose.labels import INCIDENTS, load_sample

    sample = load_sample()
    if sample is None:
        raise FileNotFoundError("no pose-label sample yet: open the Pose labels view, or run `pose sample`")
    lm_path = POSE_CACHE / "labelled" / f"{landmarks}.npz"
    if prompts != "none" and not lm_path.exists():
        raise FileNotFoundError(f"no cached 2D landmarks {lm_path}: run `pose labelled --models {landmarks}` first")
    lm_pred = None
    if prompts != "none":
        z = np.load(lm_path)
        lm_pred = dict(zip([str(i) for i in z["ids"]], z["pred"]))
    estimator = SamBodyEstimator(variant)
    settings = AppearanceSettings(prompts=PromptSettings(mode=prompts))
    out = np.full((len(sample.tasks), len(LANDMARKS), 3), np.nan)
    clicks: dict[str, list[str]] = {}
    seconds = 0.0
    by_incident: dict[str, list[int]] = {}
    for i, t in enumerate(sample.tasks):
        by_incident.setdefault(t.incident_id, []).append(i)
    for incident_id, rows in by_incident.items():
        folder = INCIDENTS / incident_id
        image = cv2.imread(str(folder / "frame.png"))[..., ::-1].copy()
        h, w = image.shape[:2]
        camera, detected = _frame_inputs(folder)
        frame = pinhole_frame(image, camera) if camera is not None else PinholeFrame(image, None, None)
        k = camera.intrinsic_matrix if camera is not None else np.array(
            [[np.hypot(w, h), 0, w / 2], [0, np.hypot(w, h), h / 2], [0, 0, 1]])
        # Each task keeps its own box; its mask is the detection it matches now.
        boxes = np.array([b for b, _ in detected], np.float64).reshape(-1, 4)
        refined = refine_masks(boxes, [_mask(m) for _, m in detected]) if len(boxes) else []
        people = []
        for i in rows:
            t = sample.tasks[i]
            mask = None
            if len(boxes):
                overlap = iou(np.array([t.box]), boxes)[0]
                j = int(np.argmax(overlap))
                mask = refined[j] if overlap[j] >= MATCH_IOU else None
            people.append(PersonInput(key=t.id, class_name=t.class_name, box=tuple(t.box), mask=mask,
                                      landmarks=None if lm_pred is None else lm_pred[t.id]))
        # The masks are refined already: give them to the model as they are.
        requests = model_requests(frame, people, [p.mask for p in people], settings)
        start = time.perf_counter()
        estimates = estimator.estimate(frame.image, k, requests, settings.prompts)
        seconds += time.perf_counter() - start
        for i, est in zip(rows, estimates):
            pts = est.keypoints_2d
            if camera is not None and abs(camera.lens_k) > 0:
                pts = distort(pts, camera.lens_k, camera.width, camera.height)
            out[i, :, :2] = to_canonical(pts)
            out[i, :, 2] = 1.0
            clicks[sample.tasks[i].id] = list(est.clicks)
        print(f"  {incident_id}: {len(rows)} people", flush=True)
    path = cache / "labelled" / f"{variant}-{prompts}.npz"
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, pred=out, ids=np.array([t.id for t in sample.tasks]), seconds=seconds,
                        clicks=json.dumps(clicks), landmarks=landmarks)
    return path


def _done() -> int:
    from ..pose.labels import all_labels

    return sum(1 for lab in all_labels().values() if lab.status == "done")


def report(min_people: int = MIN_PEOPLE, cache: Path = CACHE) -> dict:
    done = _done()
    result: dict = {"people_done": done, "min_people": min_people, "bodies": {}, "landmarks_2d": {}}
    if done < min_people:
        return result
    for path in sorted((cache / "labelled").glob("*.npz")):
        if path.stem.startswith(_COVERED):
            continue
        z = np.load(path)
        scores = labelled_scores(z["pred"], [str(i) for i in z["ids"]])
        if scores:
            result["bodies"][path.stem] = scores | {"prompt_landmarks": str(z["landmarks"])}
    for path in sorted((POSE_CACHE / "labelled").glob("*.npz")):
        z = np.load(path)
        scores = labelled_scores(z["pred"], [str(i) for i in z["ids"]])
        if scores:
            result["landmarks_2d"][path.stem] = scores
    # Approaches B and C fit only the people of calibrated incidents: each,
    # the 2D models and approach A are scored on those alone.
    result["geometric"] = {}
    others = [*sorted((POSE_CACHE / "labelled").glob("*.npz")),
              *(q for q in sorted((cache / "labelled").glob("*.npz")) if not q.stem.startswith(_COVERED))]
    for path in sorted(q for q in (cache / "labelled").glob("*.npz") if q.stem.startswith(_COVERED)):
        z = np.load(path)
        ids = [str(i) for i in z["ids"]]
        covered = {i for i, p in zip(ids, z["pred"]) if np.isfinite(p[:, 0]).any()}
        scores = labelled_scores(z["pred"], ids, only=covered)
        if not scores:
            continue
        same = {}
        for other in others:
            zo = np.load(other)
            s = labelled_scores(zo["pred"], [str(i) for i in zo["ids"]], only=covered)
            if s:
                same[other.stem] = s
        result["geometric"][path.stem] = {"skeleton": scores, "same_people": same,
                                          "prompt_landmarks": str(z["landmarks"])}
    return result


def print_report(result: dict) -> None:
    done, need = result["people_done"], result["min_people"]
    if done < need:
        print(f"{done} people labelled done; scores wait for {need} (--min-people). "
              "Runs already cached are kept and scored then.")
        return
    print(f"{done} people labelled done; within 10% / 5% of the box height.")
    sections = [("3D bodies, projected", result["bodies"]), ("2D pose models", result["landmarks_2d"])]
    for name, g in result.get("geometric", {}).items():
        label = ("Approach C" if name.startswith("hybrid") else "Temporal" if name.startswith("temporal")
                 else "Approach B")
        sections.append((f"{label} ({name}) and the others on the {g['skeleton']['people']} people it fitted",
                         {name: g["skeleton"], **g["same_people"]}))
    for title, rows in sections:
        print(f"\n{title}")
        for name, e in rows.items():
            parts = "  ".join(f"{p} {e[p]['pck10']:.2f}/{e[p]['pck5']:.2f}" for p in ("visible", "hidden", "crowded")
                              if p in e)
            groups = "  ".join(f"{g} {v['pck5']:.2f}" for g, v in e["groups"].items())
            print(f"  {name:<32} all {e['all']['pck10']:.3f}/{e['all']['pck5']:.3f}  median {e['all']['median']:.3f}  "
                  f"swaps {100 * e['swap_rate']:.1f}%  {parts}")
            print(f"  {'':<32} {groups}")


def main(args) -> int:
    if args.action == "labelled":
        for mode in args.prompts.split(","):
            if mode not in PROMPT_MODES:
                raise SystemExit(f"unknown prompt mode {mode!r}")
            print(f"labelled: {args.model}, prompts {mode}", flush=True)
            print(f"  wrote {run_labelled(args.model, mode, args.landmarks)}")
    result = report(args.min_people)
    print_report(result)
    if args.report:
        Path(args.report).parent.mkdir(parents=True, exist_ok=True)
        Path(args.report).write_text(json.dumps(result, indent=2), encoding="utf-8")
    return 0


def add_parser(sub) -> None:
    p = sub.add_parser("body", help="Score 3D body reconstructions, projected into the frame, on the hand-labelled "
                       "incident players.")
    p.add_argument("action", choices=("labelled", "report"))
    p.add_argument("--model", default=DEFAULT_VARIANT, choices=tuple(VARIANTS))
    p.add_argument("--prompts", default="none,worst", help="Comma-separated prompt modes to run (none, worst, all).")
    p.add_argument("--landmarks", default=DEFAULT_LANDMARKS, help="The 2D model whose cached landmarks are the prompts.")
    p.add_argument("--min-people", type=int, default=MIN_PEOPLE)
    p.add_argument("--report", help="Write the scores as JSON.")
    p.set_defaults(func=main)

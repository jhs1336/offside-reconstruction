"""Score pass / touch detection on hand-labelled GSR clips (``evaluation pass-detection``).

The clips are the player-tracking cache's (``tracking_cache``: the
held-out ``valid`` clips, the ``test`` clips' first 375 frames) and only
those whose contacts are labelled and marked complete
(``passes.labels``, labelled in the web app's "Contact labels" view).

**Ball.** ``--ball tracker``: the ball tracker (default settings) on the
ball detector's cached candidates, as the app runs it (``ball_tracking_
benchmark``); its detected points are the evidence. ``--ball truth``: the
annotated ball in every frame where GSR has one, as if detection and
tracking were perfect: the difference between the two is what the ball
tracker costs, the rest is the contact logic's.

**People.** ``--stage ab`` adds the interaction (``passes.interaction``):
the pose network's keypoints on the cache's detected people
(``pass_cache``, built with ``--build-poses``), tracked by the tracker the
app uses (BoT-SORT) on the same detections.

**Scores.** A detected touch matches a labelled contact within
``--tolerance`` frames (one to one, nearest first). Unsure labels
(``sure`` false) are left out: a detection there is neither right nor
wrong. Reported:

- recall (share of labelled contacts found) and precision (share of
  touches that are contacts) at the default confidence threshold, and
  the precision-recall curve over thresholds;
- recall by body part and for passes alone;
- the frame error of matched touches: 0, 1, 2 frames off, and its sign
  (negative: early); for contacts the labeller saw in a frame and for
  those between frames;
- the frame error by where the frame came from (the trajectory, an
  onset, the toucher's foot) and by kind (pass or touch): a steady
  early or late mean is a bias the frame rule can take out;
- what the false touches are (``false_cause``): the tracker's ball was
  not GSR's ball ("tracker error"), GSR had no ball there ("no ball"),
  no foot or head near ("nobody near", ``--stage ab``), or something else;
- with ``--stage ab``: how often the toucher is the labelled player.

``--dump`` writes every touch's numbers and its match, ``--fit`` fits the
touch model on them (``passes.scoring``; on ``valid`` only) and saves it
beside the scoring module.

**Spotter.** ``--spotter`` adds the ball-action spotter (``passes.spotter``,
T-DEED): its scores per clip are kept in ``--spotter-dir`` (computed on
the GSR frames the first time, or again with ``--spotter-rerun``).
``--stage s`` is the spotter alone (its peaks, no ball path, no people),
and ``--rule spotter`` takes its peak as the frame.

**Stage 2.** ``--refine`` adds the second stage (``passes.refine``): each
touch's window is ranked frame by frame and its most likely frame becomes
the touch's. The report then compares stage 1's frame with stage 2's on
the same matched touches, and says how often the labelled frame is among
the frames stage 2 lists and what probability it gave it.
``--fit-frames`` fits stage 2's frame model on the touches whose stage 1
frame is within ``REFINE_MATCH`` frames of a label (valid only), prints
its leave-one-clip-out scores, and saves it beside the module.

``--suggest`` instead writes every touch found in every clip of the split,
labelled or not, as the Contact labels view's suggestions
(``passes.labels.ClipSuggestions``); with ``--stage ab`` a clip without
cached poses gets the trajectory's touches alone.
"""

from __future__ import annotations

import itertools
import json
import sys
import time
from dataclasses import replace
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from ..ball.path import PathSettings
from ..ball.tracker import BallTrackerSettings
from ..passes.interaction import InteractionSettings, PersonPose
from ..passes.labels import (
    DEFAULT_LABELS,
    DEFAULT_SUGGESTIONS,
    ClipContactLabels,
    ClipSuggestions,
    ContactSuggestion,
    load_split_labels,
    save_suggestions,
)
from ..passes.scoring import (
    DEFAULT_THRESHOLD,
    INTERACTION_FEATURES,
    MODEL_PATH,
    SPOTTER_FEATURES,
    TRAJECTORY_FEATURES,
    Touch,
    default_model,
    feature_vector,
    fit_model,
    model_key,
    model_names,
)
from ..passes.refine import (
    FRAME_FEATURES,
    FRAME_MODEL_PATH,
    FrameModel,
    RefineSettings,
    default_frame_model,
    feature_matrix,
    fit_frame_model,
)
from ..passes.spotter import Spotter, SpotterScores
from ..passes.touches import find_touches, refine_touches
from ..passes.trajectory import BallObservations, TrajectorySettings
from .ball_tracking_benchmark import BALL, BALL_CACHE, candidates_for, track_clip, truths_for
from .pass_cache import POSE_CACHE, load_poses
from .tracking_cache import DEFAULT_CACHE, CachedClip, load_split

REPO_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_BALL_CACHE = BALL_CACHE.parent / "cache-f3"
ALL_FEATURES = TRAJECTORY_FEATURES + INTERACTION_FEATURES + SPOTTER_FEATURES
DEFAULT_SPOTTER_DIR = REPO_ROOT / "data" / "reports" / "passes" / "tdeed"


# --- inputs -------------------------------------------------------------


def _warps(clip: CachedClip) -> np.ndarray:
    warps = np.array(clip.gmc, float).reshape(-1, 2, 3)
    bad = ~np.asarray(clip.gmc_ok, bool)
    warps[bad] = [[1, 0, 0], [0, 1, 0]]
    return warps


def tracker_observations(clip: CachedClip, candidates: list[np.ndarray], split: str,
                         settings: BallTrackerSettings | PathSettings | None = None) -> BallObservations:
    """The ball tracker's detected points (the associated detections'
    own centres, not the smoothed track) and its kicks."""
    n = len(clip.frames)
    out = BallObservations.empty(n, clip.fps)
    out.warps = _warps(clip)
    for p in track_clip(clip, candidates, settings or PathSettings(), split):
        if p.source != "detected" or p.candidate is None:
            continue
        out.positions[p.k] = p.candidate[:2]
        out.sizes[p.k] = (p.candidate[2] + p.candidate[3]) / 2
        out.kicks[p.k] = p.kick
    return out


def truth_observations(clip: CachedClip) -> BallObservations:
    n = len(clip.frames)
    out = BallObservations.empty(n, clip.fps)
    out.warps = _warps(clip)
    for f, b, c in zip(clip.gt_frame, clip.gt_box, clip.gt_class):
        if c == BALL:
            out.positions[f] = [(b[0] + b[2]) / 2, (b[1] + b[3]) / 2]
            out.sizes[f] = ((b[2] - b[0]) + (b[3] - b[1])) / 2
    return out


def people_of(clip: CachedClip, poses: dict[str, np.ndarray]) -> dict[int, list[PersonPose]]:
    """Each frame's detected people with keypoints, tracked by BoT-SORT
    on the same detections (as the app tracks them)."""
    from ..tracking.trackers import BOTSORT, Tracker
    from .player_tracking_benchmark import prepare

    prepared = prepare(clip)
    tracker = Tracker(BOTSORT, clip.fps)
    for f in range(len(prepared.boxes)):
        tracker.update(prepared.boxes[f], prepared.scores[f], prepared.kits[f], prepared.kit_valid[f], prepared.gmc[f])
    ids: dict[tuple[int, int], int] = {}
    for t in tracker.finish():
        for frame, index in t.history:
            ids[(frame - 1, index)] = t.id
    rows = np.searchsorted(poses["frame"], np.arange(len(clip.frames) + 1))
    out: dict[int, list[PersonPose]] = {}
    for f in range(len(clip.frames)):
        r = np.arange(rows[f], rows[f + 1])
        out[f] = [PersonPose(ids.get((f, i)), poses["box"][row].astype(float), poses["pose"][row].astype(float))
                  for i, row in enumerate(r)]
    return out


def gt_track_boxes(clip: CachedClip) -> dict[tuple[int, int], np.ndarray]:
    return {(int(f), int(t)): b for f, t, b in zip(clip.gt_frame, clip.gt_track, clip.gt_box)}


def gt_ball_centres(clip: CachedClip) -> dict[int, np.ndarray]:
    return {int(f): np.array([(b[0] + b[2]) / 2, (b[1] + b[3]) / 2])
            for f, b, c in zip(clip.gt_frame, clip.gt_box, clip.gt_class) if c == BALL}


#: A false touch's point this many ball sizes (at least ``_MIN_OFF_PX``)
#: from GSR's ball, within two frames, was not on the ball.
_OFF_SIZES, _MIN_OFF_PX = 3.0, 15.0


def false_cause(touch: Touch, gt_ball: dict[int, np.ndarray]) -> str:
    """Why a touch that matched no label was found: "no ball" (GSR has
    none within two frames), "tracker error" (its point is off GSR's
    ball), "nobody near" (players were looked at and no foot or head was
    near) or "other". GSR's ball lags around kicks, hence the two frames."""
    e = touch.event
    frame = e.frame if e is not None else touch.frame
    near = [gt_ball[f] for f in range(frame - 2, frame + 3) if f in gt_ball]
    if not near:
        return "no ball"
    if touch.point is not None:
        size = (e.ball_size_px if e is not None else None) or 10.0
        off = min(float(np.hypot(*(np.asarray(touch.point if e is None else e.point, float) - b))) for b in near)
        if off > max(_OFF_SIZES * size, _MIN_OFF_PX):
            return "tracker error"
    if touch.interaction is not None and touch.part is None:
        return "nobody near"
    return "other"


def frame_source(touch: Touch) -> str:
    """Where the touch's frame came from: an onset, else its rule's source
    (``spotter``: the spotter's peak, or a touch it found alone)."""
    return "onset" if touch.event is not None and touch.event.onset else touch.frame_source


# --- detection ----------------------------------------------------------


def detect_clip(observations: BallObservations, people: dict[int, list[PersonPose]] | None,
                trajectory: TrajectorySettings, interaction: InteractionSettings, rule: str = "trajectory",
                model=None, spotter: SpotterScores | None = None, use_trajectory: bool = True,
                candidates: list[np.ndarray] | None = None, refine: RefineSettings | None = None,
                frame_model: FrameModel | None = None) -> list[Touch]:
    """Stage 1's touches, and with ``refine`` stage 2's frames."""
    touches = find_touches(observations, people, trajectory, interaction, rule, model,  # type: ignore[arg-type]
                           spotter=spotter, use_trajectory=use_trajectory)
    if refine is not None:
        touches = refine_touches(touches, observations, people, candidates, spotter, refine, frame_model, trajectory,
                                 interaction)
    return touches


def gsr_images(split: str, clip: CachedClip):
    """The clip's frames, RGB, in order (from the GSR images)."""
    import cv2

    from .soccernet_gsr import DEFAULT_GSR

    folder = DEFAULT_GSR / split / clip.name / "img1"
    for f in clip.frames:
        yield cv2.cvtColor(cv2.imread(str(folder / f"{int(f) + 1:06d}.jpg")), cv2.COLOR_BGR2RGB)


_SPOTTER: list[Spotter] = []


def spotter_scores_for(clip: CachedClip, split: str, folder: Path, rerun: bool = False) -> SpotterScores:
    """The spotter's scores for a clip, from ``folder/<split>/<clip>.npz``,
    computed (and saved) when missing, in an older format, or ``rerun``."""
    path = folder / split / f"{clip.name}.npz"
    if path.is_file() and not rerun:
        with np.load(path) as data:
            current = "probs" in data.files
        if current:
            return SpotterScores.load(path)
    if not _SPOTTER:
        _SPOTTER.append(Spotter.load())
    started = time.perf_counter()
    scores = _SPOTTER[0].score(gsr_images(split, clip), first_frame=0)
    scores.save(path)
    print(f"{clip.name}: spotter on {len(scores)} frames in {time.perf_counter() - started:.0f} s", file=sys.stderr,
          flush=True)
    return scores


# --- matching and scores ------------------------------------------------


def match(touches: list[Touch], labels: ClipContactLabels, tolerance: int) -> list[tuple[int, int]]:
    """``(touch index, label index)`` pairs, one to one, nearest first."""
    pairs = sorted(((abs(t.frame - l.frame), i, j) for i, t in enumerate(touches)
                    for j, l in enumerate(labels.labels) if abs(t.frame - l.frame) <= tolerance))
    used_t, used_l, out = set(), set(), []
    for _, i, j in pairs:
        if i in used_t or j in used_l:
            continue
        used_t.add(i)
        used_l.add(j)
        out.append((i, j))
    return out


class Tally:
    def __init__(self, tolerance: int) -> None:
        self.tolerance = tolerance
        self.rows: list[dict] = []  # one per touch
        self.labels: list[dict] = []  # one per sure label

    def add(self, clip: CachedClip, labels: ClipContactLabels, touches: list[Touch],
            gt_boxes: dict[tuple[int, int], np.ndarray] | None) -> None:
        inside = [t for t in touches if t.frame < labels.frames_labelled]
        pairs = dict(match(inside, labels, self.tolerance))
        matched_labels = {j: i for i, j in pairs.items()}
        gt_ball = gt_ball_centres(clip)
        for i, t in enumerate(inside):
            j = pairs.get(i)
            label = labels.labels[j] if j is not None else None
            toucher = None
            if label is not None and label.gt_track_id is not None and t.box is not None and gt_boxes is not None:
                gt = gt_boxes.get((t.interaction.frame if t.interaction and t.interaction.frame is not None
                                   else t.frame, label.gt_track_id))
                toucher = bool(gt is not None and _iou(np.array(t.box), gt) >= 0.5)
            self.rows.append({
                "clip": clip.name, "frame": t.frame, "time": t.time, "confidence": t.confidence, "kind": t.kind,
                "part": t.part, "frame_source": t.frame_source, "source": frame_source(t),
                "cause": false_cause(t, gt_ball) if label is None else None,
                "label": None if label is None else label.frame, "label_kind": None if label is None else label.kind,
                "sure": None if label is None else label.sure, "visible": None if label is None else label.visible_contact,
                "error": None if label is None else t.frame - label.frame, "toucher_right": toucher,
                "trajectory": t.event.features() if t.event is not None else None,
                "interaction": t.interaction.features() if t.interaction is not None else None,
                "closest_frame": t.interaction.closest_frame if t.interaction is not None else None,
                "closest_distance": (t.interaction.closest_distance if t.interaction is not None
                                     and np.isfinite(t.interaction.closest_distance) else None),
                "trajectory_frame": t.event.frame if t.event is not None else None,
                "stage1_frame": t.stage1_frame,
                "listed": list(t.refinement.candidates) if t.refinement is not None else None,
                "window": ([t.refinement.frames[0].frame, t.refinement.frames[-1].frame]
                           if t.refinement is not None else None),
                "label_probability": (t.refinement.probability(label.frame)
                                      if t.refinement is not None and label is not None else None),
                "action": t.action, "spotter_action": t.spotter.action if t.spotter is not None else None,
                "features": (dict(zip(ALL_FEATURES, (float(v) for v in feature_vector(
                    t.event, t.interaction, ALL_FEATURES, t.spotter)))) if t.event is not None else None),
            })
        for j, label in enumerate(labels.labels):
            if not label.sure:
                continue
            i = matched_labels.get(j)
            self.labels.append({"clip": clip.name, "frame": label.frame, "kind": label.kind,
                                "visible": label.visible_contact,
                                "confidence": inside[i].confidence if i is not None else None,
                                "touch_kind": inside[i].kind if i is not None else None})

    def summary(self, threshold: float = DEFAULT_THRESHOLD) -> dict:
        sure = [r for r in self.rows if r["sure"] is not False]  # unmatched, or matched to a sure label
        def at(th: float) -> dict:
            shown = [r for r in sure if r["confidence"] >= th]
            right = sum(r["label"] is not None for r in shown)
            found = sum(1 for l in self.labels if l["confidence"] is not None and l["confidence"] >= th)
            p = right / len(shown) if shown else None
            r = found / len(self.labels) if self.labels else None
            f1 = 2 * p * r / (p + r) if p and r else 0.0
            return {"threshold": th, "shown": len(shown), "right": right, "precision": _r(p), "recall": _r(r),
                    "f1": _r(f1)}

        curve = [at(th) for th in (0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9)]
        matched = [r for r in sure if r["label"] is not None and r["confidence"] >= threshold]
        errors = np.array([r["error"] for r in matched], int)

        def error_table(rows: list[dict]) -> dict:
            e = np.array([r["error"] for r in rows], int)
            if not len(e):
                return {"n": 0}
            return {"n": int(len(e)), "exact": _r(np.mean(e == 0)), "within_1": _r(np.mean(np.abs(e) <= 1)),
                    "mean": _r(float(e.mean()), 2), "early": _r(np.mean(e < 0)), "late": _r(np.mean(e > 0)),
                    "histogram": {str(k): int((e == k).sum()) for k in range(-self.tolerance, self.tolerance + 1)}}

        by_kind = {}
        for kind in sorted({l["kind"] for l in self.labels}):
            rows = [l for l in self.labels if l["kind"] == kind]
            by_kind[kind] = {"labels": len(rows), "recall": _r(np.mean([l["confidence"] is not None
                                                                         and l["confidence"] >= threshold
                                                                         for l in rows]))}
        passes = [r for r in sure if r["kind"] == "pass" and r["confidence"] >= threshold]
        toucher = [r["toucher_right"] for r in matched if r["toucher_right"] is not None]
        false = [r for r in sure if r["label"] is None and r["confidence"] >= threshold]
        causes = {c: sum(r.get("cause") == c for r in false)
                  for c in ("tracker error", "no ball", "nobody near", "other")}
        refined = [r for r in matched if r.get("listed") is not None]
        stage2 = None
        if refined:
            s1 = np.array([r["stage1_frame"] - r["label"] for r in refined])
            s2 = np.array([r["error"] for r in refined])
            stage2 = {"n": len(refined),
                      "stage1": {"exact": _r(np.mean(s1 == 0)), "within_1": _r(np.mean(np.abs(s1) <= 1))},
                      "stage2": {"exact": _r(np.mean(s2 == 0)), "within_1": _r(np.mean(np.abs(s2) <= 1))},
                      "label_listed": _r(np.mean([r["label"] in r["listed"] for r in refined])),
                      "frames_listed": _r(np.mean([len(r["listed"]) for r in refined]), 2),
                      "label_probability": _r(np.mean([r["label_probability"] for r in refined]))}
        return {
            "touches": len(self.rows), "labels": len(self.labels),
            "at_threshold": at(threshold), "curve": curve, "stage2": stage2,
            "frame_error": {"all": error_table(matched),
                            "seen": error_table([r for r in matched if r["visible"]]),
                            "between": error_table([r for r in matched if r["visible"] is False]),
                            "by_source": {s: error_table([r for r in matched if r.get("source") == s])
                                          for s in sorted({r.get("source") for r in matched} - {None})},
                            "by_kind": {k: error_table([r for r in matched if r["kind"] == k])
                                        for k in ("pass", "touch")}},
            "false_touches": {"n": len(false), "by_cause": causes},
            "recall_by_kind": by_kind,
            "passes": {"shown": len(passes), "right": sum(r["label"] is not None for r in passes),
                       "precision": _r(np.mean([r["label"] is not None for r in passes])) if passes else None},
            "toucher": {"checked": len(toucher), "right": _r(np.mean(toucher)) if toucher else None},
            "unmatched_mean_errors": None if not len(errors) else _r(float(np.abs(errors).mean()), 2),
        }


def _iou(a: np.ndarray, b: np.ndarray) -> float:
    iw = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    ih = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = iw * ih
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union > 0 else 0.0


def _r(v, digits: int = 4):
    return None if v is None else round(float(v), digits)


# --- running ------------------------------------------------------------


def _value(text: str):
    if text in ("true", "false"):
        return text == "true"
    try:
        return int(text)
    except ValueError:
        return float(text)


def _settings(text: str | None):
    out: dict[str, dict] = {"trajectory": {}, "interaction": {}}
    for part in (text or "").split(","):
        if not part.strip():
            continue
        key, value = part.split("=")
        key = key.strip()
        target = "interaction" if key.startswith("i.") else "trajectory"
        out[target][key.removeprefix("i.").removeprefix("t.")] = _value(value.strip())
    return replace(TrajectorySettings(), **out["trajectory"]), replace(InteractionSettings(), **out["interaction"])


def prepare_inputs(args) -> list[tuple[CachedClip, ClipContactLabels | None, BallObservations,
                                       dict[int, list[PersonPose]] | None]]:
    labels = load_split_labels(args.split, args.labels, complete_only=not args.unlabelled)
    names = None if args.unlabelled else sorted(labels)
    clips = load_split(args.cache, args.split, names)[:args.clips]
    out = []
    for clip in clips:
        candidates = None
        if args.ball == "truth":
            observations = truth_observations(clip)
        else:
            candidates = candidates_for(clip, "heatmap", args.split, args.ball_cache)
            observations = tracker_observations(clip, candidates, args.split)
        people = None
        if args.stage == "ab":
            poses = load_poses(args.pose_cache, args.split, clip.name)
            if poses is None:
                raise SystemExit(f"No poses for {clip.name}; build them first (--build-poses).")
            people = people_of(clip, poses)
        spotter = (spotter_scores_for(clip, args.split, args.spotter_dir, args.spotter_rerun)
                   if uses_spotter(args) else None)
        out.append((clip, labels.get(clip.name), observations, people, spotter, candidates))
    return out


def evaluate(inputs, trajectory: TrajectorySettings, interaction: InteractionSettings, tolerance: int,
             rule: str = "trajectory", model=None, spotter_alone: bool = False,
             refine: RefineSettings | None = None, frame_model: FrameModel | None = None) -> Tally:
    tally = Tally(tolerance)
    for clip, labels, observations, people, spotter, candidates in inputs:
        touches = detect_clip(observations, people, trajectory, interaction, rule, model, spotter,
                              use_trajectory=spotter is None or not spotter_alone, candidates=candidates,
                              refine=refine, frame_model=frame_model)
        if labels is not None:
            tally.add(clip, labels, touches, gt_track_boxes(clip) if people is not None else None)
        else:
            tally.rows.extend({"clip": clip.name, "frame": t.frame, "confidence": t.confidence, "kind": t.kind,
                               "label": None, "sure": None} for t in touches)
    return tally


def uses_spotter(args) -> bool:
    return bool(args.spotter) or args.stage == "s" or args.rule == "spotter"


def suggest(args) -> int:
    """Write every touch of every clip of the split as the labelling
    view's suggestions."""
    clips = load_split(args.cache, args.split, None)[:args.clips]
    trajectory, interaction = _settings(args.settings)
    made = datetime.now(timezone.utc)
    for clip in clips:
        candidates = None
        if args.ball == "truth":
            observations = truth_observations(clip)
        else:
            candidates = candidates_for(clip, "heatmap", args.split, args.ball_cache)
            observations = tracker_observations(clip, candidates, args.split)
        poses = load_poses(args.pose_cache, args.split, clip.name) if args.stage == "ab" else None
        people = people_of(clip, poses) if poses is not None else None
        spotter = (spotter_scores_for(clip, args.split, args.spotter_dir, args.spotter_rerun)
                   if uses_spotter(args) else None)
        model = default_model(people is not None, with_spotter=spotter is not None)
        touches = detect_clip(observations, people, trajectory, interaction, args.rule, model, spotter,
                              candidates=candidates, refine=RefineSettings() if args.refine else None)
        out = ClipSuggestions(
            split=args.split, clip=clip.name, generated_at=made,
            source={"stage": "ab" if people is not None else "a", "spotter": spotter is not None,
                    "refine": bool(args.refine),
                    "ball": args.ball, "rule": args.rule,
                    "threshold": args.threshold, "trajectory": trajectory.as_dict(), "model": model.provenance},
            suggestions=[ContactSuggestion(frame=t.frame, confidence=round(t.confidence, 3),
                                           shown=t.confidence >= args.threshold, kind=t.kind, part=t.part,
                                           onset=t.event is not None and t.event.onset)
                         for t in touches if 0 <= t.frame < len(clip.frames)])
        path = save_suggestions(out, args.suggestions)
        print(f"{clip.name}: {len(out.suggestions)} touches ({sum(s.shown for s in out.suggestions)} shown, "
              f"stage {out.source['stage']}) -> {path}", file=sys.stderr, flush=True)
    return 0


def add_arguments(parser) -> None:
    parser.add_argument("--split", choices=["valid", "test"], default="valid")
    parser.add_argument("--ball", choices=["tracker", "truth"], default="tracker",
                        help="The ball tracker on the detector's candidates, or the annotated ball (an oracle).")
    parser.add_argument("--spotter", action="store_true", help="Add the ball-action spotter (T-DEED).")
    parser.add_argument("--spotter-dir", type=Path, default=DEFAULT_SPOTTER_DIR,
                        help="Where the spotter's scores per clip are kept.")
    parser.add_argument("--spotter-rerun", action="store_true", help="Compute the spotter's scores again.")
    parser.add_argument("--stage", choices=["a", "ab", "s"], default="ab",
                        help="a: the trajectory alone; ab: with the players' keypoints; s: the spotter alone.")
    parser.add_argument("--rule", choices=["trajectory", "interaction", "combined", "spotter"], default="trajectory",
                        help="Which estimate gives the contact frame.")
    parser.add_argument("--tolerance", type=int, default=2, help="Frames a touch may be off its label.")
    parser.add_argument("--threshold", type=float, default=DEFAULT_THRESHOLD)
    parser.add_argument("--settings", default=None,
                        help='Overrides, e.g. "min_gain=8,noise_px=3,i.max_distance=0.8" (i.: interaction).')
    parser.add_argument("--sweep", default=None, help='Grid, e.g. "min_gain=4,6,8;noise_px=2,3".')
    parser.add_argument("--model", choices=["default", "hand"], default="default",
                        help="default: the fitted touch model when there is one.")
    parser.add_argument("--fit", action="store_true", help="Fit the touch model on these clips (valid only) and save it.")
    parser.add_argument("--l2", type=float, default=1.0)
    parser.add_argument("--unlabelled", action="store_true",
                        help="Also run on clips not (completely) labelled, only to count touches.")
    parser.add_argument("--build-poses", action="store_true", help="Build the pose cache for the split first.")
    parser.add_argument("--cache", type=Path, default=DEFAULT_CACHE)
    parser.add_argument("--ball-cache", type=Path, default=DEFAULT_BALL_CACHE)
    parser.add_argument("--pose-cache", type=Path, default=POSE_CACHE)
    parser.add_argument("--labels", type=Path, default=DEFAULT_LABELS)
    parser.add_argument("--clips", type=int, default=None, help="Only the first N clips.")
    parser.add_argument("--dump", type=Path, default=None, help="Write every touch's numbers and match (JSON).")
    parser.add_argument("--report", type=Path, default=None)
    parser.add_argument("--refine", action="store_true",
                        help="Add stage 2: rank each touch's window frame by frame (passes.refine).")
    parser.add_argument("--fit-frames", action="store_true",
                        help="Fit stage 2's frame model on these clips (valid only), print its leave-one-clip-out "
                             "scores and save it.")
    parser.add_argument("--frames-l2", type=float, default=5.0, help="The frame model's L2 penalty.")
    parser.add_argument("--suggest", action="store_true",
                        help="Write every clip's touches as the Contact labels view's suggestions, and stop.")
    parser.add_argument("--suggestions", type=Path, default=DEFAULT_SUGGESTIONS)


def main(args) -> int:
    if args.build_poses:
        from .pass_cache import build_poses

        build_poses(args.split, cache=args.pose_cache, tracking_cache=args.cache)
    if args.suggest:
        return suggest(args)
    if (args.fit or args.fit_frames) and args.split != "valid":
        print("The models are fitted on valid only.", file=sys.stderr)
        return 1
    if args.fit_frames:
        args.refine = True
    start = time.perf_counter()
    inputs = prepare_inputs(args)
    if not inputs:
        print(f"No completely labelled clips in {args.labels / args.split} (label them in the Contact labels view, "
              "or pass --unlabelled to count touches).", file=sys.stderr)
        return 1
    trajectory, interaction = _settings(args.settings)
    with_people = args.stage == "ab"
    with_spotter = uses_spotter(args)
    model = None
    if args.model == "hand":
        from ..passes.scoring import hand_model

        model = hand_model(with_people, with_spotter)
    else:
        model = default_model(with_people, with_spotter=with_spotter)
    report: dict = {"split": args.split, "ball": args.ball, "stage": args.stage, "rule": args.rule,
                    "tolerance": args.tolerance, "threshold": args.threshold, "clips": [c.name for c, *_ in inputs],
                    "trajectory": trajectory.as_dict(), "interaction": interaction.__dict__,
                    "model": model.provenance}
    if args.fit:
        tally = evaluate(inputs, trajectory, interaction, args.tolerance, args.rule, model, args.stage == "s")
        names = model_names(with_people, with_spotter)
        rows = [r for r in tally.rows if r["sure"] is not False and r.get("features") is not None]
        x = np.array([_row_features(r, names) for r in rows])
        y = np.array([r["label"] is not None for r in rows], float)
        fitted = fit_model(x, y, names, args.l2, {"split": args.split, "ball": args.ball, "clips": report["clips"],
                                                   "tolerance": args.tolerance, "trajectory": trajectory.as_dict()})
        existing = json.loads(MODEL_PATH.read_text(encoding="utf-8")) if MODEL_PATH.is_file() else {}
        existing[model_key(with_people, with_spotter)] = fitted.to_json()
        MODEL_PATH.write_bytes(json.dumps(existing, indent=2).encode("utf-8"))
        print(f"Fitted on {len(y)} touches ({int(y.sum())} contacts); saved to {MODEL_PATH}.", file=sys.stderr)
        model = fitted
        report["model"] = fitted.provenance
    refine = RefineSettings() if args.refine else None
    if args.fit_frames:
        report["frame_model"] = fit_frames(inputs, trajectory, interaction, args.rule, model, args.frames_l2)
        print(json.dumps(report["frame_model"]["leave_one_clip_out"], indent=2))
    frame_model = default_frame_model() if refine is not None else None
    if frame_model is not None:
        report["frame_model_used"] = frame_model.provenance
    if args.sweep:
        grid = [[(k.strip(), _value(v)) for v in values.split(",")]
                for k, values in (part.split("=") for part in args.sweep.split(";"))]
        rows = []
        for combo in itertools.product(*grid):
            text = ",".join(f"{k}={v}" for k, v in combo)
            t_set, i_set = _settings(",".join(filter(None, [args.settings or "", text])))
            s = evaluate(inputs, t_set, i_set, args.tolerance, args.rule, model,
                         args.stage == "s", refine, frame_model).summary(args.threshold)
            rows.append({"settings": dict(combo), "at_threshold": s["at_threshold"], "curve_best_f1": max(
                (c["f1"] or 0.0) for c in s["curve"]), "frame_error": s["frame_error"]["all"]})
            print(json.dumps(rows[-1]), flush=True)
        report["sweep"] = rows
    else:
        tally = evaluate(inputs, trajectory, interaction, args.tolerance, args.rule, model, args.stage == "s",
                         refine, frame_model)
        if all(labels is None for _, labels, *_ in inputs):
            counts = {}
            for r in tally.rows:
                counts.setdefault(r["clip"], [0, 0])
                counts[r["clip"]][0] += 1
                counts[r["clip"]][1] += r["confidence"] >= args.threshold
            report["touches_per_clip"] = {k: {"all": a, "shown": b} for k, (a, b) in counts.items()}
            print(json.dumps(report["touches_per_clip"], indent=2))
        else:
            report["summary"] = tally.summary(args.threshold)
            print(json.dumps(report["summary"], indent=2))
        if args.dump is not None:
            args.dump.parent.mkdir(parents=True, exist_ok=True)
            args.dump.write_bytes(json.dumps(tally.rows, indent=1, default=float).encode("utf-8"))
    report["seconds"] = round(time.perf_counter() - start, 1)
    if args.report is not None:
        args.report.parent.mkdir(parents=True, exist_ok=True)
        args.report.write_bytes(json.dumps(report, indent=2, default=str).encode("utf-8"))
    return 0


#: For fitting the frame model, a touch whose stage 1 frame is this close
#: to a label is that label's (its window then holds the label).
REFINE_MATCH = 3


def frame_groups(inputs, trajectory: TrajectorySettings, interaction: InteractionSettings, rule: str, model,
                 settings: RefineSettings | None = None) -> dict[str, list[tuple[np.ndarray, int]]]:
    """Per clip: each matched touch's window as the frame model's features,
    and the index of its labelled frame (hand-set model's refinement: the
    features do not depend on the model)."""
    from ..passes.refine import hand_frame_model

    settings = settings or RefineSettings()
    out: dict[str, list[tuple[np.ndarray, int]]] = {}
    for clip, labels, observations, people, spotter, candidates in inputs:
        if labels is None:
            continue
        touches = detect_clip(observations, people, trajectory, interaction, rule, model, spotter,
                              candidates=candidates, refine=settings, frame_model=hand_frame_model())
        sure = ClipContactLabels(**{**labels.model_dump(), "labels": [l for l in labels.labels if l.sure]})
        proxies = [replace(t, frame=t.stage1_frame if t.stage1_frame is not None else t.frame) for t in touches]
        for i, j in match(proxies, sure, REFINE_MATCH):
            r = touches[i].refinement
            frames = [f.frame for f in r.frames] if r is not None else []
            if sure.labels[j].frame in frames:
                out.setdefault(clip.name, []).append((feature_matrix(r), frames.index(sure.labels[j].frame)))
    return out


def _frame_scores(model: FrameModel, groups: list[tuple[np.ndarray, int]], coverage: float = 0.9,
                  most: int = 4) -> dict:
    exact = listed = within = count = 0
    log_l = 0.0
    for x, y in groups:
        p = model.probabilities(x)
        best = int(np.argmax(p))
        exact += best == y
        within += abs(best - y) <= 1
        order, total = [], 0.0
        for k in np.argsort(-p):
            order.append(int(k))
            total += p[k]
            if total >= coverage or len(order) >= most:
                break
        listed += y in order
        count += len(order)
        log_l += float(np.log(max(p[y], 1e-9)))
    n = len(groups)
    return {"n": n, "exact": _r(exact / n), "within_1": _r(within / n), "label_listed": _r(listed / n),
            "frames_listed": _r(count / n, 2), "mean_log_likelihood": _r(log_l / n)}


def fit_frames(inputs, trajectory: TrajectorySettings, interaction: InteractionSettings, rule: str, model,
               l2: float) -> dict:
    """Fit stage 2's frame model: scored leaving one clip out, then fitted
    on every clip and saved."""
    groups = frame_groups(inputs, trajectory, interaction, rule, model)
    held_out = []
    for clip in groups:
        train = [g for c, gs in groups.items() if c != clip for g in gs]
        held_out += [(fit_frame_model(train, FRAME_FEATURES, l2), g) for g in groups[clip]]
    pooled = {}
    if held_out:
        # Pool: score each window with the model fitted without its clip.
        rows = [_frame_scores(m, [g]) for m, g in held_out]
        n = len(rows)
        pooled = {"n": n, **{k: _r(np.mean([r[k] for r in rows])) for k in
                             ("exact", "within_1", "label_listed", "frames_listed", "mean_log_likelihood")}}
    every = [g for gs in groups.values() for g in gs]
    fitted = fit_frame_model(every, FRAME_FEATURES, l2, {"split": "valid", "clips": sorted(groups),
                                                          "match_frames": REFINE_MATCH})
    FRAME_MODEL_PATH.write_bytes(json.dumps({"frame": fitted.to_json()}, indent=2).encode("utf-8"))
    print(f"Frame model fitted on {len(every)} windows; saved to {FRAME_MODEL_PATH}.", file=sys.stderr)
    from ..passes import refine as refine_module

    refine_module._LOADED.clear()
    return {"leave_one_clip_out": pooled, "weights": dict(zip(FRAME_FEATURES, np.round(fitted.weights, 3).tolist())),
            "provenance": fitted.provenance}


def _row_features(row: dict, names: tuple[str, ...]) -> np.ndarray:
    return np.array([row["features"][n] for n in names])

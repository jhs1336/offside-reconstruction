"""Score ball tracking on SoccerNet GSR clips (``evaluation ball-tracking``).

The clips are those of the player-tracking cache (``tracking_cache``: the
held-out ``valid`` clips and the ``test`` clips, first 375 frames each),
whose camera motion per frame is already measured there. The ball
candidates of every frame come from either

- ``--candidates heatmap``: the ball detector (``ball.heatmap``), run once
  over every frame and cached in ``data/reports/ball/cache`` (``--build``);
- ``--candidates v2``: the role detector's ball detections in the
  player-tracking cache (best class "ball", score at least 0.15).

``--tracker path`` (the app's) chooses the path over the whole clip,
``frames`` decides frame by frame, with optical flow, which reads the clip's
images from the GSR folder when it needs them.

**Scores.** A point is right when its centre is within 10 px of the
annotated ball's (as ``ball.metrics``). Per source (detected, flow,
interpolated, predicted): how many points, the share right, the median
error, how many fall in frames with no annotated ball, and how often the
error is within twice the point's reported uncertainty
(``ball.pipeline.uncertainty``, the filter's scaled as calibrated). Overall: the share of
annotated balls the track has right (recall) and the share of points that
are right (precision), counting only detected points and counting every
point. Beside them, the detector alone: each frame's best candidate when
it reaches the display threshold, as a user would see without tracking.
``at_touches`` counts only the frames within 3 of the ball coming to or
leaving someone's feet (read from the annotations, as ``receiver_benchmark``
does), ``at_person`` those with the ball inside a person's box.
"""

from __future__ import annotations

import itertools
import json
import sys
import time
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np

from ..ball.metrics import RADIUS_1080
from ..ball.path import PathSettings
from ..ball.pipeline import make_tracker, uncertainty
from ..ball.tracker import BallTrackerSettings
from ..detection.classes import DETECTION_CLASSES, PERSON_CLASSES
from .soccernet_gsr import DEFAULT_GSR
from .tracking_cache import DEFAULT_CACHE, CachedClip, load_split

REPO_ROOT = Path(__file__).resolve().parents[3]
BALL_CACHE = REPO_ROOT / "data" / "reports" / "ball" / "cache"
BALL = DETECTION_CLASSES.index("ball")
SOURCES = ("detected", "flow", "interpolated", "predicted")
TOUCH_FRAMES = 3
GAP_BANDS = ((1, 2), (3, 5), (6, 12), (13, 10 ** 6))


def build_cache(detector, split: str, clips: list[CachedClip], root: Path = DEFAULT_GSR,
                cache: Path = BALL_CACHE) -> None:
    from .ball_benchmark import read_rgb

    folder = cache / split
    folder.mkdir(parents=True, exist_ok=True)
    temporal = getattr(detector, "temporal", False)
    for clip in clips:
        out = folder / f"{clip.name}.npz"
        if out.is_file():
            continue
        start = time.perf_counter()
        images = root / split / clip.name / "img1"
        frames, rows = [], []
        n = len(clip.frames)
        window: dict[int, np.ndarray] = {}

        def image(i: int) -> np.ndarray:
            if i not in window:
                window[i] = read_rgb(images / f"{int(clip.frames[i]) + 1:06d}.jpg")
            return window[i]

        for i in range(n):
            prev = image(max(i - 1, 0)) if temporal else None
            nxt = image(min(i + 1, n - 1)) if temporal else None
            found = detector.detect(image(i), prev, nxt)
            for c in found:
                frames.append(i)
                rows.append(c)
            for j in [j for j in window if j < i - 1]:
                del window[j]
            print(f"\r{clip.name} {i + 1}/{n}", end="", file=sys.stderr, flush=True)
        np.savez_compressed(out, frame=np.array(frames, int), candidates=np.array(rows, float).reshape(-1, 5))
        out.with_suffix(".json").write_text(json.dumps({"clip": clip.name, "detector": detector.info(),
                                                        "seconds": round(time.perf_counter() - start, 1)}),
                                            encoding="utf-8")
        print(file=sys.stderr)


def candidates_for(clip: CachedClip, source: str, split: str, cache: Path = BALL_CACHE) -> list[np.ndarray]:
    n = len(clip.frames)
    if source == "v2":
        out = [[] for _ in range(n)]
        for f, b, c, s in zip(clip.det_frame, clip.det_box, clip.det_class, clip.det_confidence):
            if c == BALL:
                out[f].append([(b[0] + b[2]) / 2, (b[1] + b[3]) / 2, b[2] - b[0], b[3] - b[1], s])
        return [np.array(o, float).reshape(-1, 5) for o in out]
    path = cache / split / f"{clip.name}.npz"
    with np.load(path) as data:
        frame, cand = data["frame"], data["candidates"]
    return [cand[frame == i] for i in range(n)]


def truths_for(clip: CachedClip) -> list[np.ndarray | None]:
    out: list[np.ndarray | None] = [None] * len(clip.frames)
    for f, b, c in zip(clip.gt_frame, clip.gt_box, clip.gt_class):
        if c == BALL:
            out[f] = np.array([(b[0] + b[2]) / 2, (b[1] + b[3]) / 2])
    return out


@dataclass(frozen=True)
class _Annotated:
    """A person as ``receiver_benchmark`` reads them."""

    box: list[float]
    track_id: int

    def as_list(self) -> list[float]:
        return self.box


def conditions_for(clip: CachedClip) -> dict[str, np.ndarray]:
    """The frames of each hard case (see the module doc)."""
    from .receiver_benchmark import _possession, _runs

    n = len(clip.frames)
    ball = np.array([(np.nan, np.nan) if t is None else t for t in truths_for(clip)], float).reshape(n, 2)
    persons = {DETECTION_CLASSES.index(c) for c in PERSON_CLASSES}
    people: list[list[_Annotated]] = [[] for _ in range(n)]
    for f, box, track, kind in zip(clip.gt_frame, clip.gt_box, clip.gt_track, clip.gt_class):
        if kind in persons:
            people[f].append(_Annotated([float(v) for v in box], int(track)))
    touches = np.zeros(n, bool)
    for _, first, last in _runs(_possession(people, ball)):
        for k in (first, last):
            touches[max(0, k - TOUCH_FRAMES):k + TOUCH_FRAMES + 1] = True
    at_person = np.array([any(p.box[0] <= x <= p.box[2] and p.box[1] <= y <= p.box[3] for p in here)
                          for (x, y), here in zip(ball, people)], bool)
    return {"at_touches": touches, "at_person": at_person}


def track_clip(clip: CachedClip, candidates: list[np.ndarray], settings: BallTrackerSettings | PathSettings, split: str,
               root: Path = DEFAULT_GSR, size: tuple[int, int] = (1920, 1080)):
    from .ball_benchmark import read_rgb

    images = root / split / clip.name / "img1"
    memo: dict[int, np.ndarray] = {}

    def image_fn(i: int):
        def get() -> np.ndarray:
            if i not in memo:
                if len(memo) > 4:
                    memo.clear()
                memo[i] = read_rgb(images / f"{int(clip.frames[i]) + 1:06d}.jpg")
            return memo[i]
        return get

    tracker = make_tracker(settings, size)
    flow = getattr(settings, "use_flow", False)
    for i in range(len(clip.frames)):
        warp = clip.gmc[i] if i > 0 and clip.gmc_ok[i] else None
        tracker.step(candidates[i], warp, False, image_fn(i) if flow else None)
    return tracker.finish()


class TrackTally:
    def __init__(self, settings: BallTrackerSettings | PathSettings) -> None:
        self.settings = settings
        self.gt_frames = 0
        self.conditions = {c: {"balls": 0, "shown": 0, "right": 0} for c in ("at_touches", "at_person")}
        self.frames = 0
        self.by_source = {s: {"points": 0, "with_ball": 0, "right": 0, "within_2sd": 0, "errors": []} for s in SOURCES}
        self.by_gap = {s: {b: [0, 0] for b in GAP_BANDS} for s in SOURCES}
        self.baseline = {"shown": 0, "right": 0}

    def add(self, points, truths: list[np.ndarray | None], candidates: list[np.ndarray], threshold: float,
            conditions: dict[str, np.ndarray]) -> None:
        radius = RADIUS_1080
        for name, there in conditions.items():
            row = self.conditions[name]
            row["balls"] += sum(t is not None and bool(c) for t, c in zip(truths, there))
            here = [p for p in points if there[p.k]]
            row["shown"] += len(here)
            row["right"] += sum(truths[p.k] is not None and float(np.hypot(*(p.state.position - truths[p.k]))) <= radius
                                for p in here)
        self.frames += len(truths)
        self.gt_frames += sum(t is not None for t in truths)
        for p in points:
            row = self.by_source[p.source]
            row["points"] += 1
            truth = truths[p.k]
            if truth is None:
                continue
            row["with_ball"] += 1
            error = float(np.hypot(*(p.state.position - truth)))
            right = error <= radius
            row["right"] += right
            row["errors"].append(error)
            row["within_2sd"] += error <= 2 * max(uncertainty(p, self.settings), 1e-6)  # as the app reports it
            gap = p.frames_since_detection if p.source in ("predicted", "flow") else p.gap_distance
            if p.source != "detected":
                for band in GAP_BANDS:
                    if band[0] <= gap <= band[1]:
                        self.by_gap[p.source][band][0] += right
                        self.by_gap[p.source][band][1] += 1
        for cands, truth in zip(candidates, truths):
            if len(cands) and cands[:, 4].max() >= threshold:
                top = cands[np.argmax(cands[:, 4])]
                self.baseline["shown"] += 1
                self.baseline["right"] += truth is not None and float(np.hypot(*(top[:2] - truth))) <= radius

    def summary(self) -> dict:
        def pr(right: int, shown: int, balls: int = self.gt_frames) -> dict:
            p = right / shown if shown else None
            r = right / balls if balls else None
            f1 = 2 * p * r / (p + r) if p and r else 0.0
            return {"right": right, "shown": shown, "precision": _r(p), "recall": _r(r), "f1": _r(f1)}

        sources = {}
        for s, row in self.by_source.items():
            sources[s] = {
                "points": row["points"], "with_ball": row["with_ball"],
                "without_ball": row["points"] - row["with_ball"],
                "accuracy": _r(row["right"] / row["with_ball"]) if row["with_ball"] else None,
                "median_error_px": _r(float(np.median(row["errors"])), 2) if row["errors"] else None,
                "within_2sd": _r(row["within_2sd"] / row["with_ball"]) if row["with_ball"] else None,
                "accuracy_by_gap": {f"{lo}-{hi if hi < 10 ** 6 else 'more'}": (_r(r / n) if n else None, n)
                                    for (lo, hi), (r, n) in self.by_gap[s].items()} if s != "detected" else None,
            }
        right_all = sum(r["right"] for r in self.by_source.values())
        shown_all = sum(r["points"] for r in self.by_source.values())
        det = self.by_source["detected"]
        return {
            "frames": self.frames, "balls": self.gt_frames,
            "detected_only": pr(det["right"], det["points"]),
            "all_points": pr(right_all, shown_all),
            **{name: pr(row["right"], row["shown"], row["balls"]) for name, row in self.conditions.items()},
            "detector_top1": pr(self.baseline["right"], self.baseline["shown"]),
            "sources": sources,
        }


def _r(v, digits: int = 4):
    return None if v is None else round(float(v), digits)


def evaluate(clips: list[CachedClip], candidates: dict[str, list[np.ndarray]], settings: BallTrackerSettings | PathSettings,
             split: str, threshold: float) -> dict:
    tally = TrackTally(settings)
    for clip in clips:
        points = track_clip(clip, candidates[clip.name], settings, split)
        tally.add(points, truths_for(clip), candidates[clip.name], threshold, conditions_for(clip))
    return tally.summary()


def _value(text: str):
    if text in ("true", "false"):
        return text == "true"
    try:
        return int(text)
    except ValueError:
        return float(text)


def parse_settings(text: str | None, base: BallTrackerSettings | PathSettings) -> BallTrackerSettings | PathSettings:
    if not text:
        return base
    changes = {}
    for part in text.split(","):
        key, value = part.split("=")
        changes[key.strip()] = _value(value.strip())
    return replace(base, **changes)


def add_arguments(parser) -> None:
    parser.add_argument("--split", choices=["valid", "test"], default="valid")
    parser.add_argument("--cache", type=Path, default=DEFAULT_CACHE, help="The player-tracking cache.")
    parser.add_argument("--candidates", choices=["heatmap", "v2"], default="heatmap")
    parser.add_argument("--tracker", choices=["path", "frames"], default="path",
                        help="The path over the whole clip (the app's), or frame by frame with optical flow.")
    parser.add_argument("--build", action="store_true", help="Run the ball detector over the clips first.")
    parser.add_argument("--ball-cache", type=Path, default=BALL_CACHE,
                        help="Where the ball detector's candidates are cached (one folder per detector).")
    parser.add_argument("--weights", type=Path, default=None, help="Ball detector checkpoint for --build.")
    parser.add_argument("--device", default=None)
    parser.add_argument("--threshold", type=float, default=None,
                        help="Display threshold for the detector-alone baseline (default: the detector's record).")
    parser.add_argument("--settings", default=None, help='Tracker overrides, e.g. "acceleration_px=3,max_gap_frames=5".')
    parser.add_argument("--sweep", default=None,
                        help='Grid, e.g. "acceleration_px=2,4,8;start_threshold=0.3,0.5" (semicolon between keys).')
    parser.add_argument("--clips", type=int, default=None, help="Only the first N clips.")
    parser.add_argument("--report", type=Path, default=None)


def main(args) -> int:
    clips = load_split(args.cache, args.split)[:args.clips]
    if not clips:
        print(f"No cached clips in {args.cache / args.split}.", file=sys.stderr)
        return 1
    threshold = args.threshold
    if args.candidates == "heatmap":
        from ..ball.heatmap import HeatmapBallDetector

        detector = HeatmapBallDetector(args.weights, device=args.device)
        if args.build:
            build_cache(detector, args.split, clips, cache=args.ball_cache)
        if threshold is None:
            threshold = detector.record.get("threshold") or 0.5
    elif threshold is None:
        threshold = 0.3162  # the v2 role detector's ball threshold (its record)
    candidates = {c.name: candidates_for(c, args.candidates, args.split, args.ball_cache) for c in clips}
    base = parse_settings(args.settings, PathSettings() if args.tracker == "path" else BallTrackerSettings())
    report: dict = {"split": args.split, "candidates": args.candidates, "tracker": args.tracker, "threshold": threshold,
                    "clips": [c.name for c in clips]}
    if args.sweep:
        grid = []
        for part in args.sweep.split(";"):
            key, values = part.split("=")
            grid.append([(key.strip(), _value(v)) for v in values.split(",")])
        rows = []
        for combo in itertools.product(*grid):
            settings = replace(base, **dict(combo))
            s = evaluate(clips, candidates, settings, args.split, threshold)
            rows.append({"settings": dict(combo), "all_points": s["all_points"], "detected_only": s["detected_only"],
                         "detector_top1": s["detector_top1"],
                         "accuracy": {k: v["accuracy"] for k, v in s["sources"].items()}})
            print(json.dumps(rows[-1]), flush=True)
        report["sweep"] = rows
    else:
        start = time.perf_counter()
        report["settings"] = base.as_dict()
        report["summary"] = evaluate(clips, candidates, base, args.split, threshold)
        report["seconds"] = round(time.perf_counter() - start, 1)
        print(json.dumps(report["summary"], indent=2))
    if args.report is not None:
        args.report.parent.mkdir(parents=True, exist_ok=True)
        args.report.write_text(json.dumps(report, indent=2, default=str), encoding="utf-8")
    return 0

"""Benchmark a ball detector on SoccerNet GSR frames (``evaluation ball``).

Each sampled frame's candidates (``ball.detector``) and its annotated ball
are kept in the report, so a report can be scored again with another
threshold (``--rescore``, ``--threshold-from``). Scoring is by centre
distance (``ball.metrics``): AP over all candidates, and the top-1
candidate at the best-F1 threshold, chosen on one set of clips and
applied to another.

``--clips heldout`` keeps only the ``valid`` clips the retrained role
detector held out from training (``rf-detr-roles-v2.json``), the clips
models are compared and thresholds chosen on.
"""

from __future__ import annotations

import json
import sys
import time
from collections.abc import Sequence
from pathlib import Path

import cv2
import numpy as np

from ..ball.metrics import BallGuess, BallTally, truths_from_boxes
from ..detection.classes import PERSON_CLASSES
from .soccernet_gsr import DEFAULT_GSR, GsrFrame, GsrSplit, read_sequence

REPO_ROOT = Path(__file__).resolve().parents[3]
V2_RECORD = REPO_ROOT / "models" / "rf_detr" / "rf-detr-roles-v2.json"


def read_rgb(path: Path) -> np.ndarray:
    image = cv2.imdecode(np.fromfile(str(path), dtype=np.uint8), cv2.IMREAD_COLOR)
    if image is None:
        raise OSError(f"Cannot read {path}")
    return cv2.cvtColor(image, cv2.COLOR_BGR2RGB)


def heldout_clips() -> list[str]:
    return list(json.loads(V2_RECORD.read_text(encoding="utf-8"))["held_out_clips"])


def clip_truths(frames: Sequence[GsrFrame]) -> list:
    """Each frame's ``BallTruth`` (or ``None``), for every frame of a clip."""
    balls, people = [], []
    for f in frames:
        bb = [b for b in f.boxes if b.class_name == "ball"]
        balls.append(bb[0].as_list() if bb else None)
        people.append(np.array([b.as_list() for b in f.boxes if b.class_name in PERSON_CLASSES]).reshape(-1, 4))
    return truths_from_boxes(balls, people, frames[0].height if frames else 1080)


def run(detector, root: Path, split: str, clips: Sequence[str] | None, step: int, offset: int,
        temporal: bool, progress=None) -> dict:
    folders = [p for p in GsrSplit(root, split).sequences() if clips is None or p.name in clips]
    rows = []
    start = time.perf_counter()
    todo = sum(len(range(offset, 750, step)) for _ in folders)
    done = 0
    for folder in folders:
        frames = read_sequence(folder)
        truths = clip_truths(frames)
        for i in range(offset, len(frames), step):
            f = frames[i]
            image = read_rgb(f.path)
            prev = read_rgb(frames[i - 1].path) if temporal and i > 0 else None
            nxt = read_rgb(frames[i + 1].path) if temporal and i + 1 < len(frames) else None
            found = detector.detect(image, prev, nxt)
            t = truths[i]
            rows.append({
                "key": f.key, "height": f.height,
                "candidates": [[round(float(v), 2) for v in c[:4]] + [round(float(c[4]), 4)] for c in found],
                "truth": None if t is None else [round(t.x, 2), round(t.y, 2), round(t.width, 2), round(t.height, 2),
                                                 None if t.speed is None else round(t.speed, 2), t.near_person,
                                                 round(t.diagonal_1080, 2)],
            })
            done += 1
            if progress is not None:
                progress(done, todo, time.perf_counter() - start)
    return {"detector": detector.info(), "split": split, "clips": clips, "step": step, "offset": offset,
            "frames": rows, "seconds": round(time.perf_counter() - start, 1)}


def tally(report: dict, keep: float = 0.0) -> BallTally:
    from ..ball.metrics import BallTruth

    t = BallTally()
    for row in report["frames"]:
        truth = row["truth"]
        truth = None if truth is None else BallTruth(*truth)
        t.add([BallGuess(c[0], c[1], c[4]) for c in row["candidates"] if c[4] >= keep], truth, row["height"])
    return t


def score(report: dict, threshold: float | None = None) -> dict:
    return tally(report).summary(threshold)


def add_arguments(parser) -> None:
    parser.add_argument("--data", type=Path, default=DEFAULT_GSR)
    parser.add_argument("--split", choices=["train", "valid", "test"], default="valid")
    parser.add_argument("--clips", default=None,
                        help='"heldout" (the v2 detector\'s held-out valid clips) or comma-separated clip names.')
    parser.add_argument("--step", type=int, default=25)
    parser.add_argument("--offset", type=int, default=0)
    parser.add_argument("--detector", choices=["rfdetr", "heatmap"], default="heatmap")
    parser.add_argument("--variant", default="RFDETRMedium")
    parser.add_argument("--weights", type=Path, default=None,
                        help="RF-DETR checkpoint (default COCO) or heatmap checkpoint (default the app's).")
    parser.add_argument("--shape", type=int, nargs=2, default=None)
    parser.add_argument("--tiles", default=None, help='RF-DETR tiles besides the whole frame, e.g. "2x2".')
    parser.add_argument("--scale", type=float, default=None, help="Heatmap detector input scale.")
    parser.add_argument("--device", default=None)
    parser.add_argument("--rescore", type=Path, default=None)
    parser.add_argument("--threshold-from", type=Path, default=None,
                        help="Report (of other clips) whose best-F1 top-1 threshold to apply.")
    parser.add_argument("--report", type=Path, default=None)


def make_detector(args):
    if args.detector == "rfdetr":
        from ..ball.detector import RFDetrBallDetector, RFDetrBallSettings

        tiles = tuple(int(v) for v in args.tiles.split("x")) if args.tiles else None
        return RFDetrBallDetector(RFDetrBallSettings(
            variant=args.variant, weights=str(args.weights) if args.weights else None,
            shape=tuple(args.shape) if args.shape else None, tiles=tiles, device=args.device))
    from ..ball.heatmap import HeatmapBallDetector

    return HeatmapBallDetector(args.weights, device=args.device, scale=args.scale)


def main(args) -> int:
    if args.rescore is not None:
        report = json.loads(args.rescore.read_text(encoding="utf-8"))
    else:
        clips = heldout_clips() if args.clips == "heldout" else (args.clips.split(",") if args.clips else None)
        detector = make_detector(args)
        temporal = getattr(detector, "temporal", False)

        def progress(done: int, total: int, seconds: float) -> None:
            if done % 25 == 0 or done == total:
                print(f"\r{done}/{total} frames, {seconds / done:.2f} s/frame", end="", file=sys.stderr, flush=True)

        report = run(detector, args.data, args.split, clips, args.step, args.offset, temporal, progress)
        print(file=sys.stderr)
    threshold = None
    if args.threshold_from is not None:
        threshold = json.loads(args.threshold_from.read_text(encoding="utf-8"))["summary"]["top1"]["threshold"]
    report["summary"] = score(report, threshold)
    print(json.dumps(report["summary"], indent=2))
    if args.report is not None:
        args.report.parent.mkdir(parents=True, exist_ok=True)
        args.report.write_text(json.dumps(report), encoding="utf-8")
    return 0

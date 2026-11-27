"""Benchmark a player/ball detector on SoccerNet GSR frames.

``run`` detects in every sampled frame and keeps each prediction and
annotation in the report, so a report can be scored again later at other
thresholds without running the detector (``score_report``). Thresholds are
chosen per class on one split (best F1 on ``valid``) and then applied to a
held-out one (``test``), never chosen on the split they are reported on.
"""

from __future__ import annotations

import json
import time
from collections.abc import Callable, Sequence
from pathlib import Path

import cv2
import numpy as np

from ..detection import PlayerDetector
from .detection_metrics import Box, DetectionTally
from .soccernet_gsr import GsrFrame


def _read_rgb(path: Path) -> np.ndarray:
    image = cv2.imdecode(np.fromfile(str(path), dtype=np.uint8), cv2.IMREAD_COLOR)
    if image is None:
        raise OSError(f"Cannot read {path}")
    return cv2.cvtColor(image, cv2.COLOR_BGR2RGB)


def run(detector: PlayerDetector, frames: Sequence[GsrFrame],
        progress: Callable[[int, int, float], None] | None = None) -> dict:
    """Detect in every frame; returns the per-frame report (no summary)."""
    rows = []
    info = None
    start = time.perf_counter()
    for k, frame in enumerate(frames):
        result = detector.detect(_read_rgb(frame.path))
        info = info or result.detector.model_dump(mode="json")
        rows.append({
            "key": frame.key, "width": frame.width, "height": frame.height,
            "predictions": [[d.class_name, round(d.confidence, 4), *(round(v, 2) for v in d.box.as_list()),
                             d.class_scores or {}]
                            for d in result.detections],
            "truths": [[b.class_name, *b.as_list()] for b in frame.boxes],
        })
        if progress is not None:
            progress(k + 1, len(frames), time.perf_counter() - start)
    return {"detector": info, "frames": rows, "seconds": round(time.perf_counter() - start, 1)}


def as_detections(predictions: list[list]):
    """A report row's predictions as ``Detection`` objects."""
    from ..detection.models import BoundingBox, Detection

    return [Detection(id=str(k), class_name=p[0], confidence=p[1], model_label=p[0],
                      box=BoundingBox(x_min=p[2], y_min=p[3], x_max=p[4], y_max=p[5]),
                      class_scores=p[6] if len(p) > 6 and p[6] else None)
            for k, p in enumerate(predictions)]


def as_rows(detections) -> list[list]:
    return [[d.class_name, d.confidence, *d.box.as_list(), d.class_scores or {}] for d in detections]


def processed(predictions: list[list], limits: dict[str, int] | None = None,
              duplicate_iou: float | None = None) -> list[list]:
    """A report row's predictions with duplicates merged (``duplicates``)
    and then per-frame role limits applied, as the detector would."""
    from ..detection.detector import apply_role_limits
    from ..detection.duplicates import merge_duplicates

    detections = as_detections(predictions)
    if duplicate_iou is not None:
        detections = merge_duplicates(detections, duplicate_iou)
    if limits:
        detections = apply_role_limits(detections, limits)
    return as_rows(detections)


def limited(predictions: list[list], limits: dict[str, int]) -> list[list]:
    """A report row's predictions with per-frame role limits applied."""
    return processed(predictions, limits)


def tally(report: dict, iou: float = 0.5, limits: dict[str, int] | None = None,
          duplicate_iou: float | None = None) -> DetectionTally:
    out = DetectionTally(iou=iou)
    for row in report["frames"]:
        rows = row["predictions"]
        if limits or duplicate_iou is not None:
            rows = processed(rows, limits, duplicate_iou)
        predictions = [Box(p[0], p[2], p[3], p[4], p[5], p[1]) for p in rows]
        truths = [Box(c, x0, y0, x1, y1) for c, x0, y0, x1, y1 in row["truths"]]
        out.add(predictions, truths, row["height"])
    return out


def chosen_thresholds(report: dict, floor: float = 0.0, limits: dict[str, int] | None = None,
                      duplicate_iou: float | None = None) -> dict[str, float]:
    """Per-class best-F1 thresholds of a report (the selection split)."""
    t = tally(report, limits=limits, duplicate_iou=duplicate_iou)
    out = {}
    for name, cls in t.classes.items():
        best = cls.best_f1_threshold(floor)
        if best is not None:
            out[name] = round(best, 4)
    return out


def score_report(report: dict, thresholds: dict[str, float] | None = None,
                 limits: dict[str, int] | None = None, duplicate_iou: float | None = None) -> dict:
    return tally(report, limits=limits, duplicate_iou=duplicate_iou).summary(thresholds)


def parse_limits(text: str | None) -> dict[str, int] | None:
    """``"referee=3,goalkeeper=2"`` to a dict."""
    if not text:
        return None
    out = {}
    for part in text.split(","):
        name, _, value = part.partition("=")
        out[name.strip()] = int(value)
    return out


def format_summary(summary: dict) -> str:
    lines = [f"{summary['frames']} frames, IoU {summary['iou']}"]
    header = f"{'class':<14}{'annot.':>8}{'AP50':>7}{'thr':>7}{'prec.':>7}{'recall':>8}{'F1':>6}   recall small/medium/large"
    lines.append(header)
    pct = lambda v: "   -" if v is None else f"{v * 100:5.1f}"  # noqa: E731
    for name, c in summary["classes"].items():
        at = c["at_threshold"] or {}
        sizes = "/".join(pct(v["recall"]).strip() for v in (at.get("recall_by_size") or {}).values())
        thr = "     -" if at.get("threshold") is None else f"{at['threshold']:6.2f}"
        lines.append(f"{name:<14}{c['annotations']:>8}{pct(c['ap50']):>7}"
                     f" {thr}{pct(at.get('precision')):>7}{pct(at.get('recall')):>8}"
                     f"{pct(at.get('f1')):>6}   {sizes}")
    if summary["roles"]:
        truths = sorted({t for row in summary["roles"].values() for t in row})
        lines.append("roles of matched people (rows: predicted, columns: annotated): " + ", ".join(truths))
        for predicted, row in sorted(summary["roles"].items()):
            lines.append(f"  {predicted:<14}" + "".join(f"{row.get(t, 0):>9}" for t in truths))
    o = summary.get("offside")
    if o and o["frames"]:
        lines.append(
            f"offside errors, frames of {o['frames']}: official shown as player {o['frames_official_as_player']}"
            f" ({pct(o['rate_official_as_player']).strip()}%), player shown as official {o['frames_player_lost']}"
            f" ({pct(o['rate_player_lost']).strip()}%), duplicate {o['frames_duplicate']}"
            f" ({pct(o['rate_duplicate']).strip()}%), any of these {o['frames_any']} ({pct(o['rate_any']).strip()}%);"
            f" people: {o['officials_as_players']} officials as players, {o['players_lost']} players lost,"
            f" {o['duplicates']} duplicates")
    return "\n".join(lines)


def write(path: Path, report: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(report), encoding="utf-8")


def add_arguments(parser) -> None:
    from .soccernet_gsr import DEFAULT_GSR

    parser.add_argument("--data", type=Path, default=DEFAULT_GSR, help="Folder holding the GSR splits.")
    parser.add_argument("--split", choices=["train", "valid", "test"], default="valid")
    parser.add_argument("--step", type=int, default=25, help="Use every N-th frame of each clip (25 = 1 per s).")
    parser.add_argument("--offset", type=int, default=0, help="First frame of each clip to use.")
    parser.add_argument("--sequences", type=int, default=None, help="Use only the first N clips.")
    parser.add_argument("--variant", default=None, help="RF-DETR class (default: the app's detector).")
    parser.add_argument("--weights", type=Path, default=None, help="Checkpoint (default: COCO-pretrained).")
    parser.add_argument("--shape", type=int, nargs=2, metavar=("H", "W"), default=None)
    parser.add_argument("--device", default=None)
    parser.add_argument("--rescore", type=Path, default=None,
                        help="Score this saved report instead of running the detector.")
    parser.add_argument("--thresholds-from", type=Path, default=None,
                        help="Report (of another split) whose best-F1 thresholds to apply.")
    parser.add_argument("--role-limits", default=None,
                        help='Per-frame class limits applied before scoring, e.g. "referee=3,goalkeeper=2".')
    parser.add_argument("--duplicate-iou", type=float, default=None,
                        help="Merge same-kind boxes overlapping by this IoU before scoring (as the app does at 0.6).")
    parser.add_argument("--report", type=Path, default=None)


def main(args) -> int:
    import sys

    from ..detection import ModelSpec, RFDetrDetector, RFDetrSettings, default_settings
    from .soccernet_gsr import GsrSplit

    if args.rescore is not None:
        report = json.loads(args.rescore.read_text(encoding="utf-8"))
    else:
        try:
            frames = GsrSplit(args.data, args.split).frames(args.step, args.offset, args.sequences)
        except FileNotFoundError as exc:
            print(exc, file=sys.stderr)
            return 1
        if args.variant or args.weights:
            settings = RFDetrSettings(
                detection=ModelSpec(args.variant or "RFDETRMedium", args.weights,
                                    tuple(args.shape) if args.shape else None),
                trained_on="fine-tuned" if args.weights else "COCO-pretrained (Roboflow)",
                device=args.device, masks=False, duplicate_iou=None, kit_check=None)
        else:
            base = default_settings(args.device)
            spec = base.detection
            if args.shape:
                spec = ModelSpec(spec.variant, spec.weights, tuple(args.shape))
            # Raw network output (no merging, limits or kit check), so
            # a report can be post-processed and scored again later.
            settings = RFDetrSettings(detection=spec, thresholds=base.thresholds, trained_on=base.trained_on,
                                      device=args.device, masks=False, duplicate_iou=None, kit_check=None)

        def progress(done: int, total: int, seconds: float) -> None:
            if done % 100 == 0 or done == total:
                print(f"  {done}/{total} frames, {seconds / done * 1000:.0f} ms/frame", file=sys.stderr, flush=True)

        report = run(RFDetrDetector(settings), frames, progress)
        report.update({"split": args.split, "step": args.step, "offset": args.offset, "sequences": args.sequences})

    limits = parse_limits(args.role_limits)
    merge = args.duplicate_iou
    thresholds = None
    if args.thresholds_from is not None:
        thresholds = chosen_thresholds(json.loads(args.thresholds_from.read_text(encoding="utf-8")), limits=limits,
                                       duplicate_iou=merge)
        report["thresholds_from"] = str(args.thresholds_from)
    report["role_limits"] = limits
    report["duplicate_iou"] = merge
    report["summary"] = score_report(report, thresholds, limits, merge)
    print(f"{report.get('split', '?')} split; thresholds "
          f"{'chosen on ' + str(args.thresholds_from) if thresholds else 'best F1 on this split (selection only)'}")
    print(format_summary(report["summary"]))
    if args.report is not None:
        write(args.report, report)
    return 0

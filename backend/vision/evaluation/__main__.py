"""Command line: run evaluations against annotated datasets.

    uv run python -m backend.vision.evaluation markings [--data DIR] [--split dev|test]
        [--per-match N] [--limit N] [--seed S] [--report FILE]

    uv run python -m backend.vision.evaluation semantic [--checkpoint FILE] [--data DIR]
        [--split dev|test] [--per-match N] [--limit N] [--seed S] [--device D] [--report FILE]

    uv run python -m backend.vision.evaluation hybrid [--checkpoint FILE] [--data DIR]
        [--split dev|test] [--per-match N] [--limit N] [--seed S] [--device D] [--workers N]
        [--report FILE]

``markings`` benchmarks the classical pitch-marking detector, ``semantic``
the learned semantic one and ``hybrid`` the automatic calibration that
combines them, on SoccerNet camera calibration frames (default folder:
``data/samples/camera-callibration-frames/train``). Tune on ``dev``; report
on ``test``. ``semantic`` and ``hybrid`` use every frame of the split unless
``--per-match`` is given.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from .marking_benchmark import run_benchmark
from .soccernet_calibration import SoccerNetCalibrationSet

REPO_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_DATA = REPO_ROOT / "data" / "samples" / "camera-callibration-frames" / "train"


def _positive(value: str) -> int:
    number = int(value)
    if number < 1:
        raise argparse.ArgumentTypeError("must be at least 1")
    return number


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m backend.vision.evaluation")
    sub = parser.add_subparsers(dest="command", required=True)
    marks = sub.add_parser("markings", help="Benchmark pitch-marking detection.")
    marks.add_argument("--data", type=Path, default=DEFAULT_DATA)
    marks.add_argument("--split", choices=["dev", "test"], default="dev")
    marks.add_argument("--per-match", type=_positive, default=1, help="Frames sampled per match.")
    marks.add_argument("--limit", type=_positive, default=None, help="Use at most this many frames.")
    marks.add_argument("--seed", type=int, default=0)
    marks.add_argument("--report", type=Path, default=None, help="Write the full report as JSON.")
    sem = sub.add_parser("semantic", help="Benchmark learned semantic marking detection.")
    sem.add_argument("--checkpoint", type=Path, default=None, help="Default: the standard model path.")
    sem.add_argument("--data", type=Path, default=DEFAULT_DATA)
    sem.add_argument("--split", choices=["dev", "test"], default="test")
    sem.add_argument("--per-match", type=_positive, default=None, help="Frames sampled per match.")
    sem.add_argument("--limit", type=_positive, default=None)
    sem.add_argument("--seed", type=int, default=0)
    sem.add_argument("--device", default=None)
    sem.add_argument("--report", type=Path, default=None)
    hyb = sub.add_parser("hybrid", help="Benchmark hybrid automatic calibration.")
    hyb.add_argument("--checkpoint", type=Path, default=None, help="Default: the standard model path.")
    hyb.add_argument("--data", type=Path, default=DEFAULT_DATA)
    hyb.add_argument("--split", choices=["dev", "test"], default="test")
    hyb.add_argument("--per-match", type=_positive, default=None, help="Frames sampled per match.")
    hyb.add_argument("--limit", type=_positive, default=None)
    hyb.add_argument("--seed", type=int, default=0)
    hyb.add_argument("--device", default=None)
    hyb.add_argument("--workers", type=_positive, default=4, help="Processes for classical detection and fitting.")
    hyb.add_argument("--report", type=Path, default=None)
    args = parser.parse_args(argv)

    try:
        dataset = SoccerNetCalibrationSet(args.data)
    except FileNotFoundError as exc:
        print(exc, file=sys.stderr)
        return 1

    def progress(done: int, total: int) -> None:
        if done % 25 == 0 or done == total:
            print(f"  {done}/{total} frames", file=sys.stderr, flush=True)

    if args.command == "semantic":
        return _semantic(args, dataset, progress)
    if args.command == "hybrid":
        return _hybrid(args, dataset, progress)
    result = run_benchmark(
        dataset, args.split, args.per_match, limit=args.limit, seed=args.seed, progress=progress
    )
    report = result.to_dict()
    print(f"{report['split']} split, {report['frame_count']} frames, {report['ms_per_frame']:.0f} ms/frame")
    for kind in ("segments", "junctions"):
        for tol, s in report[kind].items():
            print(f"  {kind:9s} @{tol:>4s}  P={s['precision']:.3f}  R={s['recall']:.3f}  F1={s['f1']:.3f}")
    print(
        f"  {report['segments_per_frame']:.1f} segments and {report['junctions_per_frame']:.1f} "
        f"junctions per frame; field fallback on {report['field_fallbacks']} frames"
    )
    if args.report is not None:
        args.report.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return 0


def _semantic(args: argparse.Namespace, dataset: SoccerNetCalibrationSet, progress) -> int:
    from backend.vision.calibration.semantic_markings.detector import (
        DEFAULT_CHECKPOINT,
        SemanticMarkingDetector,
    )

    from .semantic_benchmark import run_semantic_benchmark

    try:
        detector = SemanticMarkingDetector(args.checkpoint or DEFAULT_CHECKPOINT, device=args.device)
    except FileNotFoundError as exc:
        print(exc, file=sys.stderr)
        return 1
    result = run_semantic_benchmark(dataset, detector, args.split, args.per_match, limit=args.limit,
                                    seed=args.seed, progress=progress)
    report = result.to_dict()
    print(f"{report['split']} split, {report['frame_count']} frames, {report['ms_per_frame']:.0f} ms/frame "
          f"(network + decoding), checkpoint {report['checkpoint']}")
    for tol, s in report["keypoints"].items():
        print(f"  keypoints @{tol:>4s}  P={s['precision']:.3f}  R={s['recall']:.3f}  F1={s['f1']:.3f}  "
              f"median error {s['median_error_px']:.1f}px  confused {s['confused_share_of_predicted']:.1%}")
    for tol, kinds in report["lines"].items():
        text = "  ".join(f"{k} F1={v['f1']:.3f}" for k, v in kinds.items())
        print(f"  lines     @{tol:>4s}  {text}")
    for key, name in (("calibration", "landmarks"), ("calibration_with_lines", "landmarks + line crossings")):
        c = report[key]
        print(f"  calibration from {name}: fitted {c['completeness']:.1%} of frames; markings within "
              + ", ".join(f"{t} {v:.1%}" for t, v in c["line_accuracy"].items())
              + f"; landmark reprojection median {c['keypoint_reprojection_median_px']:.1f}px")
    for kind, table in report["class_agnostic"].items():
        for tol, s in table.items():
            print(f"  class-agnostic {kind:9s} @{tol:>4s}  P={s['precision']:.3f}  R={s['recall']:.3f}  "
                  f"F1={s['f1']:.3f}")
    if args.report is not None:
        args.report.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return 0


def _hybrid(args: argparse.Namespace, dataset: SoccerNetCalibrationSet, progress) -> int:
    from backend.vision.calibration.semantic_markings.detector import (
        DEFAULT_CHECKPOINT,
        SemanticMarkingDetector,
    )

    from .hybrid_benchmark import run_hybrid_benchmark

    try:
        detector = SemanticMarkingDetector(args.checkpoint or DEFAULT_CHECKPOINT, device=args.device)
    except FileNotFoundError as exc:
        print(exc, file=sys.stderr)
        return 1
    result = run_hybrid_benchmark(dataset, detector, args.split, args.per_match, limit=args.limit, seed=args.seed,
                                  workers=args.workers, progress=progress)
    report = result.to_dict()
    ms = report["median_ms"]
    print(f"{report['split']} split, {report['frame_count']} frames; median ms per frame: network "
          f"{ms.get('network', 0):.0f} (batched), classical {ms.get('classical', 0):.0f}, fit {ms.get('fit', 0):.0f}")

    def line(name: str, c: dict) -> str:
        return (f"  {name:28s} fitted {c['completeness']:6.1%} | markings within "
                + " ".join(f"{t} {v:5.1%}" for t, v in c["line_accuracy"].items())
                + " | frames with every marking within "
                + " ".join(f"{t} {v:5.1%}" for t, v in c["frames_all_lines_within"].items()))

    for mode in ("strict", "symmetric"):
        print(f"{mode} (share of all annotated markings / all frames):")
        for variant, label in (("hybrid", "hybrid"), ("network", "network alone (step 2)"),
                               ("ceiling", "ceiling (fit to annotations)")):
            print(line(label, report["calibration"][variant][mode]))
    print("hybrid by confidence (symmetric; accuracy over that level's frames):")
    for level, c in report["by_confidence"].items():
        s = c["symmetric"]
        print(f"  {level:7s} {c['share_of_frames']:6.1%} of frames | markings within "
              + " ".join(f"{t} {v:5.1%}" for t, v in s["line_accuracy"].items())
              + " | frames with every marking within "
              + " ".join(f"{t} {v:5.1%}" for t, v in s["frames_all_lines_within"].items()))
    print(f"  none    {report['no_calibration_share']:6.1%} of frames")
    if args.report is not None:
        args.report.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

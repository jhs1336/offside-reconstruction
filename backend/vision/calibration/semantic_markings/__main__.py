"""Command line: train the semantic marking network, or run it on images.

    uv run python -m backend.vision.calibration.semantic_markings train [--data DIR] [--out FILE]
        [--backbone resnet34] [--input-width 640] [--epochs 12] [--batch-size 8] [--lr 1e-3]
        [--threads 4] [--train-limit N] [--val-limit N] [--no-context] [--device xpu] [--resume]

    uv run python -m backend.vision.calibration.semantic_markings predict IMAGE... [--checkpoint FILE]
        [--out DIR] [--json] [--fit [--lines]] [--heatmaps]

``predict`` writes ``<name>.semantic.png`` (and ``.semantic.json`` with
``--json``). ``--fit`` also fits the homography from the detected landmarks
with the manual-calibration solver and draws the projected template;
``--lines`` adds the crossings of detected lines as correspondences.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import cv2

from .detector import DEFAULT_CHECKPOINT, REPO_ROOT

DEFAULT_DATA = REPO_ROOT / "data" / "samples" / "camera-callibration-frames" / "train"


def _train(args: argparse.Namespace) -> int:
    from .train import TrainConfig, train

    cfg = TrainConfig(
        data=args.data, out=args.out, backbone=args.backbone, input_width=args.input_width,
        context_layers=0 if args.no_context else 2, epochs=args.epochs, batch_size=args.batch_size,
        lr=args.lr, threads=args.threads, train_limit=args.train_limit, val_limit=args.val_limit,
        seed=args.seed, device=args.device, pretrained=not args.no_pretrained, resume=args.resume,
    )
    train(cfg, log=lambda message: print(message, flush=True))
    print(f"saved {cfg.out}")
    return 0


def _predict(args: argparse.Namespace) -> int:
    from .classes import LINE_IDS
    from .detector import SemanticMarkingDetector, calibrate
    from .overlay import draw_detection, draw_heatmaps

    try:
        detector = SemanticMarkingDetector(args.checkpoint, device=args.device)
    except FileNotFoundError as exc:
        print(exc, file=sys.stderr)
        return 1
    status = 0
    for path in args.images:
        image = cv2.imread(str(path), cv2.IMREAD_COLOR)
        if image is None:
            print(f"could not read {path}", file=sys.stderr)
            status = 1
            continue
        detection = detector.detect(image)
        fit = calibrate(detection, use_lines=args.lines) if args.fit else None
        out_dir = args.out or path.parent
        out_dir.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(out_dir / f"{path.stem}.semantic.png"), draw_detection(image, detection, fit))
        if args.heatmaps:
            (probs, _), = detector.heatmaps([image])
            panel = draw_heatmaps(probs, len(LINE_IDS), (image.shape[1], image.shape[0]))
            cv2.imwrite(str(out_dir / f"{path.stem}.heatmaps.png"), panel)
        if args.json:
            (out_dir / f"{path.stem}.semantic.json").write_text(detection.model_dump_json(indent=2), encoding="utf-8")
        summary = f"{path.name}: {len(detection.keypoints)} landmarks, {len(detection.lines)} lines"
        if fit is not None:
            summary += f"; fit {fit.status}"
            if fit.quality is not None:
                summary += f" ({fit.quality.rating}, {fit.quality.inlier_count}/{fit.quality.point_count} inliers)"
        print(summary)
    return status


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m backend.vision.calibration.semantic_markings")
    sub = parser.add_subparsers(dest="command", required=True)

    t = sub.add_parser("train", help="Train on SoccerNet calibration frames.")
    t.add_argument("--data", type=Path, default=DEFAULT_DATA)
    t.add_argument("--out", type=Path, default=DEFAULT_CHECKPOINT)
    t.add_argument("--backbone", default="resnet34")
    t.add_argument("--input-width", type=int, default=640)
    t.add_argument("--epochs", type=int, default=12)
    t.add_argument("--batch-size", type=int, default=8)
    t.add_argument("--lr", type=float, default=1e-3)
    t.add_argument("--threads", type=int, default=4, help="Threads preparing training samples.")
    t.add_argument("--train-limit", type=int, default=None)
    t.add_argument("--val-limit", type=int, default=600)
    t.add_argument("--seed", type=int, default=0)
    t.add_argument("--device", default=None, help="cuda, xpu or cpu (default: best available)")
    t.add_argument("--no-context", action="store_true", help="Leave out the transformer context block.")
    t.add_argument("--no-pretrained", action="store_true", help="Start from random weights.")
    t.add_argument("--resume", action="store_true", help="Continue from the .last.pt checkpoint beside --out.")

    p = sub.add_parser("predict", help="Detect semantic markings in images.")
    p.add_argument("images", type=Path, nargs="+")
    p.add_argument("--checkpoint", type=Path, default=DEFAULT_CHECKPOINT)
    p.add_argument("--out", type=Path, default=None, help="Output folder (default: beside each image).")
    p.add_argument("--json", action="store_true")
    p.add_argument("--fit", action="store_true", help="Fit and draw the template homography.")
    p.add_argument("--lines", action="store_true", help="With --fit, also use crossings of detected lines.")
    p.add_argument("--heatmaps", action="store_true", help="Also save the raw heatmaps.")
    p.add_argument("--device", default=None)

    args = parser.parse_args(argv)
    return _train(args) if args.command == "train" else _predict(args)


if __name__ == "__main__":
    raise SystemExit(main())

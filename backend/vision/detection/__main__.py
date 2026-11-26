"""Detect people and the ball in images and draw the result.

    python -m backend.vision.detection IMAGE... [--out DIR] [--json]
        [--variant RFDETRMedium] [--weights PATH] [--masks-from RFDETRSegMedium]
        [--shape H W] [--device xpu] [--pretrained]

Writes ``<name>.detections.png`` (and ``.detections.json`` with ``--json``)
beside each image or into ``--out``. Without options it uses the
fine-tuned role detector when installed, else the COCO-pretrained model.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import cv2
import numpy as np

from .detector import ModelSpec, RFDetrDetector, RFDetrSettings, default_settings, pretrained_settings
from .overlay import png, shown


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m backend.vision.detection", description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("images", nargs="+", type=Path)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--json", action="store_true", help="also write the result as JSON")
    parser.add_argument("--variant", help="RF-DETR class, e.g. RFDETRMedium or RFDETRSegMedium")
    parser.add_argument("--weights", type=Path, help="checkpoint (default: COCO-pretrained)")
    parser.add_argument("--masks-from", help="a segmentation variant to take masks from")
    parser.add_argument("--shape", type=int, nargs=2, metavar=("H", "W"))
    parser.add_argument("--device")
    parser.add_argument("--pretrained", action="store_true", help="use the COCO-pretrained model")
    parser.add_argument("--hide-below", action="store_true", help="leave out detections below threshold")
    args = parser.parse_args(argv)

    if args.pretrained and not (args.variant or args.weights):
        settings = pretrained_settings(args.device)
    elif args.variant or args.weights:
        settings = RFDetrSettings(
            detection=ModelSpec(args.variant or "RFDETRMedium", args.weights,
                                tuple(args.shape) if args.shape else None),
            segmentation=ModelSpec(args.masks_from) if args.masks_from else None,
            trained_on="fine-tuned" if args.weights else "COCO-pretrained (Roboflow)",
            device=args.device,
        )
    else:
        settings = default_settings(args.device)
    detector = RFDetrDetector(settings)

    for path in args.images:
        bgr = cv2.imdecode(np.fromfile(str(path), dtype=np.uint8), cv2.IMREAD_COLOR)
        if bgr is None:
            print(f"{path}: cannot read")
            continue
        result = detector.detect(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
        folder = args.out or path.parent
        folder.mkdir(parents=True, exist_ok=True)
        (folder / f"{path.stem}.detections.png").write_bytes(png(bgr, result, show_below=not args.hide_below))
        if args.json:
            (folder / f"{path.stem}.detections.json").write_text(result.model_dump_json(indent=2), encoding="utf-8")
        counts: dict[str, int] = {}
        for d in result.detections:
            if shown(result, d):
                counts[d.class_name] = counts.get(d.class_name, 0) + 1
        masked = sum(d.mask is not None for d in result.detections)
        print(f"{path}: {result.image.width}x{result.image.height}, {len(result.detections)} kept, "
              f"{masked} with masks, {result.elapsed_s:.2f} s; shown: {counts}")
        for warning in result.warnings:
            print(f"  warning: {warning}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

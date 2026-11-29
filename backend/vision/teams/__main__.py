"""Detect the people in images, put the players in two teams and draw them.

    python -m backend.vision.teams IMAGE... [--out DIR] [--json] [--device xpu] [--no-masks]

Writes ``<name>.teams.png`` (and ``.teams.json`` with ``--json``) beside
each image or into ``--out``, with the app's detector (``detection``).
"""

from __future__ import annotations

import argparse
from dataclasses import replace
from pathlib import Path

import cv2
import numpy as np

from .assign import DEFAULT_PEOPLE, classify_frame
from .overlay import png


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m backend.vision.teams", description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("images", nargs="+", type=Path)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--json", action="store_true", help="also write the result as JSON")
    parser.add_argument("--device")
    parser.add_argument("--no-masks", action="store_true", help="use the boxes only, not segmentation masks")
    args = parser.parse_args(argv)

    from ..detection import RFDetrDetector, default_settings

    settings = default_settings(args.device)
    if args.no_masks:
        settings = replace(settings, masks=False)
    detector = RFDetrDetector(settings)
    people = replace(DEFAULT_PEOPLE, use_masks=not args.no_masks)
    for path in args.images:
        bgr = cv2.imdecode(np.fromfile(str(path), dtype=np.uint8), cv2.IMREAD_COLOR)
        if bgr is None:
            print(f"{path}: cannot read")
            continue
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        detections = detector.detect(rgb)
        shown = [d for d in detections.detections
                 if d.confidence >= (detections.detector.thresholds or {}).get(d.class_name, 0.5)]
        result = classify_frame(rgb, shown, people=people)
        folder = args.out or path.parent
        folder.mkdir(parents=True, exist_ok=True)
        (folder / f"{path.stem}.teams.png").write_bytes(png(bgr, result))
        if args.json:
            (folder / f"{path.stem}.teams.json").write_text(result.model_dump_json(indent=2), encoding="utf-8")
        counts = {k.label: k.members for k in result.teams}
        print(f"{path}: {counts}, kits {', '.join(k.colour or '?' for k in result.teams)}, "
              f"separation {result.separation}, {sum(m.uncertain for m in result.members)} uncertain, "
              f"{result.method.masked} masked, {result.elapsed_s:.2f} s")
        for warning in result.warnings:
            print(f"  warning: {warning}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

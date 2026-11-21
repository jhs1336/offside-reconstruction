"""Command line: detect pitch markings in still images.

    uv run python -m backend.vision.calibration.marking_detection <image>... [--out DIR] [--stages] [--json]

Writes ``<name>.markings.png`` (segments and junctions over the frame) for
each image into ``--out`` (default: next to the image). ``--stages`` also
writes ``<name>.stages.png`` with the intermediate masks, and ``--json``
writes the detection as ``<name>.markings.json``.
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import cv2

from .overlay import draw_detection, draw_stages
from .pipeline import detect_markings, run_stages


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m backend.vision.calibration.marking_detection")
    parser.add_argument("images", nargs="+", type=Path)
    parser.add_argument("--out", type=Path, default=None, help="Output folder (default: beside each image).")
    parser.add_argument("--stages", action="store_true", help="Also save the intermediate stages.")
    parser.add_argument("--json", action="store_true", help="Also save the detection as JSON.")
    args = parser.parse_args(argv)

    if args.out is not None:
        args.out.mkdir(parents=True, exist_ok=True)
    failed = 0
    for path in args.images:
        image = cv2.imread(str(path), cv2.IMREAD_COLOR)
        if image is None:
            print(f"{path}: could not read the image", file=sys.stderr)
            failed += 1
            continue
        start = time.perf_counter()
        detection = detect_markings(image)
        elapsed = time.perf_counter() - start
        folder = args.out or path.parent
        stem = path.stem if args.out is None else f"{path.parent.name}_{path.stem}"
        cv2.imwrite(str(folder / f"{stem}.markings.png"), draw_detection(image, detection))
        if args.stages:
            stages, _ = run_stages(image)
            cv2.imwrite(str(folder / f"{stem}.stages.png"), draw_stages(stages))
        if args.json:
            (folder / f"{stem}.markings.json").write_text(detection.model_dump_json(indent=2), encoding="utf-8")
        kinds = {k: sum(j.kind == k for j in detection.junctions) for k in "LTX"}
        notes = f"  [{' '.join(detection.warnings)}]" if detection.warnings else ""
        print(
            f"{path}: {len(detection.segments)} segments, {len(detection.junctions)} junctions "
            f"(L {kinds['L']}, T {kinds['T']}, X {kinds['X']}) in {elapsed * 1000:.0f} ms{notes}"
        )
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())

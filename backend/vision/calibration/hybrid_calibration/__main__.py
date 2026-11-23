"""Command line: calibrate frames automatically.

    uv run python -m backend.vision.calibration.hybrid_calibration IMAGE... [--checkpoint FILE]
        [--out DIR] [--json] [--length M --width M] [--fixed-size] [--device D]

Writes ``<name>.hybrid.png`` (the template drawn through the calibration,
with its confidence) beside each image or into ``--out``, and with
``--json`` the full result as ``<name>.hybrid.json``.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import cv2

from ..models import PitchDimensions
from ..semantic_markings.detector import DEFAULT_CHECKPOINT


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m backend.vision.calibration.hybrid_calibration")
    parser.add_argument("images", type=Path, nargs="+")
    parser.add_argument("--checkpoint", type=Path, default=DEFAULT_CHECKPOINT)
    parser.add_argument("--out", type=Path, default=None, help="Output folder (default: beside each image).")
    parser.add_argument("--json", action="store_true", help="Also write the result as JSON.")
    parser.add_argument("--length", type=float, default=None, help="Pitch length in metres (default 105).")
    parser.add_argument("--width", type=float, default=None, help="Pitch width in metres (default 68).")
    parser.add_argument("--fixed-size", action="store_true",
                        help="Use the pitch size as given instead of measuring it from the frame.")
    parser.add_argument("--device", default=None, help="cuda, xpu or cpu (default: best available)")
    args = parser.parse_args(argv)

    from dataclasses import replace

    from .calibrator import HybridCalibrator
    from .overlay import draw_calibration
    from .pipeline import HybridSettings

    try:
        dims = PitchDimensions(**{k: v for k, v in (("length", args.length), ("width", args.width)) if v is not None})
    except ValueError as exc:
        print(exc, file=sys.stderr)
        return 2
    settings = HybridSettings()
    if args.fixed_size:
        settings = HybridSettings(fit=replace(settings.fit, pitch_size=False))
    try:
        calibrator = HybridCalibrator(args.checkpoint, device=args.device, settings=settings)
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
        cal = calibrator.calibrate(image, dims)
        out_dir = args.out or path.parent
        out_dir.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(out_dir / f"{path.stem}.hybrid.png"), draw_calibration(image, cal))
        if args.json:
            (out_dir / f"{path.stem}.hybrid.json").write_text(cal.model_dump_json(indent=2), encoding="utf-8")
        if cal.status == "ok":
            q = cal.quality
            print(f"{path.name}: {cal.confidence} confidence; {q.markings_seen} markings, "
                  f"uncertainty {q.uncertainty_p90_px:.1f}px, lens k={cal.lens_k:.3f}, "
                  f"pitch {cal.dimensions.length:.1f}x{cal.dimensions.width:.1f}m"
                  f"{' (measured)' if cal.dimensions_measured else ''}; "
                  f"{sum(cal.timings_ms.values()):.0f} ms")
        else:
            print(f"{path.name}: no calibration")
        cam = cal.camera
        if cam is not None and cam.status == "ok":
            x, y, z = cam.pose.position_m
            print(f"  camera: {cam.quality.rating}; focal {cam.intrinsics.focal_px:.0f}px "
                  f"({cam.intrinsics.fov_deg[0]:.1f} deg, +/-{100 * cam.uncertainty.focal_relative:.0f}%, "
                  f"{cam.focal_source}); at x {x:.1f} m, height {y:.1f} m, z {z:.1f} m; pan {cam.pose.pan_deg:.1f}, "
                  f"tilt {cam.pose.tilt_deg:.1f}, roll {cam.pose.roll_deg:.1f} deg; "
                  f"1.8 m vertical +/-{cam.uncertainty.height_px or float('nan'):.1f}px")
            for warning in cam.warnings:
                print(f"    - {warning}")
        for warning in cal.warnings:
            print(f"  - {warning}")
    return status


if __name__ == "__main__":
    raise SystemExit(main())

"""Command line: calibrate and validate frames, and draw the debug image.

    uv run python -m backend.vision.calibration.validation IMAGE... [--points FILE] [--manual]
        [--at U,V ...] [--out DIR] [--checkpoint FILE] [--length M --width M] [--device D]

For each frame: the pitch-plane mapping (homography and lens), the camera,
the field coordinates of some image points (``--at``, default the frame
centre and the middle of its bottom edge), the decision and the
reprojection errors. Writes ``<name>.validation.png`` (the debug image) and
``<name>.validation.json`` beside each image or into ``--out``.

``--points`` is a JSON list of ``{"landmark_id", "u", "v"}`` clicks: the
automatic calibration's corrections, or with ``--manual`` the manual
correspondences. Without the pitch-marking model (or when the automatic
calibration finds nothing) the points are fitted manually, and checked
against the classical detector's lines.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np

from ..models import Correspondence, PitchDimensions
from ..pitch_model import landmark_map
from ..semantic_markings.detector import DEFAULT_CHECKPOINT


def _clicks(path: Path | None, dims: PitchDimensions):
    from ..camera_model.goal_frame import landmark_3d_map
    from .measure import Click

    if path is None:
        return []
    ground, goal = landmark_map(dims), landmark_3d_map(dims)
    out = []
    for p in json.loads(path.read_text(encoding="utf-8")):
        lm = ground.get(p["landmark_id"])
        if lm is not None:
            out.append(Click(p["landmark_id"], float(p["u"]), float(p["v"]), lm.x, 0.0, lm.z))
        elif (g := goal.get(p["landmark_id"])) is not None:
            out.append(Click(p["landmark_id"], float(p["u"]), float(p["v"]), g.x, g.y, g.z))
        else:
            raise ValueError(f"Unknown landmark {p['landmark_id']!r}")
    return out


def _manual(image: np.ndarray, clicks, dims: PitchDimensions, prepared):
    from ..camera_model.refine import Click as CameraClick
    from ..camera_model.solve import camera_for_points
    from ..solver import solve
    from .measure import Mapping
    from .validate import classical_detections, detections_of, validate_manual

    h_img, w_img = image.shape[:2]
    pairs = [Correspondence(landmark_id=c.landmark_id, u=c.u, v=c.v, x=c.x, z=c.z) for c in clicks if c.y == 0]
    fit = solve(pairs, w_img, h_img, dims)
    detections = detections_of(prepared) if prepared is not None else classical_detections(image)
    if fit.status != "ok" or fit.homography_pitch_to_image is None:
        return None, validate_manual(None, dims, w_img, h_img, None, detections, clicks), fit.warnings
    h = np.array(fit.homography_pitch_to_image)
    camera, _ = camera_for_points(h, w_img, h_img, dims, [CameraClick(c.landmark_id, c.u, c.v) for c in clicks])
    mapping = Mapping(h, 0.0, dims, w_img, h_img, camera)
    return mapping, validate_manual(h, dims, w_img, h_img, camera, detections, clicks), fit.warnings


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m backend.vision.calibration.validation")
    parser.add_argument("images", type=Path, nargs="+")
    parser.add_argument("--points", type=Path, default=None, help="JSON list of landmark clicks.")
    parser.add_argument("--manual", action="store_true", help="Fit the points manually instead of correcting.")
    parser.add_argument("--at", action="append", default=[], help="Image point U,V to map to the pitch.")
    parser.add_argument("--out", type=Path, default=None)
    parser.add_argument("--checkpoint", type=Path, default=DEFAULT_CHECKPOINT)
    parser.add_argument("--length", type=float, default=105.0)
    parser.add_argument("--width", type=float, default=68.0)
    parser.add_argument("--device", default=None)
    args = parser.parse_args(argv)

    from ..hybrid_calibration.models import map_image_to_pitch
    from .measure import Mapping
    from .overlay import draw_validation
    from .validate import detections_of, mapping_of, validate_automatic

    dims = PitchDimensions(length=args.length, width=args.width)
    try:
        clicks = _clicks(args.points, dims)
    except (ValueError, KeyError, OSError) as exc:
        print(exc, file=sys.stderr)
        return 2
    calibrator = None
    if not args.manual and args.checkpoint.is_file():
        from ..hybrid_calibration.calibrator import HybridCalibrator

        calibrator = HybridCalibrator(args.checkpoint, device=args.device)
    elif not args.manual:
        print(f"No pitch-marking model at {args.checkpoint}: fitting the points manually.", file=sys.stderr)

    status = 0
    for path in args.images:
        image = cv2.imdecode(np.fromfile(str(path), dtype=np.uint8), cv2.IMREAD_COLOR)
        if image is None:
            print(f"could not read {path}", file=sys.stderr)
            status = 1
            continue
        h_img, w_img = image.shape[:2]
        prepared = calibrator.prepare(image) if calibrator is not None else None
        mapping: Mapping | None = None
        method = "manual"
        notes: list[str] = []
        if prepared is not None:
            from ..camera_model.refine import Click as CameraClick
            from ..hybrid_calibration.calibrator import fit_prepared
            from ..hybrid_calibration.fit import Corrections

            ground = Corrections.of((c.landmark_id, c.u, c.v) for c in clicks if c.y == 0) if clicks else None
            goal = [CameraClick(c.landmark_id, c.u, c.v) for c in clicks if c.y != 0]
            cal = fit_prepared(prepared, dims, calibrator.settings, calibrator.rules, ground, goal_clicks=goal)
            validation = validate_automatic(cal, detections_of(prepared), clicks)
            method = "automatic"
            if cal.status == "ok":
                mapping = mapping_of(cal)
            notes = cal.warnings
        if mapping is None and clicks:
            method = "manual"
            mapping, validation, notes = _manual(image, clicks, dims, prepared)
        elif mapping is None and prepared is None:
            from .validate import failed

            validation = failed("manual", w_img, h_img, "No model and no points: nothing to calibrate from.")

        out_dir = args.out or path.parent
        out_dir.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(out_dir / f"{path.stem}.validation.png"), draw_validation(image, mapping, validation))
        (out_dir / f"{path.stem}.validation.json").write_text(validation.model_dump_json(indent=2), encoding="utf-8")

        a = validation.acceptance
        print(f"{path.name}: {method} calibration, {a.decision.replace('_', ' ')} ({a.basis})")
        if mapping is None:
            for reason in a.reasons:
                print(f"  - {reason}")
            continue
        print("  pitch to image (distort(H [x, z, 1]), lens k = %.4f):" % mapping.lens_k)
        h = mapping.homography / mapping.homography[2, 2]
        for row in h:
            print("    [" + ", ".join(f"{v: .6g}" for v in row) + "]")
        cam = mapping.camera
        if cam is not None and cam.status == "ok":
            x, y, z = cam.pose.position_m
            print(f"  camera: {cam.quality.rating}; focal {cam.intrinsics.focal_px:.0f} px "
                  f"({cam.intrinsics.fov_deg[0]:.1f} deg); at x {x:.1f} m, height {y:.1f} m, z {z:.1f} m; "
                  f"pan {cam.pose.pan_deg:.1f}, tilt {cam.pose.tilt_deg:.1f}, roll {cam.pose.roll_deg:.1f} deg")
        else:
            print("  camera: none recovered")
        points = [tuple(float(v) for v in s.split(",")) for s in args.at] or [(w_img / 2, h_img / 2),
                                                                              (w_img / 2, h_img - 1)]
        field = map_image_to_pitch(mapping.homography, mapping.lens_k, w_img, h_img, np.array(points))
        for (u, v), (fx, fz) in zip(points, field):
            where = "above the horizon" if not np.isfinite(fx) else f"x {fx:.2f} m, z {fz:.2f} m"
            print(f"  image ({u:.0f}, {v:.0f}) -> pitch {where}")
        for label, s in (("landmarks", validation.landmark_stats), ("named lines", validation.line_stats),
                         ("your points", validation.click_stats)):
            if s.count:
                print(f"  {label}: n={s.count}, RMS {s.rms_px:.2f}, median {s.median_px:.2f}, "
                      f"p90 {s.p90_px:.2f}, max {s.max_px:.2f} px")
        if validation.explained_share is not None:
            print(f"  detected paint on a marking {validation.explained_share:.0%}, "
                  f"predicted paint found {validation.predicted_coverage:.0%}")
        if a.reliability is not None:
            r = a.reliability
            print(f"  held-out reliability of '{a.decision}': {r.wrong} of {r.frames} wrong "
                  f"({r.wrong_rate:.1%}, 95% {r.wrong_rate_low:.1%}-{r.wrong_rate_high:.1%})")
        for reason in a.reasons:
            print(f"  - {reason}")
        for note in notes + validation.warnings:
            print(f"  note: {note}")
    return status


if __name__ == "__main__":
    raise SystemExit(main())

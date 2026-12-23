"""Put a stored incident frame's detected people on the pitch and draw them.

    python -m backend.vision.ground_positions data/incidents/<id> [--out DIR] [--json] [--network synthpose-b]

Reads the incident's ``frame.png``, ``detections.json`` and
``calibration.json`` (made in the app), estimates the people's keypoints
and ground positions, and writes ``ground_positions.preview.png`` (rings:
ground positions coloured by confidence; white ticks: the boxes' bottom
centres, for comparison) and, with ``--json``, the result, into the
incident folder or ``--out``. The app's own result is not touched.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import numpy as np

from .networks import NETWORKS, pose_network


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m backend.vision.ground_positions", description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("incident", type=Path, help="an incident folder under data/incidents")
    parser.add_argument("--out", type=Path)
    parser.add_argument("--json", action="store_true", help="also write the result as JSON")
    parser.add_argument("--network", choices=sorted(NETWORKS), help="the pose network (default: the app's)")
    parser.add_argument("--device", help="for synthpose-b only")
    args = parser.parse_args(argv)

    from backend.api.calibration_models import CalibrationRecord
    from backend.api.detection_models import DetectionRecord
    from backend.api.ground_positions import projector_of

    from .frame import locate_frame
    from .overlay import png
    from .pose import PoseEstimator, PoseSettings

    folder = args.incident
    try:
        detections = DetectionRecord.model_validate(json.loads((folder / "detections.json").read_text("utf-8")))
        calibration = CalibrationRecord.model_validate(json.loads((folder / "calibration.json").read_text("utf-8")))
    except FileNotFoundError as exc:
        print(f"{folder}: {exc.filename} is missing; detect and calibrate the frame in the app first.")
        return 1
    bgr = cv2.imdecode(np.fromfile(str(folder / "frame.png"), dtype=np.uint8), cv2.IMREAD_COLOR)
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    network = pose_network(args.network)
    estimator = (PoseEstimator(PoseSettings(device=args.device)) if network.factory is PoseEstimator
                 else network.factory())
    result = locate_frame(rgb, detections.result.detections, projector_of(calibration), estimator)
    out = args.out or folder
    out.mkdir(parents=True, exist_ok=True)
    boxes = {d.id: d.box.as_list() for d in detections.result.detections}
    (out / "ground_positions.preview.png").write_bytes(png(bgr, result, boxes))
    if args.json:
        (out / "ground_positions.preview.json").write_text(result.model_dump_json(indent=2), encoding="utf-8")
    methods: dict[str, int] = {}
    for g in result.positions:
        methods[g.method] = methods.get(g.method, 0) + 1
    print(f"{folder}: {len(result.positions)} people through the {result.projection.kind}; {methods}; "
          f"{result.elapsed_s:.2f} s")
    for w in result.warnings:
        print(f"  warning: {w}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

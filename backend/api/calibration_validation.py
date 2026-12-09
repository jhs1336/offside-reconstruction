"""Validation of the API's calibrations, and their debug image.

Every calibration the API returns or saves, automatic or manual, carries a
:class:`~backend.vision.calibration.validation.CalibrationValidation`: it is
measured against the frame's detections (from the automatic service: the
network and the classical detector when the model is installed, the
classical detector alone when not) and, for an automatic calibration
without corrections, decided by the experiment-tuned acceptance rule.

Saving also writes the debug image (``calibration_debug.png``) next to the
calibration.
"""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

import cv2
import numpy as np

from backend.vision.calibration import PitchDimensions
from backend.vision.calibration.camera_model.models import CameraModel
from backend.vision.calibration.hybrid_calibration.models import HybridCalibration
from backend.vision.calibration.line_colours import LineColourFilter
from backend.vision.calibration.validation import (
    CalibrationValidation,
    Click,
    Detections,
    Mapping,
    validate_automatic,
    validate_manual,
)
from backend.vision.calibration.validation.models import ValidationOverlay
from backend.vision.calibration.validation.overlay import draw_validation

from .automatic_calibration import read_frame
from .calibration_models import CalibrationPoint, CalibrationRecord


def clicks_of(points: Sequence[CalibrationPoint]) -> list[Click]:
    return [Click(p.landmark_id, p.u, p.v, p.x, p.y, p.z) for p in points]


def detections_for(service, key: str, frame: Path, turned: bool = False,
                   line_filter: LineColourFilter | None = None, classical: bool = False) -> Detections | None:
    """The frame's detections from the automatic service (of the chosen
    colours' lines only, with ``line_filter``), or ``None`` when nothing
    could be detected (the validation then uses the clicks only)."""
    try:
        if classical:
            return service.detections(key, frame, turned=turned, line_filter=line_filter, classical_only=True)
        return service.detections(key, frame, turned=turned, line_filter=line_filter)
    except Exception:  # noqa: BLE001 - validation must never stop a calibration
        return None


def automatic_validation(service, key: str, frame: Path, result: HybridCalibration,
                         corrections: Sequence[CalibrationPoint],
                         line_filter: LineColourFilter | None = None, classical: bool = False
                         ) -> CalibrationValidation:
    """``classical``: the classical detector's lines only (a football field,
    where the network is not used)."""
    turned = result.ends != "as_detected"
    detections = (detections_for(service, key, frame, turned, line_filter, classical)
                  if result.status == "ok" else None)
    return validate_automatic(result, detections, clicks_of(corrections))


def manual_validation(service, key: str | None, frame: Path | None, homography: Sequence[Sequence[float]] | None,
                      dims: PitchDimensions, width: int, height: int, camera: CameraModel | None,
                      points: Sequence[CalibrationPoint],
                      line_filter: LineColourFilter | None = None, classical: bool = False) -> CalibrationValidation:
    """``key``/``frame`` are ``None`` for the stateless solve, which has no
    frame to detect lines in."""
    detections = None
    if key is not None and frame is not None and homography is not None:
        detections = detections_for(service, key, frame, line_filter=line_filter, classical=classical)
    h = None if homography is None else np.array(homography)
    return validate_manual(h, dims, width, height, camera, detections, clicks_of(points))


def stored(validation: CalibrationValidation) -> CalibrationValidation:
    """The validation as saved: without the overlay, which is redrawn."""
    return validation.model_copy(update={"overlay": ValidationOverlay()})


def record_mapping(record: CalibrationRecord) -> Mapping:
    return Mapping(np.array(record.homography_pitch_to_image), record.lens_k, record.dimensions,
                   record.frame.width, record.frame.height, record.camera)


def debug_png(frame: Path, mapping: Mapping | None, validation: CalibrationValidation) -> bytes:
    """The debug image (see ``validation.overlay``) as PNG bytes."""
    image = draw_validation(read_frame(frame), mapping, validation)
    ok, data = cv2.imencode(".png", image)
    if not ok:
        raise OSError("Could not encode the debug image.")
    return data.tobytes()

"""Validate a calibration: measure it against the frame and decide.

:func:`validate` takes any calibration as a :class:`~.measure.Mapping`, the
frame's detections and the user's clicks; :func:`validate_automatic` and
:func:`validate_manual` build those from the two kinds of result. The
detections come from the automatic calibration's prepared frame
(:func:`detections_of`) or, without the network, from the classical
detector alone (:func:`classical_detections`), so a manual calibration can
be checked against the painted lines even when the model is not installed.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import TYPE_CHECKING

import numpy as np

from ..camera_model.models import CameraModel
from ..marking_detection import DEFAULT_SETTINGS as CLASSICAL_DEFAULTS
from ..marking_detection import DetectionSettings, run_stages
from ..models import PitchDimensions
from .acceptance import AcceptanceRule, decide, features_of
from .measure import EXPLAINED_PX, Click, Detections, Mapping, Measurements, measure
from .models import CalibrationValidation, ValidationOverlay

if TYPE_CHECKING:
    from ..hybrid_calibration.calibrator import PreparedFrame
    from ..hybrid_calibration.models import HybridCalibration

#: Merge cell for classical points when there is no prepared frame (px at
#: 960 wide), as the hybrid's evidence does.
CELL_PX = 3.0


def detections_of(frame: PreparedFrame) -> Detections:
    """The detections an automatic calibration's prepared frame holds."""
    ev = frame.evidence
    return Detections(line_points=ev.points, line_probs=ev.probs, segments=frame.segments,
                      keypoints=tuple(frame.detection.keypoints), field=frame.field)


def classical_detections(bgr: np.ndarray, settings: DetectionSettings = CLASSICAL_DEFAULTS) -> Detections:
    """Line points and segments from the classical detector alone (no
    network, so no names or landmarks)."""
    from ..hybrid_calibration.evidence import REFERENCE_WIDTH, centreline_points, merge_cells

    stages, scale = run_stages(bgr, settings)
    points, orient = centreline_points(stages, scale)
    merged, _, _ = merge_cells(points, orient, CELL_PX * bgr.shape[1] / REFERENCE_WIDTH)
    segments = (np.asarray(stages.segments, dtype=np.float64).reshape(-1, 4) + 0.5) * scale
    return Detections(line_points=merged, segments=segments, field=stages.field)


def _overlay(m: Measurements) -> ValidationOverlay:
    return ValidationOverlay(detected_segments=m.segments, line_residuals=m.vectors,
                             unexplained_points=m.unexplained, world_grid=m.grid, grid_labels=m.labels)


def validate(mapping: Mapping, detections: Detections | None, clicks: Sequence[Click] = (), *,
             method: str, automatic: HybridCalibration | None = None, corrected: bool = False,
             rule: AcceptanceRule | None = None) -> CalibrationValidation:
    """Measure the calibration and decide whether it may be accepted.

    The acceptance rule decides only for an automatic calibration without
    corrections; otherwise its checks are shown as advice and the user
    decides (``basis="user"``)."""
    m = measure(mapping, detections, clicks)
    features = features_of(m, automatic, mapping)
    acceptance = decide(features, rule, by_rule=method == "automatic" and not corrected and automatic is not None,
                        width=mapping.width)
    warnings = []
    if detections is None:
        warnings.append("The frame's pitch lines could not be detected, so the calibration is checked against "
                        "your points only.")
    elif detections.line_probs is None:
        warnings.append("Without the pitch-marking model the detected lines have no names: the calibration is "
                        "checked against where paint is, not against which marking it is.")
    return CalibrationValidation(
        method=method,
        evidence="clicks_only" if detections is None else detections.source,
        image_width=mapping.width,
        image_height=mapping.height,
        acceptance=acceptance,
        landmarks=m.landmarks,
        landmark_stats=m.landmark_stats,
        click_stats=m.click_stats,
        lines=m.lines,
        line_stats=m.line_stats,
        any_line_stats=m.any_line_stats,
        explained_share=m.explained_share,
        explained_px=EXPLAINED_PX * mapping.scale,
        predicted_coverage=m.predicted_coverage,
        uncertainty_p90_px=None if automatic is None or automatic.quality is None
        else automatic.quality.uncertainty_p90_px,
        overlay=_overlay(m),
        warnings=warnings,
    )


def failed(method: str, width: int, height: int, reason: str) -> CalibrationValidation:
    """The validation of a frame with no calibration: manual work is needed."""
    from .models import Acceptance

    return CalibrationValidation(
        method=method, evidence="clicks_only", image_width=width, image_height=height,
        acceptance=Acceptance(decision="failed", basis="rule" if method == "automatic" else "user",
                              reasons=[reason]))


def mapping_of(automatic: HybridCalibration) -> Mapping:
    if automatic.status != "ok" or automatic.homography_pitch_to_image is None or automatic.dimensions is None:
        raise ValueError("The calibration has no mapping.")
    return Mapping(np.array(automatic.homography_pitch_to_image), automatic.lens_k, automatic.dimensions,
                   automatic.image_width, automatic.image_height, automatic.camera)


def validate_automatic(automatic: HybridCalibration, detections: Detections | None, clicks: Sequence[Click] = (),
                       rule: AcceptanceRule | None = None) -> CalibrationValidation:
    """Validate an automatic calibration (``clicks`` are its corrections)."""
    if automatic.status != "ok":
        return failed("automatic", automatic.image_width, automatic.image_height,
                      "No calibration was found automatically: too few pitch markings were recognised. "
                      "Calibrate this frame by clicking landmarks.")
    return validate(mapping_of(automatic), detections, clicks, method="automatic", automatic=automatic,
                    corrected=len(clicks) > 0, rule=rule)


def validate_manual(homography: np.ndarray | None, dims: PitchDimensions, width: int, height: int,
                    camera: CameraModel | None, detections: Detections | None, clicks: Sequence[Click]
                    ) -> CalibrationValidation:
    """Validate a manual calibration (a plain homography, no lens)."""
    if homography is None:
        return failed("manual", width, height,
                      "Place at least four ground landmarks, spread over the frame, to fit the pitch.")
    return validate(Mapping(np.asarray(homography, dtype=np.float64), 0.0, dims, width, height, camera),
                    detections, clicks, method="manual")

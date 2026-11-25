"""Calibration validation: check any calibration against its frame.

Every calibration, automatic or manual, is measured against what the
detectors found in the frame (``measure``): detected landmarks, detected
line points and the user's clicks against where the calibration puts them,
and how much of the detected and of the predicted paint the other explains.
An experiment-tuned rule (``acceptance``) decides whether an automatic
calibration may be accepted without a person checking it; otherwise the
user is asked to review and correct it. ``overlay`` draws the debug image:
detected lines, predicted lines, landmarks, the world grid and residuals.

Command line: ``python -m backend.vision.calibration.validation IMAGE...``.
"""

from .acceptance import DEFAULT_RULE, RELIABILITY, AcceptanceRule, decide, features_of, passes
from .measure import Click, Detections, Mapping, measure
from .models import CalibrationValidation
from .validate import (
    classical_detections,
    detections_of,
    failed,
    mapping_of,
    validate,
    validate_automatic,
    validate_manual,
)

__all__ = [
    "DEFAULT_RULE",
    "RELIABILITY",
    "AcceptanceRule",
    "CalibrationValidation",
    "Click",
    "Detections",
    "Mapping",
    "classical_detections",
    "decide",
    "detections_of",
    "failed",
    "features_of",
    "mapping_of",
    "measure",
    "passes",
    "validate",
    "validate_automatic",
    "validate_manual",
]

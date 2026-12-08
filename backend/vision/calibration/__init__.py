"""Pitch calibration: map image pixels on the pitch plane to pitch metres.

Manual calibration first: the user matches clicked image points to named
pitch landmarks, and may draw over straight painted lines and name them
(``straight_lines``); :func:`solve` fits ``H_image_to_pitch`` to both.
"""

from .models import (
    CalibrationFit,
    CalibrationQuality,
    Correspondence,
    Landmark,
    LineCorrespondence,
    LineResidual,
    Marking,
    PitchDimensions,
    PitchKnowledge,
    PitchLine,
    PointResidual,
    ProjectedLandmark,
    ProjectedMarking,
)
from .pitch_model import DEFAULT_PITCH, landmark_map, landmarks, markings, straight_line_map, straight_lines
from .solver import MIN_POINTS, ROBUST_MIN_POINTS, outlier_threshold_px, solve

__all__ = [
    "CalibrationFit",
    "CalibrationQuality",
    "Correspondence",
    "DEFAULT_PITCH",
    "Landmark",
    "LineCorrespondence",
    "LineResidual",
    "MIN_POINTS",
    "Marking",
    "PitchDimensions",
    "PitchKnowledge",
    "PitchLine",
    "PointResidual",
    "ProjectedLandmark",
    "ProjectedMarking",
    "ROBUST_MIN_POINTS",
    "landmark_map",
    "landmarks",
    "markings",
    "outlier_threshold_px",
    "solve",
    "straight_line_map",
    "straight_lines",
]

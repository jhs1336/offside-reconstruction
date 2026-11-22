"""Hybrid automatic pitch calibration.

Classical image processing (``marking_detection``) finds the painted lines
to sub-pixel precision; the learned semantic network (``semantic_markings``)
says which marking each line pixel belongs to. The named pixels are fitted
to the pitch template as a homography plus lens distortion and pitch size
(``fit``), starting from several independent guesses (``hypotheses``), and
the result is checked against evidence the fit can verify itself and rated
``high``, ``medium`` or ``low`` confidence (``verify``, ``calibrator``).

Not yet connected to the API or the UI; manual calibration is unchanged.
"""

from .calibrator import ConfidenceRules, HybridCalibrator, calibrate_from, describe, project_template, rate
from .fit import FitSettings
from .lens import Lens
from .models import HybridCalibration, HybridQuality, MarkingEvidence, image_to_pitch, pitch_to_image
from .pipeline import HybridSettings, fit_frame

__all__ = [
    "ConfidenceRules",
    "FitSettings",
    "HybridCalibration",
    "HybridCalibrator",
    "HybridQuality",
    "HybridSettings",
    "Lens",
    "MarkingEvidence",
    "calibrate_from",
    "describe",
    "fit_frame",
    "image_to_pitch",
    "pitch_to_image",
    "project_template",
    "rate",
]

"""Hybrid automatic pitch calibration.

Classical image processing (``marking_detection``) finds the painted lines
to sub-pixel precision; the learned semantic network (``semantic_markings``)
says which marking each line pixel belongs to. The named pixels are fitted
to the pitch template as a homography plus lens distortion and pitch size
(``fit``), starting from several independent guesses (``hypotheses``), and
the result is checked against evidence the fit can verify itself and rated
``high``, ``medium`` or ``low`` confidence (``verify``, ``calibrator``).

A user can correct a result by clicking landmarks on the frame
(``Corrections``); the frame is then refitted with the clicks as
constraints. The API's calibration routes use this package through
``backend.api.automatic_calibration``.

The names below load on first use, so importing the result models
(``hybrid_calibration.models``) does not load PyTorch.
"""

from __future__ import annotations

import importlib
from typing import TYPE_CHECKING, Any

_EXPORTS = {
    "ConfidenceRules": "calibrator",
    "HybridCalibrator": "calibrator",
    "PreparedFrame": "calibrator",
    "calibrate_from": "calibrator",
    "describe": "calibrator",
    "fit_prepared": "calibrator",
    "prepare_from": "calibrator",
    "project_template": "calibrator",
    "rate": "calibrator",
    "Corrections": "fit",
    "FitSettings": "fit",
    "Lens": "lens",
    "CorrectionResidual": "models",
    "HybridCalibration": "models",
    "HybridQuality": "models",
    "MarkingEvidence": "models",
    "image_to_pitch": "models",
    "map_image_to_pitch": "models",
    "map_pitch_to_image": "models",
    "pitch_to_image": "models",
    "HybridSettings": "pipeline",
    "fit_frame": "pipeline",
}

__all__ = [
    "ConfidenceRules",
    "CorrectionResidual",
    "Corrections",
    "FitSettings",
    "HybridCalibration",
    "HybridCalibrator",
    "HybridQuality",
    "HybridSettings",
    "Lens",
    "MarkingEvidence",
    "PreparedFrame",
    "calibrate_from",
    "describe",
    "fit_frame",
    "fit_prepared",
    "image_to_pitch",
    "map_image_to_pitch",
    "map_pitch_to_image",
    "pitch_to_image",
    "prepare_from",
    "project_template",
    "rate",
]

if TYPE_CHECKING:
    from .calibrator import (
        ConfidenceRules,
        HybridCalibrator,
        PreparedFrame,
        calibrate_from,
        describe,
        fit_prepared,
        prepare_from,
        project_template,
        rate,
    )
    from .fit import Corrections, FitSettings
    from .lens import Lens
    from .models import (
        CorrectionResidual,
        HybridCalibration,
        HybridQuality,
        MarkingEvidence,
        image_to_pitch,
        map_image_to_pitch,
        map_pitch_to_image,
        pitch_to_image,
    )
    from .pipeline import HybridSettings, fit_frame


def __getattr__(name: str) -> Any:
    module = _EXPORTS.get(name)
    if module is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    return getattr(importlib.import_module(f".{module}", __name__), name)

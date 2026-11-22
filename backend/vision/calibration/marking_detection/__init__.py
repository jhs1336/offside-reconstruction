"""Automatic pitch-marking detection.

Classical image processing finds candidate line segments and junctions with
no knowledge of which pitch line each one is. Naming the candidates and
matching them to the pitch template are separate steps.
"""

from .models import DEFAULT_SETTINGS, DetectionSettings, Junction, LineSegment, MarkingDetection
from .pipeline import Stages, detect_markings, run_stages

__all__ = [
    "DEFAULT_SETTINGS",
    "DetectionSettings",
    "Junction",
    "LineSegment",
    "MarkingDetection",
    "Stages",
    "detect_markings",
    "run_stages",
]

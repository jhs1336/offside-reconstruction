"""Learned semantic pitch-marking detection.

A network trained on SoccerNet camera-calibration annotations names what it
sees in template terms: each line by its marking (touchlines, goal lines,
halfway line, every edge of the penalty and goal areas, centre circle,
penalty arcs, goal posts and crossbars) and each landmark by its template
ID, so detections match the pitch template directly. See ``classes`` for
the vocabulary and the experiment write-up in ``docs/experiments`` for how
it was trained and how well it works.

This is separate from the classical detector in ``marking_detection``. The
API uses both through ``hybrid_calibration``, not this package on its own.
"""

from .classes import KEYPOINT_CLASSES, KEYPOINT_IDS, LINE_CLASSES, LINE_IDS
from .decode import DecodeSettings
from .detector import DEFAULT_CHECKPOINT, SemanticMarkingDetector, calibrate, correspondences
from .models import SemanticDetection, SemanticKeypoint, SemanticLine

__all__ = [
    "DEFAULT_CHECKPOINT",
    "DecodeSettings",
    "KEYPOINT_CLASSES",
    "KEYPOINT_IDS",
    "LINE_CLASSES",
    "LINE_IDS",
    "SemanticDetection",
    "SemanticKeypoint",
    "SemanticLine",
    "SemanticMarkingDetector",
    "calibrate",
    "correspondences",
]

"""The pitch's end-for-end symmetry, and choosing the end.

The pitch looks the same turned half a turn about the vertical through the
centre spot: ``(x, z) -> (L - x, W - z)``. Every marking and landmark has a
twin under the turn (the left penalty area's top edge becomes the right
one's bottom edge, the top-left corner the bottom-right one), so a view
that shows neither the halfway line nor anything else asymmetric (a view
from behind a goal, say) cannot tell the two ends apart from the markings.
The semantic network then names one end by habit.

Renaming every detection by its twin (:func:`turned_detection`,
:func:`turned_evidence`) turns the calibration end for end without changing
anything else, so the same fit runs on it. A mirror (left <-> right only)
is not a symmetry of the view: it would put the camera under the pitch.

:func:`choose_end` picks between a calibration and its turned twin with the
one cue that can: where other frames of the same camera put it.
"""

from __future__ import annotations

from functools import cache

import numpy as np

from ..hybrid_calibration.evidence import Evidence
from ..models import PitchDimensions
from ..semantic_markings.classes import LINE_IDS
from ..semantic_markings.models import SemanticDetection

_SWAP = {"left": "right", "right": "left", "top": "bottom", "bottom": "top"}


def turned(name: str) -> str:
    """The marking, landmark or line class a half turn of the pitch turns
    ``name`` into (``corner_top_left`` -> ``corner_bottom_right``)."""
    return "_".join(_SWAP.get(token, token) for token in name.split("_"))


@cache
def _line_permutation() -> np.ndarray:
    index = {name: i for i, name in enumerate(LINE_IDS)}
    return np.array([index[turned(name)] for name in LINE_IDS])


def turned_detection(detection: SemanticDetection) -> SemanticDetection:
    """The network's detection with every name replaced by its twin."""
    keypoints = [kp.model_copy(update={"landmark_id": turned(kp.landmark_id)}) for kp in detection.keypoints]
    lines = [ln.model_copy(update={"class_id": turned(ln.class_id),
                                   "marking_id": None if ln.marking_id is None else turned(ln.marking_id)})
             for ln in detection.lines]
    return detection.model_copy(update={"keypoints": keypoints, "lines": lines})


def turned_evidence(ev: Evidence) -> Evidence:
    """Classical evidence whose names (heatmap values per class) are
    replaced by their twins'."""
    return Evidence(ev.points, ev.normals, ev.probs[:, _line_permutation()], ev.counts)


def half_turn(dims: PitchDimensions) -> np.ndarray:
    """``(x, z, 1) -> (L - x, W - z, 1)`` as a 3x3 matrix."""
    return np.array([[-1.0, 0.0, dims.length], [0.0, -1.0, dims.width], [0.0, 0.0, 1.0]])


def turned_homography(h_pitch_to_image: np.ndarray, dims: PitchDimensions) -> np.ndarray:
    """The same view with the pitch turned end for end."""
    return np.asarray(h_pitch_to_image, dtype=np.float64) @ half_turn(dims)


def turned_position(position_m: np.ndarray, dims: PitchDimensions) -> np.ndarray:
    """A world point (``x``, height, ``z``) after the half turn."""
    p = np.asarray(position_m, dtype=np.float64)
    return np.array([dims.length - p[0], p[1], dims.width - p[2]])


#: The turned twin is chosen when it puts the camera this much nearer the
#: position from other frames (m), and within ``PRIOR_REACH_M`` of it.
PRIOR_MARGIN_M = 10.0
PRIOR_REACH_M = 15.0


def choose_end(position_m: np.ndarray, dims: PitchDimensions, prior_m: np.ndarray | None) -> bool:
    """True when the calibration should be turned end for end: its turned
    twin puts the camera near where other frames of the same camera put it
    (``prior_m``), and the calibration as it stands does not."""
    if prior_m is None:
        return False
    prior_m = np.asarray(prior_m, dtype=np.float64)
    here = float(np.linalg.norm(np.asarray(position_m) - prior_m))
    there = float(np.linalg.norm(turned_position(position_m, dims) - prior_m))
    return there <= PRIOR_REACH_M and there + PRIOR_MARGIN_M < here

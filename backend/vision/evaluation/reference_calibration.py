"""The calibration that best fits a frame's own annotations: a ceiling.

SoccerNet gives annotated line polylines, not calibrations, and the
annotations carry clicking error of a few pixels. Scoring any calibration
against them (``semantic_metrics.CalibrationScore``) therefore cannot reach
100%, and it is useful to know how close to the ceiling a method gets.

:func:`annotation_fit` fits the hybrid's own model (homography plus one
radial lens coefficient) directly to the annotated points of every ground
marking of the frame, robustly. Only the annotated *points* are used, not
the chords between them: most straight lines are annotated by their two end
points, and on a lens-bent line the chord between them is off the paint.
The result is what this calibration model (including the fitted pitch size)
can do with perfect detection and naming; scored with the same metric, it
is the ceiling for the hybrid.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from backend.vision.calibration.hybrid_calibration.evidence import Evidence
from backend.vision.calibration.hybrid_calibration.fit import FitResult, FitSettings, refine
from backend.vision.calibration.hybrid_calibration.hypotheses import network_hypothesis
from backend.vision.calibration.hybrid_calibration.lens import distort
from backend.vision.calibration.models import PitchDimensions
from backend.vision.calibration.pitch_model import DEFAULT_PITCH
from backend.vision.calibration.semantic_markings.classes import LINE_BY_ID, LINE_IDS
from backend.vision.calibration.semantic_markings.labels import SemanticLabels
from backend.vision.calibration.semantic_markings.models import SemanticDetection, SemanticKeypoint

#: Annotated points are trusted only this far from the starting fit (px at
#: 960 wide), shrinking per round.
GATES_PX = (40.0, 20.0, 10.0)
ANNOTATION_SETTINGS = FitSettings(mirror_names=False, gates_px=GATES_PX, orientation_tol_deg=90.0,
                                  min_class_points=0, extent_margin_m=3.0, robust_scale=2.0)


@dataclass(frozen=True)
class AnnotationFit:
    homography: np.ndarray
    k: float
    dimensions: PitchDimensions
    #: Share of annotated points the fit kept.
    share: float

    def distortion(self, width: int, height: int):
        return (lambda p: distort(p, self.k, width, height)) if self.k else None


def _points(truth: SemanticLabels) -> Evidence | None:
    points, normals, classes = [], [], []
    for name, poly in truth.lines.items():
        if LINE_BY_ID[name].kind == "goal_frame" or len(poly) < 2:
            continue
        for i, p in enumerate(poly):
            a, b = poly[max(i - 1, 0)], poly[min(i + 1, len(poly) - 1)]
            d = (b - a) / max(float(np.hypot(*(b - a))), 1e-9)
            points.append(p)
            normals.append((-d[1], d[0]))
            classes.append(LINE_IDS.index(name))
    if not points:
        return None
    probs = np.zeros((len(classes), len(LINE_IDS)), dtype=np.float32)
    probs[np.arange(len(classes)), classes] = 1.0
    return Evidence(np.array(points, dtype=np.float64), np.array(normals), probs, np.ones(len(classes), np.int64))


def annotation_fit(truth: SemanticLabels, width: int, height: int, start: np.ndarray | None = None,
                   dims: PitchDimensions = DEFAULT_PITCH) -> AnnotationFit | None:
    """Best fit of homography and lens to the annotated points, starting
    from the annotated landmarks when four or more are usable, else from
    ``start``. ``None`` when neither gives a start or the fit fails."""
    ev = _points(truth)
    if ev is None:
        return None
    empty = SemanticDetection(model="annotations", image_width=width, image_height=height, input_width=width,
                              input_height=height)
    landmarks = [SemanticKeypoint(landmark_id=k, u=float(p[0]), v=float(p[1]), confidence=1.0)
                 for k, p in truth.keypoints.items()]
    h0 = network_hypothesis(empty.model_copy(update={"keypoints": landmarks}), dims)
    if h0 is None:
        h0 = start
    if h0 is None:
        return None
    fit: FitResult | None = refine(h0, ev, empty, ANNOTATION_SETTINGS, dims)
    if fit is None:
        return None
    return AnnotationFit(fit.homography, fit.k, fit.dimensions, float((fit.assignment.classes >= 0).mean()))

"""The camera that best fits a frame's own annotations: a ceiling for 3D.

As ``reference_calibration`` does for the ground, this fits the camera
model (``camera_model``: focal length, pose, lens, pitch size) directly to
the annotated points of every ground marking *and* to the annotated goal
posts and crossbars. Scored with ``camera_metrics``, it is what the camera
model reaches with perfect detection and naming, so annotation error and
the model's own limits (a centred principal point, one lens coefficient)
show up here, not in the comparison of methods.
"""

from __future__ import annotations

import numpy as np

from backend.vision.calibration.camera_model.camera import Camera
from backend.vision.calibration.camera_model.models import camera_of
from backend.vision.calibration.camera_model.refine import CameraSettings
from backend.vision.calibration.camera_model.solve import camera_for_hybrid
from backend.vision.calibration.hybrid_calibration.fit import FitResult, refine
from backend.vision.calibration.hybrid_calibration.hypotheses import network_hypothesis
from backend.vision.calibration.models import PitchDimensions
from backend.vision.calibration.pitch_model import DEFAULT_PITCH
from backend.vision.calibration.semantic_markings.classes import LINE_BY_ID
from backend.vision.calibration.semantic_markings.labels import SemanticLabels
from backend.vision.calibration.semantic_markings.models import SemanticDetection, SemanticKeypoint, SemanticLine

from .reference_calibration import ANNOTATION_SETTINGS, _points

#: The annotations' own gates (they are a few pixels off at worst) and the
#: goal lines' sigma: annotated as precisely as the ground lines.
CEILING_SETTINGS = CameraSettings(ground=ANNOTATION_SETTINGS, gates_px=(10.0, 10.0), goal_gate_px=10.0,
                                  goal_sigma_px=1.0)


def annotation_camera(truth: SemanticLabels, width: int, height: int, start: FitResult | np.ndarray | None = None,
                      dims: PitchDimensions = DEFAULT_PITCH,
                      settings: CameraSettings = CEILING_SETTINGS) -> tuple[Camera | None, PitchDimensions]:
    """The camera fitted to the annotations, starting from the ground fit
    to them (four annotated landmarks, else ``start``: a fit or a ground
    homography). ``None`` when there is no start or no camera fits."""
    ev = _points(truth)
    if ev is None:
        return None, dims
    lines = [SemanticLine(class_id=k, kind="goal_frame", marking_id=None, edge=None,
                          points=[tuple(map(float, p)) for p in v], confidence=1.0)
             for k, v in truth.lines.items() if LINE_BY_ID[k].kind == "goal_frame" and len(v) >= 2]
    keypoints = [SemanticKeypoint(landmark_id=k, u=float(p[0]), v=float(p[1]), confidence=1.0)
                 for k, p in truth.keypoints.items()]
    detection = SemanticDetection(model="annotations", image_width=width, image_height=height, input_width=width,
                                  input_height=height, keypoints=keypoints, lines=lines)
    h0 = network_hypothesis(detection, dims)
    if h0 is None and start is not None:
        h0 = start.homography if isinstance(start, FitResult) else np.asarray(start, dtype=np.float64)
    if h0 is None:
        return None, dims
    fit = refine(h0, ev, detection.model_copy(update={"lines": []}), ANNOTATION_SETTINGS, dims)
    if fit is None:
        return None, dims
    model, camera_fit = camera_for_hybrid(fit, dims, detection, ev, settings=settings)
    if model.status != "ok" or camera_fit is None:
        return None, dims
    return camera_of(model), camera_fit.dimensions

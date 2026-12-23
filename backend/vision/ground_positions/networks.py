"""Which pose network gives ground positions their keypoints.

Two can, and each comes with its own settings, because each puts its
points in slightly different places and is sure of them on its own scale:

- ``synthpose-b``: SynthPose ViTPose-B (``pose.PoseEstimator``), seven points
  a foot;
- ``rtmpose-l-halpe26``: RTMPose-l, the network of the 2D body landmarks
  (``backend.vision.pose``), four points a foot: ankle, heel, big and small toe.

Both give their keypoints in SynthPose's layout (``skeleton.KEYPOINTS``), the
points a network does not have left unseen, so everything after them, and
every saved record, is the same for both. A record names its network, and
:func:`contact_for` and :func:`temporal_for` give that network's settings:
records made with one stay right after switching to the other.

**To switch:** ``DEFAULT_NETWORK`` here, or the environment variable
``OFFSIDE_GROUND_POSE`` for one run of the backend. The comparison is in
docs/experiments/ground-positions.md.
"""

from __future__ import annotations

import os
from collections.abc import Callable
from dataclasses import dataclass, replace

import numpy as np

from .contact import DEFAULT_CONTACT, MEASURED_ERRORS, ContactSettings, MethodError
from .models import PoseModelInfo
from .pose import PoseEstimator
from .skeleton import FLAT_HEIGHT_M, FOOT_POINTS, INDEX, KEYPOINTS
from .temporal import DEFAULT_TEMPORAL, TemporalSettings

RTMPOSE = "rtmpose-l-halpe26"
RTMPOSE_ARCHITECTURE = "RTMPose-l (Halpe-26)"
#: RTMPose's points at least this sure count as seen (``ContactSettings.visible``).
RTMPOSE_VISIBLE = 0.4
#: A foot point this far (share of the box height) from the middle of its foot's
#: other points is not on that foot: 99% are within 0.11.
STRAY_FOOT = 0.2


def drop_stray_feet(points: np.ndarray, boxes: np.ndarray, visible: float = RTMPOSE_VISIBLE) -> np.ndarray:
    """``points`` ``(N, 52, 3)`` with foot points far from the rest of their
    foot marked unseen. RTMPose finds a point's column and row separately, so
    now and then (0.4% of GSR people) one lands right in one and far off in the
    other, a toe above the head, say, and still looks sure; averaged in, it
    moves the person by up to a metre. Of two points far apart, the surer stays."""
    points = np.array(points, np.float64)
    heights = np.asarray(boxes, np.float64).reshape(-1, 4)
    for person, height in zip(points, heights[:, 3] - heights[:, 1]):
        for names in FOOT_POINTS.values():
            at = np.array([INDEX[n] for n in names])
            seen = at[person[at, 2] >= visible]
            if len(seen) < 2:
                continue
            centre = person[seen[np.argmax(person[seen, 2])], :2] if len(seen) == 2 else np.median(person[seen, :2], axis=0)
            limit = STRAY_FOOT * height * (2 if len(seen) == 2 else 1)
            person[seen[np.linalg.norm(person[seen, :2] - centre, axis=1) > limit], 2] = 0.0
    return points


class RtmPoseEstimator:
    """RTMPose-l on person boxes, as ``PoseEstimator`` gives them. Loads on
    first use."""

    def __init__(self) -> None:
        self._model = None

    def load(self) -> None:
        if self._model is None:
            from ..pose.estimators import load_model

            model = load_model(RTMPOSE)
            model.load()
            self._model = model

    @property
    def info(self) -> PoseModelInfo:
        self.load()
        spec = self._model.spec
        width, height = spec.input_size
        return PoseModelInfo(
            architecture=RTMPOSE_ARCHITECTURE, weights=spec.weights, trained_on=spec.trained_on,
            input_size=(height, width), device=self._model.device_name, half_precision=False,
            flip_test=self._model.flip, keypoints=list(KEYPOINTS))

    def estimate(self, image_rgb: np.ndarray, boxes: np.ndarray) -> np.ndarray:
        """Keypoints of the people in ``boxes``: ``(N, 52, 3)`` of ``u, v,
        confidence`` in SynthPose's layout, without stray foot points."""
        from ..pose.landmarks import in_synthpose_layout, to_landmarks

        self.load()
        points = self._model.estimate(image_rgb, boxes)
        return drop_stray_feet(in_synthpose_layout(to_landmarks(points, self._model.spec.keypoints)[0]), boxes)


#: RTMPose's foot points: where COCO-WholeBody's annotators put them (ankle
#: 8 cm up, heel and toes 2 cm), plus how much higher the network does at
#: broadcast size (2.5, 1.8, 1.0 and 1.3 cm, median).
RTMPOSE_FLAT_HEIGHT_M = {
    **FLAT_HEIGHT_M, "L_Ankle": 0.105, "R_Ankle": 0.105, "l_calc": 0.04, "r_calc": 0.04,
    "l_big_toe": 0.03, "r_big_toe": 0.03, "l_5meta": 0.03, "r_5meta": 0.03,
}


# RTMPose's settings were chosen on nine GSR ``valid`` clips: seen at 0.4 (more
# people with both feet than SynthPose at 0.5, and no noisier), and the hips'
# height and error, as it puts them 4 cm lower. Its other errors are the same as
# SynthPose's within the measurement, so those are shared. It sees the body rise a
# little less in a jump: at 0.3 m it missed two headers of ``valid`` that 0.27 m
# finds, with no false one added there.


@dataclass(frozen=True)
class PoseNetwork:
    name: str
    architecture: str
    factory: Callable[[], object]
    contact: ContactSettings
    temporal: TemporalSettings
    #: The package it runs on.
    needs: str


NETWORKS: dict[str, PoseNetwork] = {n.name: n for n in (
    PoseNetwork("synthpose-b", "ViTPose-B (SynthPose)", PoseEstimator, DEFAULT_CONTACT, DEFAULT_TEMPORAL,
                "transformers"),
    PoseNetwork(RTMPOSE, RTMPOSE_ARCHITECTURE, RtmPoseEstimator,
                replace(DEFAULT_CONTACT, visible=RTMPOSE_VISIBLE, flat_height_m=RTMPOSE_FLAT_HEIGHT_M, hip_height_m=0.85,
                        errors={**MEASURED_ERRORS, "hips": MethodError(0.0203, 0.166)}),
                replace(DEFAULT_TEMPORAL, body_rise_m=0.27), "onnxruntime"),
)}
#: ``"synthpose-b"`` goes back to the network used before 2026-12-22.
DEFAULT_NETWORK = RTMPOSE
SWITCH = "OFFSIDE_GROUND_POSE"


def pose_network(name: str | None = None) -> PoseNetwork:
    """The network ``name``, else the one the environment asks for, else the
    default."""
    name = name or os.environ.get(SWITCH) or DEFAULT_NETWORK
    if name not in NETWORKS:
        raise ValueError(f"Unknown pose network {name!r} for ground positions; choose from {', '.join(NETWORKS)}.")
    return NETWORKS[name]


def contact_for(info: PoseModelInfo) -> ContactSettings:
    """The contact settings of the network that made these keypoints."""
    return next((n.contact for n in NETWORKS.values() if n.architecture == info.architecture), DEFAULT_CONTACT)


def temporal_for(info: PoseModelInfo) -> TemporalSettings:
    """The along-track settings of the network that made these keypoints."""
    return next((n.temporal for n in NETWORKS.values() if n.architecture == info.architecture), DEFAULT_TEMPORAL)

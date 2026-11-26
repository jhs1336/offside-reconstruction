"""Detection of people (players, goalkeepers, referees, others) and the ball
in a single frame.

``PlayerDetector`` is the interface; ``RFDetrDetector`` implements it with
RF-DETR. Results (``FrameDetections``) hold, per detection, a box, a score,
a class and an optional mask, all in the original frame's pixels.
``overlay`` draws them for debugging.

Command line: ``python -m backend.vision.detection IMAGE...``.
"""

from .classes import DETECTION_CLASSES, PERSON_CLASSES, ROLE_CLASSES, DetectionClass, class_map
from .detector import (
    ROLE_CHECKPOINT,
    ModelSpec,
    PlayerDetector,
    RFDetrDetector,
    RFDetrSettings,
    attach_masks,
    default_settings,
    pretrained_settings,
    role_settings,
)
from .masks import decode as decode_mask
from .masks import encode as encode_mask
from .models import (
    BoundingBox,
    Detection,
    DetectorInfo,
    FrameDetections,
    ImageInfo,
    ModelInfo,
    SegmentationMask,
)

__all__ = [
    "DETECTION_CLASSES",
    "PERSON_CLASSES",
    "ROLE_CHECKPOINT",
    "ROLE_CLASSES",
    "BoundingBox",
    "Detection",
    "DetectionClass",
    "DetectorInfo",
    "FrameDetections",
    "ImageInfo",
    "ModelInfo",
    "ModelSpec",
    "PlayerDetector",
    "RFDetrDetector",
    "RFDetrSettings",
    "SegmentationMask",
    "attach_masks",
    "class_map",
    "decode_mask",
    "default_settings",
    "encode_mask",
    "pretrained_settings",
    "role_settings",
]

"""Detection of people (players, goalkeepers, referees, others) and the ball
in a single frame.

``PlayerDetector`` is the interface; ``RFDetrDetector`` implements it with
RF-DETR. Results (``FrameDetections``) hold, per detection, a box, a score,
a class and an optional mask, all in the original frame's pixels.
``duplicates`` merges two network queries for one person; ``roles``
checks the network's roles against the kits in the frame (``kit``
describes each person's kit colours). ``overlay`` draws the result for
debugging.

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
from .behind import own_points
from .duplicates import DUPLICATE_IOU, merge_duplicates
from .masks import decode as decode_mask
from .masks import encode as encode_mask
from .models import (
    BoundingBox,
    Detection,
    DetectorInfo,
    FrameDetections,
    ImageInfo,
    KitCheckInfo,
    ModelInfo,
    SegmentationMask,
)
from .roles import DEFAULT_KIT_CHECK, KitCheckSettings, PitchFrame, PitchGeometry, check_roles

__all__ = [
    "DEFAULT_KIT_CHECK",
    "DETECTION_CLASSES",
    "DUPLICATE_IOU",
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
    "KitCheckInfo",
    "KitCheckSettings",
    "PitchFrame",
    "PitchGeometry",
    "PlayerDetector",
    "RFDetrDetector",
    "RFDetrSettings",
    "SegmentationMask",
    "attach_masks",
    "check_roles",
    "class_map",
    "decode_mask",
    "default_settings",
    "encode_mask",
    "merge_duplicates",
    "own_points",
    "pretrained_settings",
    "role_settings",
]

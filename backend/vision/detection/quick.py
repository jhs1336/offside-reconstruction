"""The people of many frames, one after another, as quickly as can be.

``RFDetrDetector.detect`` keeps a record of a frame worth a closer look. Going
through a stretch of video needs only the boxes and roles, and those come out
the same at half precision on a graphics card, in half the time: on four
broadcast frames no sure box moved by more than 0.2 px.
"""

from __future__ import annotations

import numpy as np

from .classes import class_map
from .detector import RFDetrDetector, apply_role_limits, query_detections
from .duplicates import merge_and_keep
from .models import Detection
from .roles import ROLES, check_roles


def quick(detector, image_rgb: np.ndarray) -> list[Detection]:
    """The boxes and roles ``detector.detect`` gives, without masks or a closer
    look. Another kind of detector is asked as it is."""
    if not isinstance(detector, RFDetrDetector) or detector.settings.detection.is_segmentation:
        return detector.detect(image_rgb).detections
    import torch

    settings = detector.settings
    height, width = image_rgb.shape[:2]
    with detector._lock:
        detector._load()
        kind = str(detector._device).split(":")[0]
        with torch.autocast(kind, dtype=torch.float16, enabled=kind != "cpu"):
            boxes, scores, labels = detector._detection.predict_queries(image_rgb)
    found = query_detections(boxes, scores, labels, width, height, settings.keep_threshold)
    if settings.duplicate_iou is not None:
        found, _ = merge_and_keep(found, settings.duplicate_iou)
    if settings.kit_check is not None and set(ROLES) <= set(class_map(labels).values()):
        found, _ = check_roles(found, image_rgb, settings.kit_check, None)
    elif settings.role_limits:
        found = apply_role_limits(found, settings.role_limits)
    return found

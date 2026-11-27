"""Role corrections: the user says who a detected person really is.

The user clicks a person and picks a role. The detection keeps its box
and score; its ``class_name`` becomes the chosen role, ``source`` becomes
``corrected`` and ``automatic_class`` keeps what the system had said. A
corrected detection is always shown, whatever its score, so a person found
only faintly can be brought in with a click.

Detecting again replaces every detection. Corrections are carried over to
the new detections whose boxes overlap the corrected ones by IoU 0.5 or
more (best pairs first); the rest are dropped with a warning.
"""

from __future__ import annotations

import numpy as np

from backend.vision.detection import Detection, FrameDetections
from backend.vision.detection.classes import PERSON_CLASSES, DetectionClass
from backend.vision.detection.masks import iou, match_greedy

#: Roles a person can be corrected to.
CORRECTABLE: tuple[DetectionClass, ...] = ("player", "goalkeeper", "referee", "other_person")
CARRY_OVER_IOU = 0.5


class CorrectionError(ValueError):
    """The correction cannot be made; the message is for the user."""


def _find(result: FrameDetections, detection_id: str) -> int:
    for i, d in enumerate(result.detections):
        if d.id == detection_id:
            return i
    raise KeyError(detection_id)


def corrected(detection: Detection, role: DetectionClass) -> Detection:
    """``detection`` as the user says it is."""
    if role not in CORRECTABLE:
        raise CorrectionError(f"A person can be a {', '.join(CORRECTABLE)}; not {role!r}.")
    if detection.class_name not in PERSON_CLASSES:
        raise CorrectionError("Only people can be given a role.")
    automatic = detection.automatic_class if detection.source == "corrected" else detection.class_name
    if role == automatic:
        return uncorrected(detection)
    return detection.model_copy(update={"class_name": role, "source": "corrected", "automatic_class": automatic})


def uncorrected(detection: Detection) -> Detection:
    """``detection`` back as the system labelled it."""
    if detection.source != "corrected" or detection.automatic_class is None:
        return detection
    return detection.model_copy(update={"class_name": detection.automatic_class, "source": "automatic",
                                        "automatic_class": None})


def set_role(result: FrameDetections, detection_id: str, role: DetectionClass | None) -> FrameDetections:
    """The result with one detection's role set by the user (``None``:
    back to the system's)."""
    i = _find(result, detection_id)
    detections = list(result.detections)
    detections[i] = uncorrected(detections[i]) if role is None else corrected(detections[i], role)
    return result.model_copy(update={"detections": detections})


def carry_over(previous: FrameDetections, result: FrameDetections) -> tuple[FrameDetections, int]:
    """``result`` with the corrections of ``previous`` applied to the new
    detections they match, and how many could not be matched."""
    old = [d for d in previous.detections if d.source == "corrected" and d.class_name in CORRECTABLE]
    if not old:
        return result, 0
    people = [i for i, d in enumerate(result.detections) if d.class_name in PERSON_CLASSES]
    if not people:
        return result, len(old)
    overlap = iou(np.array([d.box.as_list() for d in old]),
                  np.array([result.detections[i].box.as_list() for i in people]))
    detections = list(result.detections)
    pairs = match_greedy(overlap, CARRY_OVER_IOU)
    for r, c in pairs:
        detections[people[c]] = corrected(detections[people[c]], old[r].class_name)
    return result.model_copy(update={"detections": detections}), len(old) - len(pairs)

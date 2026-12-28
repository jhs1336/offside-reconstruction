"""Role corrections: the user says who a detected person really is.

The user clicks a person and picks a role. The detection keeps its box
and score; its ``class_name`` becomes the chosen role, ``source`` becomes
``corrected`` and ``automatic_class`` keeps what the system had said. A
corrected detection is always shown, whatever its score, so a person found
only faintly can be brought in with a click, also as what the system took
them for. So can someone only the closer look at the frame showed
(``FrameDetections.closer``), or someone taken for whoever they stand behind
(``FrameDetections.merged``): given a role they join the detections, and going
back to the automatic role takes them out again. A player the tracks brought
back by themselves (``put_back``) is a detection like any other.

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
#: The display threshold of a class with no measured one (as the app's).
DEFAULT_THRESHOLD = 0.5


def is_shown(d: Detection, thresholds: dict | None) -> bool:
    """Shown in the app at the measured thresholds, or set by the user."""
    return d.source == "corrected" or d.confidence >= (thresholds or {}).get(d.class_name, DEFAULT_THRESHOLD)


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


def _brought_in(detection: Detection) -> bool:
    """Whether they are among the detections only because the user said so."""
    return detection.closer_look or detection.put_back == "user"


def _said(detection: Detection, role: DetectionClass, thresholds: dict[str, float] | None) -> Detection:
    """``corrected``, and kept as such when only that shows them: someone too
    faint to be shown stays the user's, whatever role they are given."""
    out = corrected(detection, role)
    if is_shown(out, thresholds) and not _brought_in(detection):
        return out
    return out.model_copy(update={"source": "corrected", "automatic_class": role})


def uncorrected(detection: Detection) -> Detection:
    """``detection`` back as the system labelled it."""
    if detection.source != "corrected" or detection.automatic_class is None:
        return detection
    return detection.model_copy(update={"class_name": detection.automatic_class, "source": "automatic",
                                        "automatic_class": None})


def _joined(result: FrameDetections, detection_id: str, role: DetectionClass) -> FrameDetections:
    """``result`` with someone of its closer look, or merged, among its detections."""
    d = next(d for d in (*result.closer, *result.merged) if d.id == detection_id)
    if role not in CORRECTABLE:
        raise CorrectionError(f"A person can be a {', '.join(CORRECTABLE)}; not {role!r}.")
    joined = d.model_copy(update={"class_name": role, "source": "corrected", "automatic_class": d.class_name,
                                  "put_back": None if d.closer_look else "user"})
    return result.model_copy(update={"detections": [*result.detections, joined],
                                     "closer": [c for c in result.closer if c.id != detection_id],
                                     "merged": [m for m in result.merged if m.id != detection_id]})


def _left(result: FrameDetections, i: int) -> FrameDetections:
    """``result`` with the ``i``-th detection, brought in by the user, back where it was."""
    detections = list(result.detections)
    d = uncorrected(detections.pop(i))
    if d.closer_look:
        return result.model_copy(update={"detections": detections, "closer": [*result.closer, d]})
    return result.model_copy(update={"detections": detections,
                                     "merged": [*result.merged, d.model_copy(update={"put_back": None})]})


def as_found(result: FrameDetections) -> FrameDetections:
    """``result`` without any role the user gave."""
    for d in result.detections:
        if _brought_in(d):
            result = _left(result, _find(result, d.id))
    return result.model_copy(update={"detections": [uncorrected(d) for d in result.detections]})


def set_role(result: FrameDetections, detection_id: str, role: DetectionClass | None) -> FrameDetections:
    """The result with one detection's role set by the user (``None``:
    back to the system's)."""
    if any(d.id == detection_id for d in (*result.closer, *result.merged)):
        return result if role is None else _joined(result, detection_id, role)
    i = _find(result, detection_id)
    detections = list(result.detections)
    if role is None and _brought_in(detections[i]):
        return _left(result, i)
    detections[i] = uncorrected(detections[i]) if role is None else _said(detections[i], role, result.detector.thresholds)
    return result.model_copy(update={"detections": detections})


def carry_over(previous: FrameDetections, result: FrameDetections) -> tuple[FrameDetections, int]:
    """``result`` with the corrections of ``previous`` applied to the new
    detections they match, and how many could not be matched."""
    old = [d for d in previous.detections if d.source == "corrected" and d.class_name in CORRECTABLE]
    if not old:
        return result, 0
    people = [d for d in (*result.detections, *result.closer, *result.merged) if d.class_name in PERSON_CLASSES]
    if not people:
        return result, len(old)
    overlap = iou(np.array([d.box.as_list() for d in old]), np.array([d.box.as_list() for d in people]))
    pairs = match_greedy(overlap, CARRY_OVER_IOU)
    for r, c in pairs:
        result = set_role(result, people[c].id, old[r].class_name)
    return result, len(old) - len(pairs)

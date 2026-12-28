"""Merging duplicate detections of one object.

``RFDetrDetector`` decodes each of the network's queries once. Two queries
can still find the same person: on SoccerNet GSR ``valid`` frames about one
frame in four showed someone twice, most often a goalkeeper as both
"player" and "goalkeeper" (see docs/experiments/player-detection.md). For
offside, one person must be one detection.

``merge_duplicates`` keeps the highest-scoring detection of each group of
boxes of the same kind (person or ball) overlapping by at least ``iou``,
as non-maximum suppression does, but does not throw the others' evidence
away: each class's score becomes the highest any of the merged queries
gave it, and the class is the best of those. Two queries saying
"player 0.45" and "goalkeeper 0.30" become one person whose role is
still open between the two, for role resolution (``roles``) to decide.

Two players one behind the other overlap as much as one player found twice, so
some of what is merged is a real person. The frame alone cannot tell which:
showing them all brings back as many doubles as players. ``merge_and_keep``
therefore gives the merged boxes too, for the tracks to say
(``tracking.missing.find_merged``, docs/experiments/missed-players.md).
"""

from __future__ import annotations

import numpy as np

from .classes import PERSON_CLASSES, DetectionClass
from .masks import iou as box_iou
from .models import Detection

#: Chosen on GSR ``valid``: see docs/experiments/player-detection.md.
DUPLICATE_IOU = 0.6


def kind(cls: DetectionClass) -> str:
    """``person`` for every person class, else the class itself (``ball``)."""
    return "person" if cls in PERSON_CLASSES else cls


def merge_duplicates(detections: list[Detection], iou: float = DUPLICATE_IOU) -> list[Detection]:
    """One detection per group of same-kind boxes overlapping by ``iou`` or
    more, greedily by confidence. The kept box is the most confident one;
    its ``class_scores`` take each class's highest score over the group, its
    class and confidence the best of those, and ``merged_duplicates``
    counts the detections folded into it."""
    return merge_and_keep(detections, iou)[0]


def merge_and_keep(detections: list[Detection], iou: float = DUPLICATE_IOU) -> tuple[list[Detection], list[Detection]]:
    """``merge_duplicates``, and the detections folded into the others, as they were."""
    if len(detections) < 2:
        return list(detections), []
    order = sorted(range(len(detections)), key=lambda k: -detections[k].confidence)
    boxes = np.array([d.box.as_list() for d in detections])
    overlap = box_iou(boxes, boxes)
    kinds = [kind(d.class_name) for d in detections]
    absorbed: dict[int, list[int]] = {}
    taken = np.zeros(len(detections), bool)
    for i in order:
        if taken[i]:
            continue
        taken[i] = True
        group = [j for j in order if not taken[j] and kinds[j] == kinds[i] and overlap[i, j] >= iou]
        taken[group] = True
        absorbed[i] = group
    out = []
    for i in order:
        if i not in absorbed:
            continue
        d = detections[i]
        group = absorbed[i]
        if group:
            d = _fold(d, [detections[j] for j in group])
        out.append(d)
    return out, [detections[j] for i in order for j in absorbed.get(i, ())]


def _fold(keep: Detection, others: list[Detection]) -> Detection:
    scores: dict[str, float] = dict(keep.class_scores or {keep.class_name: keep.confidence})
    for other in others:
        for cls, value in (other.class_scores or {other.class_name: other.confidence}).items():
            scores[cls] = max(scores.get(cls, 0.0), value)
    same_kind = {c: v for c, v in scores.items() if kind(c) == kind(keep.class_name)}
    best = max(same_kind, key=lambda c: same_kind[c])
    return keep.model_copy(update={
        "class_name": best,
        "model_label": best if best != keep.class_name else keep.model_label,
        "confidence": float(min(max(keep.confidence, same_kind[best]), 1.0)),
        "class_scores": scores,
        "merged_duplicates": keep.merged_duplicates + sum(1 + o.merged_duplicates for o in others),
    })

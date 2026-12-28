"""A second, closer look at one frame, for the people the first one missed.

The network sees the whole frame at half of a 1080p picture's size. Someone
small, or half behind someone else, is often found when it is shown a part of
the frame at a larger size. ``CloserLook`` cuts the frame into overlapping
parts, each looked at on its own, and ``only_closer`` gives whoever that shows
and the first look did not:

- a box cut by the inner edge of a part is dropped: the next part has all of it;
- the parts' people are merged where they are one (``duplicates``);
- they are paired **one to one** with the people already shown. Two people
  found where one is shown are two people, however much their boxes overlap,
  which an overlap limit alone would take for a duplicate;
- whoever is left over is given, with the score and the role they got there.

They are kept apart (``FrameDetections.closer``) and not taken for people of the
frame until the user says so. On annotated matches 7 in 10 are someone new, but
on the saved incidents most were not in the game: looked at larger, spectators,
stewards and parked cars are found too.

Measured on SoccerNet GSR in docs/experiments/missed-players.md. It costs four
more passes of the network, so it is for the incident's frame, not for every
frame tracked.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

from .classes import PERSON_CLASSES
from .duplicates import DUPLICATE_IOU, merge_duplicates
from .masks import iou
from .models import Detection

#: ``x_min, y_min, x_max, y_max`` of a part of the frame, whole pixels.
Part = tuple[int, int, int, int]


@dataclass(frozen=True)
class CloserLook:
    """Chosen on the GSR ``valid`` clips the detector was not trained on."""

    #: Parts across and down, and each one's share of the frame's side.
    parts: int = 2
    share: float = 2 / 3
    #: Given from this score on: more than is asked of the first look, as every
    #: part is one more chance to see someone who is not there.
    score: float = 0.4
    #: Someone found and someone shown can be the same from this overlap.
    same_iou: float = 0.3
    #: A box this near (share of the frame's height) an inner edge is cut by it.
    edge: float = 0.006


def parts_of(width: int, height: int, look: CloserLook) -> list[Part]:
    def along(size: int) -> list[tuple[int, int]]:
        part = min(size, round(size * look.share))
        return [(round(a), round(a) + part) for a in np.linspace(0, size - part, look.parts)]

    return [(x0, y0, x1, y1) for y0, y1 in along(height) for x0, x1 in along(width)]


def _whole(d: Detection, part: Part, width: int, height: int, margin: float) -> bool:
    (x0, y0, x1, y1), b = part, d.box
    return not ((x0 > 0 and b.x_min < x0 + margin) or (y0 > 0 and b.y_min < y0 + margin)
                or (x1 < width and b.x_max > x1 - margin) or (y1 < height and b.y_max > y1 - margin))


def _pairs(a: Sequence[Detection], b: Sequence[Detection], minimum: float) -> dict[int, int]:
    """Each of ``a`` that can be one of ``b``, one to one."""
    from scipy.optimize import linear_sum_assignment

    if not a or not b:
        return {}
    overlap = iou(np.array([d.box.as_list() for d in a]), np.array([d.box.as_list() for d in b]))
    return {int(i): int(j) for i, j in zip(*linear_sum_assignment(-overlap)) if overlap[i, j] >= minimum}


def only_closer(found: list[Detection], closer: Sequence[tuple[Part, list[Detection]]], width: int, height: int,
                look: CloserLook, thresholds: dict[str, float] | None = None) -> list[Detection]:
    """The people only the parts show (``closer``: each part's detections, in
    the frame's pixels), and not ``found``, of whom those too faint to be shown
    (``thresholds``) do not count."""
    from_ = thresholds or {}

    def person(d: Detection) -> bool:
        return d.class_name in PERSON_CLASSES

    seen = [d for part, detections in closer for d in detections
            if person(d) and d.confidence >= max(look.score, from_.get(d.class_name, 0.0))
            and _whole(d, part, width, height, look.edge * height)]
    seen = merge_duplicates(seen, DUPLICATE_IOU)
    shown = [d for d in found if person(d) and d.confidence >= from_.get(d.class_name, look.score)]
    paired = _pairs(seen, shown, look.same_iou)
    return [d.model_copy(update={"closer_look": True}) for i, d in enumerate(seen) if i not in paired]

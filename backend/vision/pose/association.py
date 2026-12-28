"""Do a person's landmarks belong to them?

The pose models are top-down: each detection's box is cropped and the model
finds one person in it, so every landmark is tied to a detection by
construction. In a crowd the crop holds several people, and the model can
put some landmarks (or all of them) on a neighbour: a leg of the player
behind, an arm across the box. That is checked, not assumed:

- each seen landmark should lie on the person: inside their segmentation
  mask grown by a few pixels (keypoints sit on joints, near the outline),
  or, without a mask, inside their box grown by a tenth of its height;
- a seen landmark off the person and on another person is counted
  separately (``on_others``): the clearest sign of a borrowed limb;
- the seen landmarks span most of the box along its longer side (height
  for an upright player, width for a diving goalkeeper); a skeleton
  squeezed into a part of it was probably fitted to someone else. Of someone
  known to be partly hidden (``Person.partly``) it need only span what is seen.
"""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

from .models import LandmarkAssociation

#: Thresholds (unmeasured starting points; see docs/experiments/pose-2d.md).
MIN_ON_PERSON = 0.8
MIN_SPAN = 0.45
MIN_SEEN = 4
CROWDED_OVERLAP = 0.2
MASK_GROW_PX = 3
BOX_GROW = 0.1


@dataclass(frozen=True)
class Person:
    box: np.ndarray  # x_min, y_min, x_max, y_max
    mask: np.ndarray | None = None  # bool, frame-sized
    #: Partly behind someone: the mask is what is seen of them, their box all of them.
    partly: bool = False


def _grown_box(box: np.ndarray, grow: float) -> np.ndarray:
    pad = grow * (box[3] - box[1])
    return np.array([box[0] - pad, box[1] - pad, box[2] + pad, box[3] + pad])


def _in_box(points: np.ndarray, box: np.ndarray) -> np.ndarray:
    return (points[:, 0] >= box[0]) & (points[:, 0] <= box[2]) & (points[:, 1] >= box[1]) & (points[:, 1] <= box[3])


def _in_mask(points: np.ndarray, mask: np.ndarray) -> np.ndarray:
    h, w = mask.shape
    u = np.clip(np.round(points[:, 0]).astype(int), 0, w - 1)
    v = np.clip(np.round(points[:, 1]).astype(int), 0, h - 1)
    inside = (points[:, 0] >= 0) & (points[:, 0] < w) & (points[:, 1] >= 0) & (points[:, 1] < h)
    return inside & mask[v, u]


def overlaps(boxes: np.ndarray) -> np.ndarray:
    """For each box, the largest share of its area another box covers."""
    b = np.asarray(boxes, np.float64).reshape(-1, 4)
    if len(b) < 2:
        return np.zeros(len(b))
    x0 = np.maximum(b[:, None, 0], b[None, :, 0])
    y0 = np.maximum(b[:, None, 1], b[None, :, 1])
    x1 = np.minimum(b[:, None, 2], b[None, :, 2])
    y1 = np.minimum(b[:, None, 3], b[None, :, 3])
    inter = np.clip(x1 - x0, 0, None) * np.clip(y1 - y0, 0, None)
    np.fill_diagonal(inter, 0)
    area = np.maximum((b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1]), 1e-9)
    return (inter / area[:, None]).max(axis=1)


def associate(landmarks: np.ndarray, people: list[Person], threshold: float) -> list[LandmarkAssociation]:
    """Check each person's landmarks (``(N, L, 3)``) against them and the
    others."""
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * MASK_GROW_PX + 1, 2 * MASK_GROW_PX + 1))
    grown = [cv2.dilate(p.mask.astype(np.uint8), kernel).astype(bool) if p.mask is not None else None for p in people]
    boxes = np.array([p.box for p in people], np.float64).reshape(-1, 4)
    overlap = overlaps(boxes)
    out = []
    for i, (person, lm) in enumerate(zip(people, landmarks)):
        seen = np.isfinite(lm[:, 0]) & (lm[:, 2] >= threshold)
        pts = lm[seen, :2]
        height = max(person.box[3] - person.box[1], 1.0)
        if grown[i] is not None:
            on = _in_mask(pts, grown[i])
            reference = "mask"
        else:
            on = _in_box(pts, _grown_box(person.box, BOX_GROW))
            reference = "box"
        off = pts[~on]
        on_others = np.zeros(len(off), bool)
        for j, other in enumerate(people):
            if j == i or len(off) == 0:
                continue
            on_others |= _in_mask(off, grown[j]) if grown[j] is not None else _in_box(off, other.box)
        # Of someone behind another, what is hidden is on the other. It is theirs all
        # the same: what is not has been taken out before (``detection.behind``).
        hidden = int(on_others.sum()) if person.partly else 0
        share = (float(on.sum()) + hidden) / len(pts) if len(pts) else 0.0
        width = max(person.box[2] - person.box[0], 1.0)
        # Along the box's longer side: a diving goalkeeper is wide, not tall.
        if person.partly and person.mask is not None and person.mask.any():
            height = max(float(np.ptp(np.flatnonzero(person.mask.any(axis=1)))), 1.0)
        span = float(max(np.ptp(pts[:, 1]) / height, np.ptp(pts[:, 0]) / width)) if len(pts) >= 2 else 0.0
        if len(pts) < MIN_SEEN:
            status = "sparse"
        elif share < MIN_ON_PERSON or span < MIN_SPAN:
            status = "doubtful"
        elif overlap[i] >= CROWDED_OVERLAP:
            status = "crowded"
        else:
            status = "clear"
        out.append(LandmarkAssociation(status=status, on_person=round(share, 3), on_others=int(on_others.sum()),
                                       overlap=round(float(overlap[i]), 3), span=round(span, 3), reference=reference))
    return out

"""Debug drawings of a detection over its source frame."""

from __future__ import annotations

import cv2
import numpy as np

from .models import MarkingDetection
from .pipeline import Stages

SEGMENT = (0, 255, 0)
ENDPOINT = (0, 255, 255)
JUNCTION = {"L": (0, 0, 255), "T": (255, 0, 255), "X": (255, 128, 0)}


def draw_detection(bgr: np.ndarray, detection: MarkingDetection, dim: float = 0.5) -> np.ndarray:
    """Segments in green with yellow ends; junctions coloured by kind
    (L red, T magenta, X blue)."""
    out = (bgr.astype(np.float32) * dim).astype(np.uint8)
    thickness = max(1, round(detection.image_width / 640))
    for seg in detection.segments:
        p, q = (round(seg.u1), round(seg.v1)), (round(seg.u2), round(seg.v2))
        cv2.line(out, p, q, SEGMENT, thickness, cv2.LINE_AA)
        for end in (p, q):
            cv2.circle(out, end, thickness + 1, ENDPOINT, -1, cv2.LINE_AA)
    for j in detection.junctions:
        cv2.drawMarker(
            out, (round(j.u), round(j.v)), JUNCTION[j.kind], cv2.MARKER_CROSS, 8 * thickness, thickness + 1
        )
    return out


def draw_stages(stages: Stages) -> np.ndarray:
    """Four panels at the working size: field mask, all ridge centreline
    pixels, the pixels kept after texture suppression, and the segments."""
    image = stages.image
    dimmed = (image * 0.35).astype(np.uint8)

    field = image.copy()
    field[~stages.field] = (field[~stages.field] * 0.25).astype(np.uint8)

    centre = dimmed.copy()
    centre[stages.centreline.mask] = (0, 0, 255)
    centre[stages.kept] = (0, 255, 0)

    kept = dimmed.copy()
    kept[stages.kept] = (255, 255, 255)

    segs = dimmed.copy()
    for u1, v1, u2, v2 in stages.segments:
        cv2.line(segs, (round(u1), round(v1)), (round(u2), round(v2)), SEGMENT, 1, cv2.LINE_AA)

    labels = ("field mask", "centreline: kept green, texture red", "kept centreline", "segments")
    panels = []
    for panel, label in zip((field, centre, kept, segs), labels):
        cv2.putText(panel, label, (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2, cv2.LINE_AA)
        panels.append(panel)
    return np.vstack([np.hstack(panels[:2]), np.hstack(panels[2:])])

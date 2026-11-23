"""Debug drawing of a hybrid calibration over its frame."""

from __future__ import annotations

import cv2
import numpy as np

from .models import HybridCalibration

TEMPLATE = (255, 255, 255)
LANDMARK = (0, 255, 255)
GOAL_FRAME = (0, 140, 255)
CONFIDENCE_COLOUR = {"high": (0, 200, 0), "medium": (0, 200, 255), "low": (0, 0, 255), None: (0, 0, 255)}


def _pts(points) -> np.ndarray:
    return np.round(np.asarray(points, dtype=np.float64) * 16).astype(np.int32).reshape(-1, 1, 2)


def draw_calibration(bgr: np.ndarray, cal: HybridCalibration, dim: float = 0.65) -> np.ndarray:
    """The frame, dimmed, with the template drawn through the calibration
    (white), its landmarks (yellow), the goal frames through the camera
    (orange) and the confidence in the corner."""
    out = (bgr.astype(np.float32) * dim).astype(np.uint8)
    thickness = max(1, round(bgr.shape[1] / 960))
    for marking in cal.projected_markings:
        for line in marking.polylines:
            cv2.polylines(out, [_pts(line)], False, TEMPLATE, thickness, cv2.LINE_AA, shift=4)
    if cal.camera is not None:
        for goal in cal.camera.projected_goal_frames:
            for line in goal.polylines:
                cv2.polylines(out, [_pts(line)], False, GOAL_FRAME, thickness, cv2.LINE_AA, shift=4)
    for lm in cal.projected_landmarks:
        cv2.circle(out, (round(lm.u * 16), round(lm.v * 16)), 3 * thickness * 16, LANDMARK, thickness,
                   cv2.LINE_AA, shift=4)
    label = "no calibration" if cal.status != "ok" else f"{cal.confidence} confidence"
    if cal.quality is not None and cal.quality.uncertainty_p90_px is not None:
        label += f"  (+/-{cal.quality.uncertainty_p90_px:.1f}px, {cal.quality.markings_seen} markings)"
    scale = 0.6 * thickness
    cv2.putText(out, label, (12, round(30 * thickness)), cv2.FONT_HERSHEY_SIMPLEX, scale, (0, 0, 0), 4 * thickness,
                cv2.LINE_AA)
    cv2.putText(out, label, (12, round(30 * thickness)), cv2.FONT_HERSHEY_SIMPLEX, scale,
                CONFIDENCE_COLOUR[cal.confidence], thickness, cv2.LINE_AA)
    return out

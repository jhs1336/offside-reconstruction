"""Ground positions drawn over a frame, for checking by eye."""

from __future__ import annotations

import cv2
import numpy as np

from .models import FrameGroundPositions
from .skeleton import FOOT_POINTS, INDEX

#: BGR per confidence.
COLOURS = {"high": (132, 220, 61), "medium": (0, 176, 255), "low": (92, 92, 255)}


def draw(bgr: np.ndarray, result: FrameGroundPositions, boxes: dict[str, list[float]] | None = None) -> np.ndarray:
    """Each person's foot keypoints (small dots), their ground position (a
    ring, coloured by confidence) and, given ``boxes``, the bottom centre
    of their box (a white tick) for comparison."""
    out = bgr.copy()
    scale = max(out.shape[:2]) / 1280
    poses = {p.id: np.array(p.points) for p in result.poses}
    for g in result.positions:
        colour = COLOURS[g.confidence]
        points = poses.get(g.id)
        if points is not None:
            for names in FOOT_POINTS.values():
                for n in names:
                    u, v, c = points[INDEX[n]]
                    if c >= 0.5:
                        cv2.circle(out, (int(round(u)), int(round(v))), max(1, int(1.5 * scale)), (255, 255, 255), -1)
        if boxes and g.id in boxes:
            x0, _, x1, y1 = boxes[g.id]
            cx = int(round((x0 + x1) / 2))
            cv2.line(out, (cx - int(5 * scale), int(round(y1))), (cx + int(5 * scale), int(round(y1))),
                     (255, 255, 255), max(1, int(scale)))
        centre = (int(round(g.image[0])), int(round(g.image[1])))
        cv2.circle(out, centre, max(2, int(5 * scale)), colour, max(1, int(1.5 * scale)))
        cv2.putText(out, f"{g.pitch_m[0]:.1f},{g.pitch_m[1]:.1f} {g.method}", (centre[0] + int(7 * scale), centre[1]),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.35 * scale, colour, max(1, int(scale)), cv2.LINE_AA)
    return out


def png(bgr: np.ndarray, result: FrameGroundPositions, boxes: dict[str, list[float]] | None = None) -> bytes:
    ok, data = cv2.imencode(".png", draw(bgr, result, boxes))
    if not ok:
        raise ValueError("Could not encode the overlay.")
    return data.tobytes()

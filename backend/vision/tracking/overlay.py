"""Draw tracked people over a frame, each track in its own colour, for
checking a result by eye."""

from __future__ import annotations

import cv2
import numpy as np

from .models import TrackObservation


def colour(track_id: int) -> tuple[int, int, int]:
    """A stable, well-separated BGR colour per track ID (golden-ratio hues)."""
    hue = int((track_id * 0.618033988749895 % 1.0) * 179)
    hsv = np.uint8([[[hue, 220, 255]]])
    b, g, r = cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)[0, 0]
    return int(b), int(g), int(r)


def draw(image_bgr: np.ndarray, observations: list[TrackObservation]) -> np.ndarray:
    out = image_bgr.copy()
    scale = max(out.shape[1] / 1920, 0.5)
    for o in observations:
        b = o.detection.box
        c = colour(o.track_id)
        p0, p1 = (int(round(b.x_min)), int(round(b.y_min))), (int(round(b.x_max)), int(round(b.y_max)))
        cv2.rectangle(out, p0, p1, c, max(1, int(2 * scale)))
        label = f"{o.track_id} {o.detection.class_name[:3]}"
        cv2.putText(out, label, (p0[0], max(p0[1] - 4, 10)), cv2.FONT_HERSHEY_SIMPLEX, 0.5 * scale, c,
                    max(1, int(scale + 0.5)), cv2.LINE_AA)
    return out

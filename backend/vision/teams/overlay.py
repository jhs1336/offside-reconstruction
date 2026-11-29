"""Draw a frame's teams over it, for checking a result by eye: each player
boxed in their team's kit colour and labelled A or B (``?`` when the call
was close), everyone else in grey."""

from __future__ import annotations

import cv2
import numpy as np

from .models import TeamClassification

GREY = (160, 160, 160)


def _bgr(colour: str | None, fallback: tuple[int, int, int]) -> tuple[int, int, int]:
    if not colour:
        return fallback
    r, g, b = (int(colour[k:k + 2], 16) for k in (1, 3, 5))
    return b, g, r


def draw(image_bgr: np.ndarray, result: TeamClassification) -> np.ndarray:
    out = image_bgr.copy()
    scale = max(out.shape[1] / 1920, 0.5)
    kit = {k.team: _bgr(k.colour, (0, 200, 255) if k.team == 0 else (255, 120, 0)) for k in result.teams}
    for m in result.members:
        if m.box is None:
            continue
        colour = kit.get(m.team, GREY) if m.team is not None else GREY
        p0 = (int(round(m.box.x_min)), int(round(m.box.y_min)))
        p1 = (int(round(m.box.x_max)), int(round(m.box.y_max)))
        # A dark outline under the kit colour keeps white and black kits visible.
        cv2.rectangle(out, p0, p1, (0, 0, 0), max(2, int(4 * scale)))
        cv2.rectangle(out, p0, p1, colour, max(1, int(2 * scale)))
        label = ("AB"[m.team] if m.team is not None else m.class_name[:3]) + ("?" if m.uncertain else "")
        cv2.putText(out, label, (p0[0], max(p0[1] - 4, 10)), cv2.FONT_HERSHEY_SIMPLEX, 0.6 * scale, (0, 0, 0),
                    max(2, int(3 * scale)), cv2.LINE_AA)
        cv2.putText(out, label, (p0[0], max(p0[1] - 4, 10)), cv2.FONT_HERSHEY_SIMPLEX, 0.6 * scale, colour,
                    max(1, int(scale + 0.5)), cv2.LINE_AA)
    return out


def png(image_bgr: np.ndarray, result: TeamClassification) -> bytes:
    ok, data = cv2.imencode(".png", draw(image_bgr, result))
    if not ok:
        raise ValueError("Could not encode the team overlay.")
    return data.tobytes()

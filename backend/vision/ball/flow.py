"""Following the ball by optical flow when the detector misses it.

When no detection is associated in a frame, the ball's last position is
followed from the previous frame into this one with pyramidal
Lucas-Kanade on a window about the ball's size, starting from the motion
filter's prediction (so a fast ball, or a fast pan, need not be found
from scratch). The result counts only when following it back lands within
``max_fb_px`` of where it started (the forward-backward check) and the
two patches still look alike (``max_patch_error``): when the ball goes
behind a player the window locks onto the player instead, and those
checks usually fail.

Flow only ever gives a **flow** point, never a detection: it is a weaker
measurement, with its own noise in the filter, and the tracker stops using
it after a few frames in a row (``tracker``).

Only a crop around the ball is converted to grey and searched, so this
costs well under a millisecond per frame.
"""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np


@dataclass(frozen=True)
class FlowSettings:
    #: Window side is the ball's size times this, at least ``min_window``.
    window_factor: float = 2.0
    min_window: int = 11
    levels: int = 3
    max_fb_px: float = 1.5
    #: LK's own error (mean absolute difference per pixel, 0-255).
    max_patch_error: float = 20.0


DEFAULT_FLOW = FlowSettings()


def follow(previous_rgb: np.ndarray, current_rgb: np.ndarray, point: np.ndarray, guess: np.ndarray, size: float,
           settings: FlowSettings = DEFAULT_FLOW) -> np.ndarray | None:
    """Where the ball at ``point`` in ``previous_rgb`` is in
    ``current_rgb`` (``guess``: the prediction), or ``None``."""
    height, width = current_rgb.shape[:2]
    win = max(settings.min_window, int(round(size * settings.window_factor)) | 1)
    reach = float(np.hypot(*(guess - point))) + win * (2 ** settings.levels)
    x0 = int(max(0, min(point[0], guess[0]) - reach))
    y0 = int(max(0, min(point[1], guess[1]) - reach))
    x1 = int(min(width, max(point[0], guess[0]) + reach))
    y1 = int(min(height, max(point[1], guess[1]) + reach))
    if x1 - x0 < win or y1 - y0 < win:
        return None
    a = cv2.cvtColor(np.ascontiguousarray(previous_rgb[y0:y1, x0:x1]), cv2.COLOR_RGB2GRAY)
    b = cv2.cvtColor(np.ascontiguousarray(current_rgb[y0:y1, x0:x1]), cv2.COLOR_RGB2GRAY)
    offset = np.array([x0, y0], np.float32)
    p0 = (np.asarray(point, np.float32) - offset).reshape(1, 1, 2)
    g0 = (np.asarray(guess, np.float32) - offset).reshape(1, 1, 2)
    criteria = (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 30, 0.01)
    p1, ok, err = cv2.calcOpticalFlowPyrLK(a, b, p0, g0.copy(), winSize=(win, win), maxLevel=settings.levels,
                                           criteria=criteria, flags=cv2.OPTFLOW_USE_INITIAL_FLOW)
    if p1 is None or not ok[0, 0] or err[0, 0] > settings.max_patch_error:
        return None
    back, ok_back, _ = cv2.calcOpticalFlowPyrLK(b, a, p1, p0.copy(), winSize=(win, win), maxLevel=settings.levels,
                                                criteria=criteria, flags=cv2.OPTFLOW_USE_INITIAL_FLOW)
    if back is None or not ok_back[0, 0] or float(np.hypot(*(back - p0).ravel())) > settings.max_fb_px:
        return None
    out = p1.reshape(2).astype(float) + offset
    if not (0 <= out[0] < width and 0 <= out[1] < height):
        return None
    return out

"""Camera movement detection: is the camera moving, and how?

Before any calibration, the tracked features say how the picture moved
from each frame to the next (``flow``). Near the frame centre a homography
is locally a shift, a scale and a turn (:func:`image_motion`):

- **pan** and **tilt**: the centre shifts sideways or up and down;
- **zoom**: the picture grows (zooming in) or shrinks (zooming out).

The picture also turns a little about its centre while a camera that looks
down pans (the pan is about the world's vertical, not the image's), so the
turn is measured but not taken as a movement of its own: a broadcast mount
does not roll.

Each frame is classified after a short median filter, so a single noisy
pair does not flip it (:func:`classify`). The shot is ``static`` when no
frame moves and the picture's accumulated motion stays under a few pixels
(:func:`is_static`): then one calibration holds for every frame. Once the
camera is solved, the same movements are measured in degrees and in focal
length (``pipeline``'s :class:`~.models.MovementSummary`).

Thresholds are per frame, at the working width (``source``).
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

from .flow import PairMotion
from .models import FrameMotion, MotionKind
from .source import WORKING_WIDTH


@dataclass(frozen=True)
class MovementSettings:
    #: Shift of the frame centre per frame (px at the working width).
    shift_px: float = 0.4
    #: Relative change of scale per frame (0.0015 is 3.8% a second at 25 fps).
    zoom: float = 0.0015
    #: Half-width of the median filter, frames.
    smooth: int = 2
    #: A shot is static when its accumulated shift stays under this (px at
    #: the working width) and its accumulated zoom under ``static_zoom``.
    static_shift_px: float = 2.0
    static_zoom: float = 0.01


def image_motion(h: np.ndarray, width: int, height: int) -> tuple[tuple[float, float], float, float]:
    """Shift of the frame centre (px), scale and turn (degrees, clockwise in
    the image) of a homography, from its local linear map at the centre."""
    c = np.array([width / 2, height / 2, 1.0])
    m = h @ c
    if abs(m[2]) < 1e-12:
        return (0.0, 0.0), 1.0, 0.0
    u = m[:2] / m[2]
    jac = (h[:2, :2] - np.outer(u, h[2, :2])) / m[2]
    scale = math.sqrt(abs(float(np.linalg.det(jac))))
    turn = math.degrees(math.atan2(jac[1, 0] - jac[0, 1], jac[0, 0] + jac[1, 1]))
    return (float(u[0] - c[0]), float(u[1] - c[1])), scale, turn


def _median_filter(values: np.ndarray, half: int) -> np.ndarray:
    out = np.empty_like(values)
    n = len(values)
    for i in range(n):
        window = values[max(0, i - half):min(n, i + half + 1)]
        window = window[np.isfinite(window)]
        out[i] = np.median(window) if len(window) else np.nan
    return out


def classify(motions: Sequence[PairMotion | None], width: int, height: int,
             settings: MovementSettings = MovementSettings()) -> list[FrameMotion]:
    """Per frame, how the picture moved from the frame before (the first
    frame, and frames after a lost pair, have ``tracked`` false)."""
    n = len(motions)
    shift = np.full((n, 2), np.nan)
    log_scale = np.full(n, np.nan)
    turn = np.full(n, np.nan)
    for i, m in enumerate(motions):
        if m is not None and m.ok and m.homography is not None:
            (dx, dy), s, r = image_motion(m.homography, width, height)
            shift[i] = dx, dy
            log_scale[i] = math.log(max(s, 1e-6))
            turn[i] = r
    ref = WORKING_WIDTH / width
    sx = _median_filter(shift[:, 0] * ref, settings.smooth)
    sy = _median_filter(shift[:, 1] * ref, settings.smooth)
    sz = _median_filter(log_scale, settings.smooth)
    out = []
    for i, m in enumerate(motions):
        kinds: list[MotionKind] = []
        tracked = m is not None and m.ok
        if not tracked:
            sx[i] = sy[i] = sz[i] = np.nan  # a frame not followed has no motion of its own
        if np.isfinite(sx[i]) and abs(sx[i]) >= settings.shift_px:
            kinds.append("pan")
        if np.isfinite(sy[i]) and abs(sy[i]) >= settings.shift_px:
            kinds.append("tilt")
        if np.isfinite(sz[i]) and sz[i] >= settings.zoom:
            kinds.append("zoom_in")
        elif np.isfinite(sz[i]) and sz[i] <= -settings.zoom:
            kinds.append("zoom_out")
        out.append(FrameMotion(
            tracked=tracked, inliers=0 if m is None else m.inliers, features=0 if m is None else m.followed,
            shift_px=(round(float(shift[i, 0]), 3), round(float(shift[i, 1]), 3)) if tracked else (0.0, 0.0),
            scale=round(float(math.exp(log_scale[i])), 6) if tracked else 1.0,
            rotation_deg=round(float(turn[i]), 4) if tracked else 0.0,
            moving=bool(kinds), kinds=kinds,
        ))
    return out


def is_static(frames: Sequence[FrameMotion], width: int, settings: MovementSettings = MovementSettings()) -> bool:
    """True when the camera did not move through these frames: no frame
    moves, every pair was tracked, and the accumulated motion is tiny."""
    if not frames or any(f.moving for f in frames[1:]) or not all(f.tracked for f in frames[1:]):
        return False
    ref = WORKING_WIDTH / width
    shift = np.sum([f.shift_px for f in frames[1:]], axis=0) * ref if len(frames) > 1 else np.zeros(2)
    zoom = sum(math.log(f.scale) for f in frames[1:])
    return bool(np.hypot(*shift) < settings.static_shift_px and abs(zoom) < settings.static_zoom)

"""Putting a body on the pitch frame after frame.

Approach A (``reconstruction.placement``) scales each frame's body along
the camera's rays until its lowest point touches the pitch: every frame
gets its own size. Over a sequence that size jitters (the model's pose of
the feet changes from frame to frame, and when both feet are off the
ground the body is pushed back and grown). Here one size is kept per
person:

- every frame's body is given relative to its pivot (the hips' middle), in
  world axes, at the model's size (``local``), with the camera ray through
  the pivot (``ray``) and the pivot's distance along it that reprojects
  the body as the model saw it (``distance``);
- ``mode="frame"`` is A: each frame's own contact scale;
- ``mode="shared"``: one size for the person (the median of the frames'
  contact sizes), then in each frame the distance along the ray at which
  the lowest point touches the pitch (or the tracked airborne height), at
  that size. That distance is then smoothed over time (``sequence.smooth_cutoff``;
  ``depth_cutoff_hz``): the pivot stays on its ray, so the body stays on
  its image, and only its depth is smoothed.

A body moved along its ray at a fixed size changes its projected size by
the change in depth over the depth (a few per cent at most here).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import numpy as np

from ..placement import STATURE_RANGE_M
from .sequence import smooth_cutoff

SizeMode = Literal["frame", "shared"]


@dataclass(frozen=True)
class PlacementSettings:
    mode: SizeMode = "shared"
    #: Smooth the depth along the ray with this cut-off (Hz); ``None``: not smoothed.
    depth_cutoff_hz: float | None = 2.0


@dataclass
class PlacedSequence:
    #: Per frame: the world pivot, the size factor (1 = the model's size).
    pivots: np.ndarray
    sizes: np.ndarray
    notes: list[str]

    def world(self, t: int, local: np.ndarray) -> np.ndarray:
        return self.pivots[t] + self.sizes[t] * np.asarray(local, np.float64)


def place_sequence(centre: np.ndarray, rays: np.ndarray, distances: np.ndarray, lowest_local: np.ndarray,
                   heights: np.ndarray, times: np.ndarray, rest_height_m: float,
                   settings: PlacementSettings = PlacementSettings()) -> PlacedSequence:
    """Each frame's pivot and size (see the module docstring).

    ``centre`` is the camera centre ``(T, 3)`` or ``(3,)``; ``rays`` the
    unit rays through the pivots ``(T, 3)``; ``distances`` the pivots'
    image-consistent distances at size 1 ``(T,)``; ``lowest_local`` the
    lowest point's height relative to the pivot at size 1 ``(T,)``;
    ``heights`` where that point should be (0, or the airborne height)."""
    T = len(rays)
    centre = np.broadcast_to(np.asarray(centre, np.float64), (T, 3))
    notes: list[str] = []
    dy = rays[:, 1]
    # Contact at the image-consistent depth: a rho d_y + C_y + a m = h.
    denom = distances * dy + lowest_local
    with np.errstate(divide="ignore", invalid="ignore"):
        a = (heights - centre[:, 1]) / denom
    ok = np.isfinite(a) & (a > 0) & (denom < 0)
    if not ok.any():
        notes.append("The body never reaches the pitch along its rays: kept at the model's size and depth.")
        return PlacedSequence(centre + rays * distances[:, None], np.ones(T), notes)
    if settings.mode == "frame":
        sizes = np.where(ok, a, 1.0)
        return PlacedSequence(centre + rays * (sizes * distances)[:, None], sizes, notes)
    stature = a * rest_height_m
    plausible = ok & (stature >= STATURE_RANGE_M[0]) & (stature <= STATURE_RANGE_M[1])
    use = plausible if plausible.sum() >= max(1, ok.sum() // 3) else ok
    size = float(np.median(a[use]))
    if not plausible.any():
        notes.append(f"Ground contact implies a height of {size * rest_height_m:.2f} m in every frame (implausible).")
    # Contact at the shared size: C_y + r d_y + size m = h.
    with np.errstate(divide="ignore", invalid="ignore"):
        r = (heights - centre[:, 1] - size * lowest_local) / dy
    good = np.isfinite(r) & (dy < -1e-6) & (r > 0)
    r = np.where(good, r, size * distances)
    if settings.depth_cutoff_hz is not None and T > 2:
        r = smooth_cutoff(times, r[:, None], settings.depth_cutoff_hz)[:, 0]
    return PlacedSequence(centre + rays * r[:, None], np.full(T, size), notes)

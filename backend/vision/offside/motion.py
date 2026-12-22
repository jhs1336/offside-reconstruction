"""How fast someone moves along the pitch at the moment the ball is played,
from their tracked ground positions: what an error in that moment is worth."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np

#: The slope is fitted over this long either side (s), from at least this
#: many positions, some on both sides.
WINDOW_S = 0.2
MIN_POSITIONS = 5


def speed_along(times_s: Sequence[float], x_m: Sequence[float], at_s: float) -> float | None:
    """The slope (m/s) of a straight line through the positions around
    ``at_s``; ``None`` when there are too few to tell."""
    t, x = np.asarray(times_s, np.float64) - at_s, np.asarray(x_m, np.float64)
    near = (np.abs(t) <= WINDOW_S + 1e-6) & np.isfinite(x)
    t, x = t[near], x[near]
    if len(t) < MIN_POSITIONS or t.min() >= 0 or t.max() <= 0:
        return None
    return float(np.polyfit(t, x, 1)[0])

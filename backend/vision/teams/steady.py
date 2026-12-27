"""One person's team along their track.

A person does not change team, but a track can change person: the tracker
now and then swaps two players who overlap, mostly of different teams. So
one team for a whole track carries one player's team to another, and a team
for each frame on its own throws away what the frames around it say.

``steady`` treats a track as a chain with two states, the two teams. Each
observation says how much it leans to either (``colours`` and
``appearance``), less the more the person is hidden. From one observation to
the next the track may switch person: seldom, but much more often where two
people overlap. The forward and backward passes then give each observation
the odds of its team from the whole track, before and after it.

The log-odds are not probabilities as they come: neighbouring frames say
much the same thing, and count as if they did not. ``chance_right`` is how
often a team with such odds was right on annotated matches.

Measured in docs/experiments/team-classification.md.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class SteadySettings:
    #: Log-odds that a lean of 1 is worth, in one observation.
    evidence: float = 2.0
    #: ... when observations are this far apart (s). Closer ones say less each.
    spacing_s: float = 0.08
    #: How often a track switches to someone else, per second: alone, and
    #: while more than ``overlap`` of the person is hidden behind another.
    switch_per_s: float = 0.0125
    overlap_switch_per_s: float = 0.25
    overlap: float = 0.2
    #: Least weight of an observation, however hidden.
    min_weight: float = 0.05


DEFAULT_STEADY = SteadySettings()

#: From this many log-odds a track's team is sure: right 97% of the time or
#: more on annotated matches.
SURE_ODDS = 4.0
#: Share of teams that were right, by the size of their log-odds (GSR
#: ``valid`` with the app's detections and tracks).
_CHANCE = ((1.5, 0.78), (3.0, 0.93), (5.0, 0.972), (10.0, 0.98), (14.0, 0.995))


def chance_right(odds: float) -> float:
    """How likely a team with these log-odds is right (measured)."""
    x, y = zip(*_CHANCE)
    return float(np.interp(abs(odds), x, y))


def steady(lean: np.ndarray, covered: np.ndarray, time_s: np.ndarray,
           settings: SteadySettings = DEFAULT_STEADY) -> np.ndarray:
    """Log-odds of team 0 for each observation of one track, in order of
    time. ``lean``: positive for team 0; ``covered``: the share of the person
    hidden behind another."""
    n = len(lean)
    if n == 0:
        return np.zeros(0)
    s = settings
    gaps = np.diff(time_s)
    each = min(1.0, float(np.median(gaps)) / s.spacing_s) if n > 1 else 1.0
    says = s.evidence * each * lean * np.clip(1 - covered, s.min_weight, 1.0) ** 2
    rate = np.where(np.maximum(covered[1:], covered[:-1]) > s.overlap, s.overlap_switch_per_s, s.switch_per_s)
    switch = np.clip(rate * gaps, 1e-9, 0.4).tolist()
    says = says.tolist()
    before, after = [says[0]] + [0.0] * (n - 1), [0.0] * n
    for i in range(1, n):
        before[i] = says[i] + _carried(before[i - 1], switch[i - 1])
    for i in range(n - 2, -1, -1):
        after[i] = _carried(after[i + 1] + says[i + 1], switch[i])
    return np.array(before) + np.array(after)


def _carried(odds: float, switch: float) -> float:
    """Log-odds after a step in which the person may have changed."""
    p = 1 / (1 + math.exp(-max(-30.0, min(30.0, odds))))
    p = p * (1 - switch) + (1 - p) * switch
    return math.log(p / (1 - p))

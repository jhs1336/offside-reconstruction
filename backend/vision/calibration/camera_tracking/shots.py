"""Shot-boundary detection: where the broadcast cuts to another camera.

A camera can only be followed within one continuous shot; across a cut the
picture comes from another camera (or the same one, aimed elsewhere), so
the tracker must stop there and the next shot be calibrated afresh. Two
cues decide, for each pair of consecutive frames:

- **Colour.** The hue-saturation histograms of the two frames (``source``).
  They change little while the camera pans or zooms, because the picture
  still shows grass, stands and the same kits, and jump at a cut, by
  several times the shot's own frame-to-frame changes.
- **Motion.** Within a shot the features follow one motion (``flow``);
  across a cut almost none do.

A **cut** is a histogram jump well above the local level that the features
cannot follow, or a jump so large that the features do not matter. Two
views of the same pitch can have much the same colours, so a smaller jump
counts too when almost no feature can be followed across it. A flash (one
bright frame and back) is not a cut: the frames either side of it match. A **transition** (a dissolve, or a graphic wiping across the
picture, as broadcasters do before a replay) shows as several consecutive
pairs that change more than the shot normally does and that the features
follow badly, with different pictures at either end; its frames belong to
neither shot.

Only hard cuts and these simple transitions are handled. Recognising every
kind of broadcast transition (long dissolves, picture-in-picture, slow
wipes over a moving camera) is planned for later; for now the analysis is
restricted to the one continuous shot around the incident.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

from .flow import PairMotion
from .models import Shot, ShotBoundary
from .source import histogram_distance


@dataclass(frozen=True)
class ShotSettings:
    #: A cut changes the histogram by at least this much ...
    cut_histogram: float = 0.2
    #: ... and by this many times the shot's typical frame-to-frame change.
    cut_ratio: float = 3.0
    #: A change this large is a cut even when features still agree.
    certain_cut_histogram: float = 0.45
    #: Where the features are lost entirely, a change of this much, and this
    #: many times the typical, is enough.
    lost_cut_histogram: float = 0.08
    lost_cut_ratio: float = 2.0
    #: Pairs either side giving the typical change.
    window: int = 12
    #: Not a cut when the frames either side of the pair are this close
    #: (as a share of the jump): a flash or a dropped frame.
    flash_share: float = 0.5
    #: Transition: at least this many consecutive pairs (at most
    #: ``transition_max_pairs``) changing by at least ``transition_histogram``
    #: and ``transition_ratio`` times the typical change, followed badly by
    #: the features, between pictures at least ``cut_histogram`` apart.
    transition_histogram: float = 0.06
    transition_ratio: float = 2.0
    transition_min_pairs: int = 3
    transition_max_pairs: int = 50
    #: A pair is followed badly when its compensated difference is this many
    #: times the shot's typical one.
    difference_ratio: float = 2.5
    #: A transition extends over neighbouring pairs the features cannot
    #: follow, or that change by this many times the typical.
    transition_grow_ratio: float = 1.5


def _typical(values: np.ndarray, i: int, window: int, exclude: np.ndarray) -> float:
    lo, hi = max(1, i - window), min(len(values), i + window + 1)
    sel = [values[j] for j in range(lo, hi) if j != i and not exclude[j] and np.isfinite(values[j])]
    return float(np.median(sel)) if sel else float("nan")


def detect_boundaries(indices: Sequence[int], hists: Sequence[np.ndarray], motions: Sequence[PairMotion | None],
                      settings: ShotSettings = ShotSettings()) -> list[ShotBoundary]:
    """Boundaries between consecutive frames of a clip. ``motions[i]`` is the
    pair from frame ``i - 1`` to ``i`` (``None`` for ``i = 0``)."""
    n = len(indices)
    if n < 2:
        return []
    s = settings
    d = np.full(n, np.nan)
    for i in range(1, n):
        d[i] = histogram_distance(hists[i - 1], hists[i])
    followed = np.array([m is not None and m.ok for m in motions])
    diff = np.array([np.nan if m is None or m.compensated_difference is None else m.compensated_difference
                     for m in motions])
    spike = np.zeros(n, dtype=bool)
    spike[1:] = d[1:] >= s.cut_histogram
    typical = np.array([_typical(d, i, s.window, spike) if i else np.nan for i in range(n)])
    typical_diff = np.array([_typical(diff, i, s.window, spike) if i else np.nan for i in range(n)])

    lost = np.array([m is not None and not m.ok and m.followed < 0.3 * max(m.corners, 1) for m in motions])
    cuts = []
    for i in range(1, n):
        base = typical[i] if np.isfinite(typical[i]) else 0.0
        floor, ratio = (s.lost_cut_histogram, s.lost_cut_ratio) if lost[i] else (s.cut_histogram, s.cut_ratio)
        if d[i] < floor or d[i] < ratio * base:
            continue
        if followed[i] and d[i] < s.certain_cut_histogram:
            continue
        # A flash: the picture comes straight back (or this is its return).
        if i + 1 < n and histogram_distance(hists[i - 1], hists[i + 1]) < s.flash_share * d[i]:
            continue
        if i >= 2 and histogram_distance(hists[i - 2], hists[i]) < s.flash_share * d[i]:
            continue
        cuts.append(i)

    # Runs of elevated change that the features follow badly.
    elevated = np.zeros(n, dtype=bool)
    for i in range(1, n):
        base = typical[i] if np.isfinite(typical[i]) else 0.0
        poorly = not followed[i] or (np.isfinite(diff[i]) and np.isfinite(typical_diff[i])
                                     and diff[i] >= s.difference_ratio * max(typical_diff[i], 1.0))
        elevated[i] = d[i] >= max(s.transition_histogram, s.transition_ratio * base) and poorly
    transitions = []
    i = 1
    while i < n:
        if not elevated[i]:
            i += 1
            continue
        j = i
        while j + 1 < n and elevated[j + 1]:
            j += 1

        def grows(k: int) -> bool:
            base = typical[k] if np.isfinite(typical[k]) else 0.0
            return not followed[k] or d[k] >= max(s.transition_histogram, s.transition_grow_ratio * base)

        while i - 1 >= 1 and grows(i - 1):
            i -= 1
        while j + 1 < n and grows(j + 1):
            j += 1
        length = j - i + 1
        if (s.transition_min_pairs <= length <= s.transition_max_pairs
                and histogram_distance(hists[i - 1], hists[j]) >= s.cut_histogram):
            transitions.append((i - 1, j))
        i = j + 1

    out = []
    for a, b in transitions:
        dist = histogram_distance(hists[a], hists[b])
        out.append(ShotBoundary(kind="transition", last_frame=int(indices[a]), first_frame=int(indices[b]),
                                histogram_distance=round(dist, 4)))
    for i in cuts:
        if any(a < i <= b for a, b in transitions):
            continue
        out.append(ShotBoundary(kind="cut", last_frame=int(indices[i - 1]), first_frame=int(indices[i]),
                                histogram_distance=round(float(d[i]), 4)))
    out.sort(key=lambda b: b.first_frame)
    return out


def split_shots(first: int, last: int, boundaries: Sequence[ShotBoundary], incident: int | None = None
                ) -> list[Shot]:
    """The shots between ``first`` and ``last`` (video frame indices)."""
    shots = []
    start = first
    for b in sorted(boundaries, key=lambda b: b.first_frame):
        if b.last_frame >= start:
            shots.append((start, b.last_frame))
        start = b.first_frame
    if start <= last:
        shots.append((start, last))
    return [Shot(first_frame=a, last_frame=b, contains_incident=incident is not None and a <= incident <= b)
            for a, b in shots]

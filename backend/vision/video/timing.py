"""Pure functions for presentation-timestamp (PTS) arithmetic.

Kept free of PyAV so they can be unit-tested with hand-written PTS lists.
"""

from __future__ import annotations

import statistics
from collections.abc import Sequence
from fractions import Fraction

from .models import FrameTiming, Rational


def pts_to_seconds(pts: int, time_base: Fraction) -> float:
    """Convert a PTS in ``time_base`` units to seconds."""
    return float(pts * time_base)


def summarize_frame_timing(
    pts: Sequence[int | None],
    time_base: Fraction,
    last_frame_duration: int | None = None,
) -> FrameTiming:
    """Summarise decoded-frame PTS values.

    ``pts`` must be in decoder output order (presentation order for a
    well-formed stream). ``last_frame_duration`` is the last frame's own
    duration in ``time_base`` units, when the decoder provides one.
    """
    tb = Fraction(time_base)
    present = [p for p in pts if p is not None]

    # Intervals only between neighbouring frames that both have a PTS.
    intervals = [b - a for a, b in zip(pts, pts[1:]) if a is not None and b is not None]
    positive = [d for d in intervals if d > 0]
    non_increasing = sum(1 for d in intervals if d <= 0)

    earliest = min(present) if present else None
    latest = max(present) if present else None

    median_ticks = statistics.median(positive) if positive else None

    if last_frame_duration is not None and last_frame_duration > 0:
        last_duration: float | int | None = last_frame_duration
        last_duration_source: str | None = "frame"
    elif median_ticks is not None:
        last_duration = median_ticks
        last_duration_source = "median_interval"
    else:
        last_duration = None
        last_duration_source = None

    presented_duration_s = None
    if earliest is not None and latest is not None and last_duration is not None:
        presented_duration_s = float((latest - earliest) * tb) + float(last_duration * tb)

    measured_frame_rate = None
    if earliest is not None and latest is not None and latest > earliest:
        measured_frame_rate = (len(present) - 1) / float((latest - earliest) * tb)

    # Timestamps are quantised to whole ticks, so a constant-rate stream can
    # still alternate by one tick (e.g. 29.97 fps in a 1/1000 time base gives
    # 33, 33, 34 ms). Only a spread of more than one tick counts as variable.
    is_vfr = len(positive) >= 2 and (max(positive) - min(positive)) > 1

    return FrameTiming(
        time_base=Rational.from_fraction(tb),
        pts=list(pts),
        frame_count=len(pts),
        frames_missing_pts=len(pts) - len(present),
        earliest_pts=earliest,
        latest_pts=latest,
        earliest_time_s=pts_to_seconds(earliest, tb) if earliest is not None else None,
        latest_time_s=pts_to_seconds(latest, tb) if latest is not None else None,
        presented_duration_s=presented_duration_s,
        last_frame_duration_source=last_duration_source,
        min_frame_interval_s=pts_to_seconds(min(positive), tb) if positive else None,
        median_frame_interval_s=float(median_ticks * tb) if median_ticks is not None else None,
        max_frame_interval_s=pts_to_seconds(max(positive), tb) if positive else None,
        measured_frame_rate=measured_frame_rate,
        is_variable_frame_rate=is_vfr,
        non_increasing_pts_count=non_increasing,
    )

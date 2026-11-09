"""Presentation-order index of a video's frames, built from probed PTS.

Answers "which frame is shown at time t", "what is the next/previous frame"
and "which frames surround this one" using the measured PTS of every frame.
Nothing here computes a timestamp as ``frame_index / frame_rate``.
"""

from __future__ import annotations

import bisect
from collections.abc import Iterable
from decimal import Decimal
from fractions import Fraction

from .models import VideoProbe

TimeLike = Fraction | Decimal | int | float | str


class FrameNotFoundError(LookupError):
    """No frame exists with the requested PTS or position."""


def to_fraction(value: TimeLike) -> Fraction:
    """Convert a time in seconds to an exact Fraction.

    Floats go through their shortest decimal form, so ``0.52`` becomes
    exactly 13/25 rather than the nearest binary value. Without this a time
    that lands exactly on a frame could round down to the previous frame.
    """
    if isinstance(value, bool):
        raise TypeError("A time must be a number, not a bool.")
    if isinstance(value, float):
        return Fraction(repr(value))
    return Fraction(value)


class FrameIndex:
    """Sorted, de-duplicated PTS of every decoded frame of one stream."""

    def __init__(self, pts: Iterable[int | None], time_base: Fraction) -> None:
        valid = sorted({p for p in pts if p is not None})
        if not valid:
            raise ValueError("No decoded frame has a PTS.")
        self._pts: list[int] = valid
        self._positions = {p: i for i, p in enumerate(valid)}
        self.time_base = Fraction(time_base)

    @classmethod
    def from_probe(cls, probe: VideoProbe) -> FrameIndex:
        timing = probe.frame_timing
        return cls(timing.pts, timing.time_base.to_fraction())

    def __len__(self) -> int:
        return len(self._pts)

    @property
    def pts(self) -> tuple[int, ...]:
        return tuple(self._pts)

    @property
    def first_pts(self) -> int:
        return self._pts[0]

    @property
    def last_pts(self) -> int:
        return self._pts[-1]

    def time_of(self, pts: int) -> Fraction:
        """Exact presentation time of ``pts`` in seconds."""
        return pts * self.time_base

    def seconds_of(self, pts: int) -> float:
        return float(pts * self.time_base)

    def contains(self, pts: int) -> bool:
        return pts in self._positions

    def position_of(self, pts: int) -> int:
        """Position of ``pts`` in presentation order (0 = first frame)."""
        try:
            return self._positions[pts]
        except KeyError:
            raise FrameNotFoundError(f"No frame has PTS {pts}.") from None

    def pts_at(self, position: int) -> int:
        if not 0 <= position < len(self._pts):
            raise FrameNotFoundError(
                f"Frame position {position} is outside 0..{len(self._pts) - 1}."
            )
        return self._pts[position]

    def frame_at_time(self, seconds: TimeLike) -> int:
        """PTS of the frame on screen at ``seconds``.

        That is the last frame whose PTS is at or before the time. Times
        before the first frame return the first frame; times after the last
        frame return the last frame.
        """
        ticks = to_fraction(seconds) / self.time_base
        i = bisect.bisect_right(self._pts, ticks) - 1
        return self._pts[max(i, 0)]

    def step(self, pts: int, offset: int) -> int | None:
        """PTS ``offset`` frames from ``pts``, or None past either end."""
        target = self.position_of(pts) + offset
        if 0 <= target < len(self._pts):
            return self._pts[target]
        return None

    def window(self, pts: int, before: int, after: int) -> list[int]:
        """PTS of up to ``before`` frames before ``pts``, ``pts`` itself, and
        up to ``after`` frames after it, clipped at the ends of the video."""
        if before < 0 or after < 0:
            raise ValueError("before and after must be zero or positive.")
        centre = self.position_of(pts)
        start = max(centre - before, 0)
        stop = min(centre + after + 1, len(self._pts))
        return self._pts[start:stop]

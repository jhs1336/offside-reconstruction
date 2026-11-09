"""PTS summary tests on hand-written timestamp lists (no video files)."""

from fractions import Fraction

import pytest

from backend.vision.video import pts_to_seconds, summarize_frame_timing

MS = Fraction(1, 1000)


def test_pts_to_seconds_uses_the_time_base() -> None:
    assert pts_to_seconds(90_000, Fraction(1, 90_000)) == 1.0
    assert pts_to_seconds(1001, Fraction(1, 30_000)) == pytest.approx(1001 / 30_000)


def test_constant_rate_stream() -> None:
    timing = summarize_frame_timing([0, 1, 2, 3, 4], Fraction(1, 25))

    assert timing.frame_count == 5
    assert timing.measured_frame_rate == pytest.approx(25.0)
    assert timing.median_frame_interval_s == pytest.approx(0.04)
    assert not timing.is_variable_frame_rate
    # 4 intervals between first and last frame, plus the last frame's own
    # duration (median interval, since none was supplied).
    assert timing.presented_duration_s == pytest.approx(0.2)
    assert timing.last_frame_duration_source == "median_interval"


def test_nonzero_start_is_kept_not_shifted_to_zero() -> None:
    timing = summarize_frame_timing([2000, 2040, 2080], MS)

    assert timing.earliest_pts == 2000
    assert timing.earliest_time_s == pytest.approx(2.0)
    assert timing.latest_time_s == pytest.approx(2.08)
    assert timing.pts == [2000, 2040, 2080]


def test_one_tick_rounding_jitter_is_not_variable_frame_rate() -> None:
    # 29.97 fps in a millisecond time base alternates 33 and 34 ms.
    timing = summarize_frame_timing([0, 33, 67, 100, 133, 167, 200], MS)

    assert not timing.is_variable_frame_rate
    assert timing.measured_frame_rate == pytest.approx(30.0)


def test_variable_frame_rate_is_detected() -> None:
    timing = summarize_frame_timing([0, 40, 80, 160, 240], MS)

    assert timing.is_variable_frame_rate
    assert timing.min_frame_interval_s == pytest.approx(0.04)
    assert timing.max_frame_interval_s == pytest.approx(0.08)
    # Measured from PTS: 4 intervals over 0.24 s, not a header value.
    assert timing.measured_frame_rate == pytest.approx(4 / 0.24)


def test_missing_pts_are_counted_and_never_invented() -> None:
    timing = summarize_frame_timing([0, None, 80], MS)

    assert timing.frames_missing_pts == 1
    assert timing.pts == [0, None, 80]
    # No interval is computed across the gap.
    assert timing.median_frame_interval_s is None


def test_non_increasing_pts_are_counted() -> None:
    timing = summarize_frame_timing([0, 40, 40, 30, 80], MS)

    assert timing.non_increasing_pts_count == 2


def test_last_frame_duration_from_the_frame_is_preferred() -> None:
    timing = summarize_frame_timing([0, 40, 80], MS, last_frame_duration=20)

    assert timing.last_frame_duration_source == "frame"
    assert timing.presented_duration_s == pytest.approx(0.1)


def test_single_frame() -> None:
    timing = summarize_frame_timing([500], MS)

    assert timing.frame_count == 1
    assert timing.earliest_time_s == pytest.approx(0.5)
    assert timing.measured_frame_rate is None
    assert timing.presented_duration_s is None
    assert not timing.is_variable_frame_rate

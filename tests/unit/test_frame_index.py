"""FrameIndex tests on hand-written PTS lists (no video files)."""

from decimal import Decimal
from fractions import Fraction

import pytest

from backend.vision.video.frame_index import FrameIndex, FrameNotFoundError, to_fraction

MS = Fraction(1, 1000)
# Variable frame rate: 40 ms intervals, then 80 ms intervals.
VFR_PTS = [0, 40, 80, 120, 160, 200, 280, 360, 440, 520]


@pytest.fixture
def vfr() -> FrameIndex:
    return FrameIndex(VFR_PTS, MS)


def test_frame_at_time_returns_the_frame_on_screen(vfr: FrameIndex) -> None:
    assert vfr.frame_at_time(0.3) == 280  # 280 ms is shown until 360 ms
    assert vfr.frame_at_time(0.2799) == 200
    assert vfr.frame_at_time(Fraction(13, 25)) == 520


def test_exact_float_times_do_not_round_to_the_previous_frame(vfr: FrameIndex) -> None:
    # float 0.36 is slightly below 0.36; an exact binary conversion would
    # land on the 280 ms frame instead of the 360 ms frame.
    assert Fraction(0.36) < Fraction(36, 100)
    assert vfr.frame_at_time(0.36) == 360
    assert vfr.frame_at_time("0.36") == 360
    assert vfr.frame_at_time(Decimal("0.36")) == 360


def test_times_outside_the_video_clamp_to_the_ends(vfr: FrameIndex) -> None:
    assert vfr.frame_at_time(-5) == 0
    assert vfr.frame_at_time(60) == 520


def test_variable_rate_times_do_not_follow_index_over_fps(vfr: FrameIndex) -> None:
    # At a nominal 25 fps, position 9 would be 0.36 s. Its real time is 0.52 s.
    assert vfr.seconds_of(vfr.pts_at(9)) == pytest.approx(0.52)


def test_nonzero_start(vfr: FrameIndex) -> None:
    index = FrameIndex([2000, 2040, 2080], MS)
    assert index.frame_at_time(0) == 2000
    assert index.frame_at_time(2.05) == 2040
    assert index.time_of(2000) == 2


def test_step_moves_by_decoded_frames(vfr: FrameIndex) -> None:
    assert vfr.step(200, 1) == 280
    assert vfr.step(280, -1) == 200
    assert vfr.step(0, -1) is None
    assert vfr.step(520, 1) is None


def test_window_is_clipped_at_both_ends(vfr: FrameIndex) -> None:
    assert vfr.window(200, 2, 2) == [120, 160, 200, 280, 360]
    assert vfr.window(40, 3, 1) == [0, 40, 80]
    assert vfr.window(520, 1, 3) == [440, 520]
    with pytest.raises(ValueError):
        vfr.window(200, -1, 0)


def test_unknown_pts_is_rejected(vfr: FrameIndex) -> None:
    with pytest.raises(FrameNotFoundError):
        vfr.position_of(41)
    with pytest.raises(FrameNotFoundError):
        vfr.step(41, 1)
    with pytest.raises(FrameNotFoundError):
        vfr.pts_at(10)


def test_index_sorts_deduplicates_and_skips_missing_pts() -> None:
    index = FrameIndex([80, None, 0, 40, 40], MS)
    assert index.pts == (0, 40, 80)


def test_index_needs_at_least_one_pts() -> None:
    with pytest.raises(ValueError):
        FrameIndex([None, None], MS)


def test_to_fraction_rejects_bools() -> None:
    with pytest.raises(TypeError):
        to_fraction(True)

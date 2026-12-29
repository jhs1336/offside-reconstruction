"""Tests for how far apart two calibrations of one frame put the pitch."""

from __future__ import annotations

import numpy as np

from backend.vision.calibration.compare import marking_distances
from backend.vision.calibration.models import PitchDimensions
from backend.vision.calibration.pitch_model import DEFAULT_PITCH
from tests.unit.synthetic_broadcast import CENTRE, broadcast_camera

W, H = 960, 540
LENS = 0.03
#: The left penalty area, with the halfway line in view.
CAMERA = broadcast_camera(CENTRE, -20.0, 12.0, 1100.0, W, H, lens_k=LENS)
GROUND = CAMERA.ground_homography()


def slid(dx: float) -> np.ndarray:
    """The pitch ``dx`` metres along."""
    return GROUND @ np.array([[1.0, 0, dx], [0, 1.0, 0], [0, 0, 1.0]])


def test_the_same_calibration_is_nowhere_apart() -> None:
    d = marking_distances(GROUND, LENS, DEFAULT_PITCH, GROUND, W, H, LENS)
    assert len(d) > 100 and d.max() < 0.2


def test_a_lens_left_out_shows_near_the_edges() -> None:
    d = marking_distances(GROUND, LENS, DEFAULT_PITCH, GROUND, W, H, 0.0)
    assert np.median(d) < 4 < d.max()


def test_a_pitch_put_elsewhere_is_apart_by_as_much() -> None:
    near, far = (marking_distances(GROUND, LENS, DEFAULT_PITCH, slid(dx), W, H, LENS) for dx in (1.0, 4.0))
    assert 5 < near.max() < far.max() and np.median(far) > 10


def test_pitches_of_different_sizes_agree_where_their_lines_do() -> None:
    """A longer pitch, seen from its left end: what is in view did not move,
    but the halfway line did."""
    longer = PitchDimensions(length=109.0)
    d = marking_distances(GROUND, LENS, DEFAULT_PITCH, GROUND, W, H, LENS, longer)
    assert np.median(d) < 0.5 and d.max() > 10


def test_a_marking_behind_the_other_camera_is_infinitely_far() -> None:
    away = broadcast_camera(CENTRE, 160.0, 12.0, 1100.0, W, H).ground_homography()
    assert np.isinf(marking_distances(GROUND, LENS, DEFAULT_PITCH, away, W, H)).any()

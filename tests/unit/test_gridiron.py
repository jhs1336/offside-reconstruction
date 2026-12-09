"""Soccer on a football field: the football template, football lines in the
manual solver, and the automatic finder without the network."""

from __future__ import annotations

import numpy as np
import pytest

from backend.vision.calibration import LineCorrespondence, PitchDimensions, markings, solve, straight_line_map
from backend.vision.calibration import homography as hg
from backend.vision.calibration.camera_model import look_at
from backend.vision.calibration.gridiron.template import (
    YARD_LINE_STEP_M,
    field,
    football_lines,
    pitch_lines,
    start_offset,
)
from backend.vision.calibration.line_solver import SizeFit

W, H = 1920, 1080
D = PitchDimensions()


def test_the_football_fields_of_each_standard() -> None:
    nfl, canada = field("nfl"), field("canadian")
    assert nfl.length_m == pytest.approx(91.44) and nfl.width_m == pytest.approx(48.768)
    assert canada.length_m == pytest.approx(100.584) and canada.width_m == pytest.approx(59.436)
    assert field("us_high_school").hash_from_sideline_m < field("us_college").hash_from_sideline_m \
        < nfl.hash_from_sideline_m
    ids = [i for i, *_ in football_lines(nfl)]
    assert "football_yard_50" in ids and "football_yard_left_10" in ids and "football_yard_right_10" in ids
    assert "football_yard_55" in [i for i, *_ in football_lines(canada)]
    x0, z0 = start_offset(nfl, D)
    assert x0 + nfl.length_m / 2 == pytest.approx(D.length / 2)  # centred: a start, not a measurement
    left_10 = next(line for line in pitch_lines(nfl, D) if line.id == "football_yard_left_10")
    assert left_10.a[0] == pytest.approx(x0 + 2 * YARD_LINE_STEP_M)


def test_football_lines_place_the_football_field_on_the_pitch() -> None:
    nfl = field("nfl")
    true = PitchDimensions(width=60.0)
    shift = np.array([3.0, -2.0])
    cam = look_at([60.0, 8.0, 75.0], [95.0, 0.0, 30.0], 1600.0, W, H)
    h = cam.ground_homography()
    real, named = straight_line_map(true), straight_line_map(D)
    lines = []
    for i in ("penalty_area_right_front", "penalty_area_right_top", "penalty_area_right_bottom", "goal_line_right"):
        a, b = np.array(real[i].a), np.array(real[i].b)
        e = hg.apply(h, np.array([a + 0.2 * (b - a), a + 0.8 * (b - a)]))
        n = named[i]
        lines.append(LineCorrespondence(line_id=i, u1=e[0, 0], v1=e[0, 1], u2=e[1, 0], v2=e[1, 1], x1=n.a[0],
                                        z1=n.a[1], x2=n.b[0], z2=n.b[1]))
    true_lines = {line.id: line for line in pitch_lines(nfl, true)}
    named_lines = {line.id: line for line in pitch_lines(nfl, D)}
    for i in ("football_yard_right_10", "football_yard_right_20", "football_yard_right_30", "football_sideline_bottom"):
        a, b = np.array(true_lines[i].a) + shift, np.array(true_lines[i].b) + shift
        e = hg.apply(h, np.array([a + 0.3 * (b - a), a + 0.7 * (b - a)]))
        n = named_lines[i]
        lines.append(LineCorrespondence(line_id=i, u1=e[0, 0], v1=e[0, 1], u2=e[1, 0], v2=e[1, 1], x1=n.a[0],
                                        z1=n.a[1], x2=n.b[0], z2=n.b[1], football=True))
    fit = solve([], W, H, D, lines, SizeFit())
    assert fit.status == "ok" and fit.quality.rating == "good"
    assert fit.football is not None and fit.football.x_measured and fit.football.z_measured
    assert fit.football.shift_x_m == pytest.approx(3.0, abs=0.3)
    # No soccer touchline in view: the width is not measured, and the
    # football field is placed relative to the penalty area at that width.
    assert not fit.size.width_measured

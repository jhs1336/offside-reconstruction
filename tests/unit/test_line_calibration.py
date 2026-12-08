"""Manual calibration with drawn lines: the straight-line template and the
joint point and line fit (``line_solver``)."""

from __future__ import annotations

import numpy as np
import pytest

from backend.vision.calibration import (
    Correspondence,
    LineCorrespondence,
    PitchDimensions,
    landmark_map,
    solve,
    straight_line_map,
    straight_lines,
)
from backend.vision.calibration import homography as hg

D = PitchDimensions()
W, H = 1920, 1080
# A broadcast-like view of the whole pitch from the side.
H_TRUE = np.array([[8.0, -3.0, 300.0], [0.5, 2.0, 200.0], [0.0005, -0.004, 1.0]])
LINES = straight_line_map(D)
LANDMARKS = landmark_map(D)


def drawn(line_id: str, t1: float = 0.2, t2: float = 0.7, noise: np.ndarray | None = None,
          as_id: str | None = None) -> LineCorrespondence:
    """``line_id`` drawn between fractions ``t1`` and ``t2`` of its template
    stretch, named ``as_id`` (another line, to make a mistake)."""
    line = LINES[line_id]
    a, b = np.array(line.a), np.array(line.b)
    ends = hg.apply(H_TRUE, np.array([a + t1 * (b - a), a + t2 * (b - a)]))
    if noise is not None:
        ends = ends + noise
    named = LINES[as_id or line_id]
    return LineCorrespondence(line_id=named.id, u1=ends[0, 0], v1=ends[0, 1], u2=ends[1, 0], v2=ends[1, 1],
                              x1=named.a[0], z1=named.a[1], x2=named.b[0], z2=named.b[1])


def clicked(landmark_id: str) -> Correspondence:
    lm = LANDMARKS[landmark_id]
    (u, v), = hg.apply(H_TRUE, np.array([[lm.x, lm.z]]))
    return Correspondence(landmark_id=landmark_id, u=u, v=v, x=lm.x, z=lm.z)


def mapped(fit, points) -> np.ndarray:
    return hg.apply(np.array(fit.homography_pitch_to_image), np.array(points, dtype=float))


def test_the_template_has_every_straight_line_once() -> None:
    lines = straight_lines(D)
    ids = [line.id for line in lines]
    assert len(ids) == len(set(ids)) == 17
    assert {"touchline_top", "goal_line_left", "halfway_line", "penalty_area_right_front",
            "goal_area_left_bottom"} <= set(ids)
    front = LINES["penalty_area_left_front"]
    assert front.a[0] == front.b[0] == pytest.approx(D.penalty_area_depth)
    assert LINES["goal_area_right_top"].a == (D.length, D.width / 2 - D.goal_area_width / 2)


def test_four_lines_fix_the_pitch_exactly() -> None:
    fit = solve([], W, H, D, [drawn("touchline_top", 0.2, 0.6), drawn("touchline_bottom", 0.1, 0.5),
                              drawn("halfway_line", 0.1, 0.9), drawn("penalty_area_left_front", 0.2, 0.8)])
    assert fit.status == "ok" and fit.method == "exact"
    assert fit.quality.rating == "unchecked"
    probe = [(30, 30), (60, 10), (100, 60)]
    assert np.abs(mapped(fit, probe) - hg.apply(H_TRUE, np.array(probe, float))).max() < 1e-6
    assert len(fit.line_residuals) == 4 and all(r.inlier for r in fit.line_residuals)


def test_where_a_line_is_drawn_along_it_does_not_matter() -> None:
    a = solve([], W, H, D, [drawn("touchline_top", 0.1, 0.3), drawn("touchline_bottom"), drawn("halfway_line"),
                            drawn("goal_line_left")])
    b = solve([], W, H, D, [drawn("touchline_top", 0.5, 0.9), drawn("touchline_bottom"), drawn("halfway_line"),
                            drawn("goal_line_left")])
    probe = [(20, 20), (80, 50)]
    assert np.abs(mapped(a, probe) - mapped(b, probe)).max() < 1e-6


def test_points_and_lines_fit_together_with_noise() -> None:
    rng = np.random.default_rng(0)
    lines = [drawn(i, noise=rng.normal(0, 0.8, (2, 2)))
             for i in ("touchline_top", "touchline_bottom", "halfway_line", "penalty_area_left_front")]
    fit = solve([clicked("centre_spot"), clicked("corner_top_left")], W, H, D, lines)
    assert fit.status == "ok" and fit.method == "least_squares"
    assert fit.quality.rating == "good"
    assert fit.quality.point_count == 2 and fit.quality.line_count == 4
    assert fit.quality.rms_image_px < 2.0
    assert all(r.leave_one_out_px is not None for r in fit.residuals + fit.line_residuals)


def test_lines_all_one_way_do_not_fix_the_pitch() -> None:
    fit = solve([], W, H, D, [drawn("touchline_top"), drawn("touchline_bottom"), drawn("penalty_area_left_top"),
                              drawn("goal_area_left_top")])
    assert fit.status == "degenerate"
    assert "do not fix the pitch" in fit.warnings[0]


def test_a_mislabelled_line_is_rejected() -> None:
    rng = np.random.default_rng(1)
    lines = [drawn(i, noise=rng.normal(0, 0.8, (2, 2)))
             for i in ("touchline_top", "touchline_bottom", "halfway_line", "penalty_area_left_front",
                       "goal_area_left_front")]
    wrong = drawn("goal_line_left", as_id="penalty_area_left_bottom")
    fit = solve([clicked("centre_spot")], W, H, D, lines + [wrong])
    assert fit.status == "ok"
    rejected = [r.line_id for r in fit.line_residuals if not r.inlier]
    assert rejected == ["penalty_area_left_bottom"]
    assert fit.quality.line_inlier_count == 5
    assert any("penalty_area_left_bottom" in w for w in fit.warnings)


def test_too_few_points_and_lines() -> None:
    fit = solve([clicked("centre_spot")], W, H, D, [drawn("touchline_top"), drawn("halfway_line")])
    assert fit.status == "insufficient_points"
    assert "3 so far" in fit.warnings[0]


def test_a_line_drawn_twice_or_too_short_is_refused() -> None:
    with pytest.raises(ValueError, match="only once"):
        solve([], W, H, D, [drawn("touchline_top"), drawn("touchline_top", 0.5, 0.9)])
    with pytest.raises(ValueError, match="too short"):
        solve([], W, H, D, [drawn("touchline_top", 0.5, 0.5001)])


def test_points_alone_still_use_the_point_solver() -> None:
    ids = ["corner_top_left", "corner_bottom_left", "halfway_top", "halfway_bottom", "centre_spot",
           "centre_circle_top"]
    fit = solve([clicked(i) for i in ids], W, H, D)
    assert fit.status == "ok" and fit.method == "ransac"
    assert fit.line_residuals == []


def test_lines_all_running_one_way_in_the_image_are_reported_loose() -> None:
    from backend.vision.calibration.camera_model import look_at

    # Low beyond the bottom touchline, zoomed in on the right penalty area
    # from far along the pitch: both ways of line run nearly level.
    camera = look_at([40.0, 7.0, 120.0], [100.0, 0.0, 34.0], 3000.0, W, H)
    rng = np.random.default_rng(2)
    lines = []
    for line_id in ("goal_line_right", "penalty_area_right_front", "goal_area_right_front",
                    "penalty_area_right_top", "penalty_area_right_bottom"):
        line = LINES[line_id]
        a, b = np.array(line.a), np.array(line.b)
        world = np.array([[*(a + t * (b - a))] for t in (0.1, 0.9)])
        e1, e2 = camera.project(np.column_stack([world[:, 0], np.zeros(2), world[:, 1]]))[0]
        e1, e2 = e1 + rng.normal(0, 0.5, 2), e2 + rng.normal(0, 0.5, 2)
        lines.append(LineCorrespondence(line_id=line_id, u1=e1[0], v1=e1[1], u2=e2[0], v2=e2[1], x1=line.a[0],
                                        z1=line.a[1], x2=line.b[0], z2=line.b[1]))
    ends = np.array([[(c.u1, c.v1), (c.u2, c.v2)] for c in lines])
    assert ends[..., 0].min() >= 0 and ends[..., 0].max() <= W and ends[..., 1].min() >= 0 and ends[..., 1].max() <= H
    slopes = np.degrees(np.arctan2(np.abs(ends[:, 1, 1] - ends[:, 0, 1]), np.abs(ends[:, 1, 0] - ends[:, 0, 0])))
    assert slopes.max() < 20  # all near level
    fit = solve([], W, H, D, lines)
    assert fit.status == "ok"
    assert fit.quality.spread_px is None or fit.quality.spread_px > 10
    assert any("loose" in w for w in fit.warnings)


def test_lines_running_two_ways_are_not_loose() -> None:
    rng = np.random.default_rng(3)
    lines = [drawn(i, noise=rng.normal(0, 0.5, (2, 2)))
             for i in ("touchline_top", "touchline_bottom", "halfway_line", "penalty_area_left_front",
                       "goal_line_left")]
    fit = solve([], W, H, D, lines)
    assert fit.quality.spread_px is not None and fit.quality.spread_px < 10
    assert not any("loose" in w for w in fit.warnings)


# --- Pitch size -------------------------------------------------------------

def _evidence_on(true: PitchDimensions, point_ids, line_ids, noise: float = 0.5, seed: int = 4):
    """Clicks and lines made on a pitch of size ``true``, named against the
    default template (as the API resolves them before the fit)."""
    rng = np.random.default_rng(seed)
    real_lm, real_ln = landmark_map(true), straight_line_map(true)
    points = []
    for i in point_ids:
        (u, v), = hg.apply(H_TRUE, np.array([[real_lm[i].x, real_lm[i].z]])) + rng.normal(0, noise, (1, 2))
        points.append(Correspondence(landmark_id=i, u=u, v=v, x=LANDMARKS[i].x, z=LANDMARKS[i].z))
    lines = []
    for i in line_ids:
        a, b = np.array(real_ln[i].a), np.array(real_ln[i].b)
        e = hg.apply(H_TRUE, np.array([a + 0.2 * (b - a), a + 0.8 * (b - a)])) + rng.normal(0, noise, (2, 2))
        named = LINES[i]
        lines.append(LineCorrespondence(line_id=i, u1=e[0, 0], v1=e[0, 1], u2=e[1, 0], v2=e[1, 1],
                                        x1=named.a[0], z1=named.a[1], x2=named.b[0], z2=named.b[1]))
    return points, lines


def test_a_narrower_pitch_is_measured_and_nothing_is_rejected() -> None:
    from backend.vision.calibration.line_solver import SizeFit

    true = PitchDimensions(length=105, width=60)
    points, lines = _evidence_on(true, ["corner_top_right", "right_penalty_area_corner_top",
                                        "right_penalty_area_corner_bottom", "right_goal_area_corner_top"],
                                 ["touchline_top", "touchline_bottom", "goal_line_right",
                                  "penalty_area_right_front"])
    fixed = solve(points, W, H, D, lines)
    assert not all(r.inlier for r in fixed.residuals + fixed.line_residuals) or fixed.quality.rms_image_px > 3

    fit = solve(points, W, H, D, lines, SizeFit())
    assert fit.status == "ok" and fit.quality.rating == "good"
    assert all(r.inlier for r in fit.residuals + fit.line_residuals)
    assert fit.size.width_measured and fit.size.width_sd_m < 1.0
    assert abs(fit.size.width_m - 60) < 2 * fit.size.width_sd_m
    assert fit.dimensions.width == fit.size.width_m
    # Everything is at one end, so the length cannot be told; it stays as given.
    assert not fit.size.length_measured and fit.dimensions.length == 105


def test_evidence_that_cannot_see_the_size_leaves_it_as_given() -> None:
    from backend.vision.calibration.line_solver import SizeFit

    ids = ["left_penalty_area_goal_line_top", "left_penalty_area_corner_top", "left_penalty_area_corner_bottom",
           "left_penalty_area_goal_line_bottom", "left_goal_area_corner_top", "left_penalty_spot"]
    fit = solve([clicked(i) for i in ids], W, H, D, size=SizeFit())
    assert fit.status == "ok"
    assert not fit.size.width_measured and not fit.size.length_measured
    assert (fit.dimensions.length, fit.dimensions.width) == (105, 68)


def test_the_outline_alone_cannot_tell_the_size() -> None:
    from backend.vision.calibration.line_solver import SizeFit

    # A bigger or smaller pitch's outline is the same outline seen through
    # another homography: only markings of fixed size (boxes, circle) tell.
    true = PitchDimensions(length=100, width=64)
    points, lines = _evidence_on(true, ["corner_top_left", "corner_top_right", "corner_bottom_left", "centre_spot"],
                                 ["touchline_top", "touchline_bottom", "goal_line_left", "goal_line_right",
                                  "halfway_line"])
    fit = solve(points, W, H, D, lines, SizeFit())
    assert fit.status == "ok"
    assert not fit.size.length_measured and not fit.size.width_measured


def test_both_ends_with_their_boxes_measure_the_length() -> None:
    from backend.vision.calibration.line_solver import SizeFit

    true = PitchDimensions(length=100, width=64)
    points, lines = _evidence_on(true, ["corner_top_left", "corner_top_right", "left_penalty_area_corner_top",
                                        "right_penalty_area_corner_top", "left_penalty_area_corner_bottom",
                                        "right_penalty_area_corner_bottom"],
                                 ["touchline_top", "goal_line_left", "goal_line_right", "penalty_area_left_front",
                                  "penalty_area_right_front"])
    fit = solve(points, W, H, D, lines, SizeFit())
    assert fit.size.length_measured and abs(fit.size.length_m - 100) < max(0.5, 2 * fit.size.length_sd_m)
    assert fit.size.width_measured and abs(fit.size.width_m - 64) < max(0.5, 2 * fit.size.width_sd_m)


def test_a_known_size_is_held() -> None:
    from backend.vision.calibration.line_solver import SizeFit

    true = PitchDimensions(length=105, width=60)
    points, lines = _evidence_on(true, ["corner_top_right", "right_penalty_area_corner_top"],
                                 ["touchline_top", "touchline_bottom", "goal_line_right",
                                  "penalty_area_right_front"])
    fit = solve(points, W, H, D, lines, SizeFit(width=False))
    assert fit.size.width_fixed and not fit.size.width_measured and fit.dimensions.width == 68

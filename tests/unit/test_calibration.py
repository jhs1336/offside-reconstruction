"""Pitch template and homography solver tests on synthetic correspondences.

Image points are made by pushing known landmarks through a known
pitch-to-image homography, so the fitted matrix and residuals are known.
"""

from __future__ import annotations

import math

import numpy as np
import pytest

from backend.vision.calibration import (
    Correspondence,
    PitchDimensions,
    landmark_map,
    landmarks,
    markings,
    solve,
)
from backend.vision.calibration import homography as hg
from backend.vision.calibration.pitch_model import penalty_arc_half_angle

# A camera above the near touchline looking at the left half of the pitch.
H_TRUE = np.array([[9.0, -2.0, 150.0], [0.3, 4.0, 120.0], [0.0, 0.004, 1.0]])
W, H = 1280, 720
LANDMARKS = landmark_map()
BOX = [
    "left_penalty_area_goal_line_top",
    "left_penalty_area_corner_top",
    "left_penalty_area_corner_bottom",
    "left_penalty_area_goal_line_bottom",
]
MORE = ["left_penalty_spot", "left_goal_area_corner_top", "halfway_top", "centre_spot"]


def _pairs(ids: list[str], h: np.ndarray = H_TRUE) -> list[Correspondence]:
    uv = hg.apply(h, [(LANDMARKS[i].x, LANDMARKS[i].z) for i in ids])
    return [
        Correspondence(landmark_id=i, u=float(u), v=float(v), x=LANDMARKS[i].x, z=LANDMARKS[i].z)
        for i, (u, v) in zip(ids, uv)
    ]


def _matrix(m: list[list[float]] | None) -> np.ndarray:
    assert m is not None
    return np.array(m)


def test_landmarks_are_unique_and_on_the_pitch() -> None:
    items = landmarks()
    assert len({lm.id for lm in items}) == len(items)
    marking_ids = {m.id for m in markings()}
    for lm in items:
        assert 0 <= lm.x <= 105 and 0 <= lm.z <= 68, lm.id
        assert set(lm.lines) <= marking_ids, lm.id


def test_landmark_positions_follow_the_laws_of_the_game() -> None:
    assert (LANDMARKS["corner_bottom_right"].x, LANDMARKS["corner_bottom_right"].z) == (105, 68)
    assert (LANDMARKS["halfway_top"].x, LANDMARKS["halfway_top"].z) == (52.5, 0)
    assert LANDMARKS["left_penalty_area_corner_top"].x == 16.5
    assert LANDMARKS["left_penalty_area_corner_top"].z == pytest.approx(34 - 20.16)
    assert LANDMARKS["right_penalty_area_goal_line_bottom"].x == 105
    assert LANDMARKS["right_penalty_area_goal_line_bottom"].z == pytest.approx(34 + 20.16)
    assert LANDMARKS["right_penalty_spot"].x == 94
    assert LANDMARKS["centre_circle_top"].z == pytest.approx(34 - 9.15)


def test_penalty_arc_points_lie_on_the_arc_and_the_area_line() -> None:
    for side, spot_x in (("left", 11.0), ("right", 94.0)):
        for end in ("top", "bottom"):
            lm = LANDMARKS[f"{side}_penalty_arc_{end}"]
            assert math.hypot(lm.x - spot_x, lm.z - 34) == pytest.approx(9.15)
            assert lm.x == (16.5 if side == "left" else 88.5)
    # cos(half angle) = (16.5 - 11) / 9.15
    assert math.degrees(penalty_arc_half_angle(PitchDimensions())) == pytest.approx(53.05, abs=0.01)


def test_centre_circle_edges_are_approximate_points_on_the_circle() -> None:
    for id_, x in (("centre_circle_left", 52.5 - 9.15), ("centre_circle_right", 52.5 + 9.15)):
        lm = LANDMARKS[id_]
        assert (lm.x, lm.z) == (pytest.approx(x), 34)
        assert lm.approximate is True
        assert lm.lines == ("centre_circle",)
    # Every other landmark is a well-defined point.
    assert {lm.id for lm in landmarks() if lm.approximate} == {"centre_circle_left",
                                                               "centre_circle_right"}


def test_landmarks_scale_with_pitch_size() -> None:
    small = landmark_map(PitchDimensions(length=100, width=64))
    assert small["corner_bottom_right"].x == 100
    assert small["right_penalty_area_corner_top"].x == 83.5
    assert small["left_penalty_area_corner_top"].z == pytest.approx(32 - 20.16)


def test_pitch_dimensions_are_validated() -> None:
    with pytest.raises(ValueError):
        PitchDimensions(length=80)
    with pytest.raises(ValueError):
        PitchDimensions(penalty_area_width=80)


def test_four_points_give_the_exact_homography_in_the_right_direction() -> None:
    fit = solve(_pairs(BOX), W, H)
    assert fit.status == "ok" and fit.method == "exact"
    assert fit.quality is not None and fit.quality.rating == "unchecked"
    h_img_to_pitch = _matrix(fit.homography_image_to_pitch)
    h_pitch_to_img = _matrix(fit.homography_pitch_to_image)
    # [x, z, 1] ~ H_image_to_pitch [u, v, 1]: every landmark, not only the
    # four used, maps back to its pitch position. 1 mm allows for OpenCV's
    # rounding when extrapolating ~100 m beyond the four points.
    for lm in landmarks():
        uv = hg.apply(H_TRUE, [(lm.x, lm.z)])
        assert hg.apply(h_img_to_pitch, uv)[0] == pytest.approx((lm.x, lm.z), abs=1e-3)
    assert h_pitch_to_img / h_pitch_to_img[2, 2] == pytest.approx(H_TRUE / H_TRUE[2, 2], rel=1e-5, abs=1e-8)
    assert any("cannot be measured" in w for w in fit.warnings)


def test_more_points_are_checked_and_leave_one_out_is_reported() -> None:
    fit = solve(_pairs(BOX + MORE), W, H)
    assert fit.method == "ransac"
    assert fit.quality is not None
    assert fit.quality.rating == "good"
    assert fit.quality.inlier_count == 8
    assert fit.quality.rms_image_px < 1e-4
    assert all(r.leave_one_out_px is not None and r.leave_one_out_px < 1e-3 for r in fit.residuals)


def test_five_points_use_least_squares() -> None:
    fit = solve(_pairs(BOX + MORE[:1]), W, H)
    assert fit.method == "least_squares"
    assert any("outlier rejection" in w for w in fit.warnings)


def test_a_bad_click_is_rejected_as_an_outlier() -> None:
    pairs = _pairs(BOX + MORE)
    pairs[4] = pairs[4].model_copy(update={"u": pairs[4].u + 40})
    fit = solve(pairs, W, H)
    by_id = {r.landmark_id: r for r in fit.residuals}
    assert by_id["left_penalty_spot"].inlier is False
    assert by_id["left_penalty_spot"].image_error_px == pytest.approx(40, abs=0.5)
    assert all(r.inlier for r in fit.residuals if r.landmark_id != "left_penalty_spot")
    assert fit.quality is not None and fit.quality.rating == "good"
    assert any("left_penalty_spot" in w for w in fit.warnings)


def test_noisy_clicks_give_sensible_errors() -> None:
    rng = np.random.default_rng(1)
    pairs = [
        p.model_copy(update={"u": p.u + rng.normal(0, 1.5), "v": p.v + rng.normal(0, 1.5)})
        for p in _pairs(BOX + MORE)
    ]
    fit = solve(pairs, W, H)
    assert fit.quality is not None
    assert 0.3 < fit.quality.rms_image_px < 4
    assert fit.quality.rating in ("good", "fair")
    assert fit.quality.rms_pitch_m < 1.0


def test_too_few_or_collinear_points_are_reported() -> None:
    assert solve(_pairs(BOX[:3]), W, H).status == "insufficient_points"
    goal_line = ["corner_top_left", "left_penalty_area_goal_line_top", "left_goal_post_top",
                 "left_goal_post_bottom", "corner_bottom_left"]
    fit = solve(_pairs(goal_line), W, H)
    assert fit.status == "degenerate"
    assert "one line on the pitch" in fit.warnings[0]


def test_swapped_sides_are_flagged_as_mirrored() -> None:
    # Clicks that match the mirror image of the true layout (left and right swapped).
    mirror = np.array([[-1.0, 0, 105], [0, 1, 0], [0, 0, 1]])
    ids = ["left_penalty_area_corner_top", "left_penalty_area_corner_bottom",
           "left_goal_area_corner_top", "left_goal_area_corner_bottom",
           "left_penalty_spot", "left_penalty_area_goal_line_top"]
    fit = solve(_pairs(ids, H_TRUE @ mirror), W, H)
    assert fit.status == "ok"
    assert any("mirrored" in w for w in fit.warnings)
    assert not any("mirrored" in w for w in solve(_pairs(BOX + MORE), W, H).warnings)


def test_duplicate_landmarks_are_refused() -> None:
    pairs = _pairs(BOX)
    with pytest.raises(ValueError):
        solve(pairs + pairs[:1], W, H)


def test_projected_markings_and_landmarks() -> None:
    fit = solve(_pairs(BOX + MORE), W, H)
    ids = {m.marking_id for m in fit.projected_markings}
    assert {"penalty_area_left", "goal_line_left", "halfway_line"} <= ids
    box = next(m for m in fit.projected_markings if m.marking_id == "penalty_area_left")
    corner = hg.apply(H_TRUE, [(16.5, 34 - 20.16)])[0]
    assert any(np.allclose(p, corner, atol=0.01) for line in box.polylines for p in line)
    visible = {p.landmark_id for p in fit.projected_landmarks}
    assert "left_penalty_spot" in visible
    for p in fit.projected_landmarks:
        assert 0 <= p.u <= W and 0 <= p.v <= H


def test_has_general_position() -> None:
    assert hg.has_general_position([(0, 0), (10, 0), (0, 10), (10, 10)], 0.5)
    assert not hg.has_general_position([(0, 0), (5, 0), (10, 0), (20, 0.1)], 0.5)
    # Three collinear plus one off the line: no four in general position.
    assert not hg.has_general_position([(0, 0), (5, 0), (10, 0), (5, 8)], 0.5)

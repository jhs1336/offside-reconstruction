"""Tests for the semantic marking metrics (keypoints, lines, calibration)."""

from __future__ import annotations

import cv2
import numpy as np
import pytest

from backend.vision.calibration import homography as hg
from backend.vision.calibration.semantic_markings.classes import keypoint_pitch_position
from backend.vision.calibration.semantic_markings.labels import SemanticLabels
from backend.vision.evaluation.semantic_benchmark import _is_straight_junction
from backend.vision.evaluation.semantic_metrics import CalibrationScore, KeypointScore, LineScore

W, H = 960, 540
VIEW = cv2.getPerspectiveTransform(
    np.float32([(0, 5), (30, 5), (30, 63), (0, 63)]),
    np.float32([(120, 110), (870, 100), (1010, 530), (-80, 520)]),
).astype(np.float64)


def test_keypoints_count_hits_misses_and_confusions():
    truth = {"halfway_top": np.array([100.0, 100.0]), "halfway_bottom": np.array([300.0, 300.0])}
    score = KeypointScore(5.0)
    score.add({"halfway_top": (103.0, 104.0),        # hit, 5 px away
               "halfway_bottom": (100.0, 101.0),     # lands on the other landmark: confused
               "centre_circle_top": (500.0, 500.0)},  # no such landmark here
              truth)
    totals = score.totals()
    assert (totals["predicted"], totals["correct"], totals["annotated"]) == (3, 1, 2)
    assert totals["precision"] == pytest.approx(1 / 3) and totals["recall"] == pytest.approx(0.5)
    assert score.confused["halfway_bottom"] == 1 and score.confused["centre_circle_top"] == 0
    assert totals["median_error_px"] == pytest.approx(5.0)
    per_class = score.per_class()
    assert per_class["halfway_top"]["recall"] == 1.0 and per_class["halfway_bottom"]["recall"] == 0.0


def test_lines_score_only_against_their_own_class():
    line = np.array([[100.0, 200.0], [500.0, 200.0]])
    score = LineScore(5.0)
    score.add({"touchline_top": line}, {"touchline_top": line}, (H, W))
    assert score.per_class["touchline_top"].f1 == pytest.approx(1.0)
    wrong = LineScore(5.0)
    wrong.add({"halfway_line": line}, {"touchline_top": line}, (H, W))
    assert wrong.per_class["halfway_line"].precision == 0.0
    assert wrong.per_class["touchline_top"].recall == 0.0
    assert wrong.total().f1 == 0.0


def test_line_totals_can_be_restricted_by_kind():
    line = np.array([[100.0, 200.0], [500.0, 200.0]])
    score = LineScore(5.0)
    score.add({"touchline_top": line, "goal_left_crossbar": line + (0, 100)},
              {"touchline_top": line}, (H, W))
    assert score.total(("straight",)).precision == pytest.approx(1.0)
    assert score.total().precision == pytest.approx(0.5, abs=0.01)


def _truth_from(h: np.ndarray) -> SemanticLabels:
    lines = {
        "penalty_area_left_front": hg.apply(h, np.array([[16.5, 13.84], [16.5, 54.16]])),
        "goal_area_left_top": hg.apply(h, np.array([[0.0, 24.84], [5.5, 24.84]])),
    }
    keypoints = {k: hg.apply(h, np.array([keypoint_pitch_position(k)]))[0]
                 for k in ("left_penalty_area_corner_top", "left_goal_area_corner_top")}
    return SemanticLabels(W, H, lines, keypoints)


def test_calibration_with_the_true_homography_is_exact():
    score = CalibrationScore()
    score.add(VIEW, _truth_from(VIEW))
    summary = score.summary()
    assert summary["completeness"] == 1.0
    assert summary["line_accuracy"] == {"5px": 1.0, "10px": 1.0, "20px": 1.0}
    assert summary["keypoint_reprojection_median_px"] == pytest.approx(0.0, abs=1e-6)


def test_calibration_counts_misplaced_markings_and_missing_fits():
    # The fit puts everything 12 px to the right: within 20 px, not 10.
    shifted = np.array([[1.0, 0, 12], [0, 1.0, 0], [0, 0, 1.0]]) @ VIEW
    score = CalibrationScore()
    score.add(shifted, _truth_from(VIEW))
    score.add(None, _truth_from(VIEW))
    summary = score.summary()
    assert summary["completeness"] == 0.5
    assert summary["line_accuracy"] == {"5px": 0.0, "10px": 0.0, "20px": 0.5}
    assert summary["line_accuracy_when_fitted"]["20px"] == 1.0
    assert summary["frames_all_lines_within"] == {"5px": 0.0, "10px": 0.0, "20px": 0.5}
    assert summary["keypoint_reprojection_median_px"] == pytest.approx(12.0, abs=1e-6)


def test_classical_comparison_uses_straight_line_crossings_only():
    assert _is_straight_junction("left_penalty_area_corner_top")
    assert _is_straight_junction("corner_top_left")
    assert not _is_straight_junction("left_penalty_arc_top")
    assert not _is_straight_junction("left_goal_post_top")
    assert not _is_straight_junction("centre_circle_bottom")

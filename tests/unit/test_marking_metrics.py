"""Marking-detection metrics and the SoccerNet calibration loader."""

from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np
import pytest

from backend.vision.evaluation.marking_metrics import (
    FrameTruth,
    Score,
    junctions,
    rasterize,
    score_mask,
    score_points,
    score_segments,
)
from backend.vision.evaluation.soccernet_calibration import (
    AnnotatedFrame,
    SoccerNetCalibrationSet,
    split_of,
)

W, H = 200, 100


def _frame(polylines: dict[str, list[tuple[float, float]]]) -> AnnotatedFrame:
    return AnnotatedFrame(
        image_path=Path("unused.jpg"),
        match="m",
        width=W,
        height=H,
        polylines={k: np.array(v, dtype=np.float64) for k, v in polylines.items()},
    )


BOX = {
    "Big rect. left main": [(150, 10), (150, 90)],
    "Big rect. left top": [(20, 10), (150, 10)],
    "Goal left crossbar": [(20, 50), (100, 50)],
}


def _line_mask(points: list[tuple[float, float]]) -> np.ndarray:
    return rasterize([np.array(points, dtype=np.float64)], (H, W))


def test_perfect_prediction_scores_one() -> None:
    truth = FrameTruth.of(_frame(BOX))
    score = score_mask(truth.marking_mask, truth)
    assert score.precision == 1.0 and score.recall == 1.0


@pytest.mark.parametrize(("offset", "matched"), [(3, True), (8, False)])
def test_tolerance_decides_a_match(offset: int, matched: bool) -> None:
    truth = FrameTruth.of(_frame({"Side line top": [(20, 40), (180, 40)]}))
    pred = _line_mask([(20, 40 + offset), (180, 40 + offset)])
    score = score_mask(pred, truth, tol_px=5)
    assert (score.precision == 1.0) is matched
    assert (score.recall == 1.0) is matched


def test_detections_on_goal_frames_are_ignored() -> None:
    truth = FrameTruth.of(_frame(BOX))
    pred = truth.marking_mask | _line_mask([(20, 50), (100, 50)])  # add the crossbar
    score = score_mask(pred, truth)
    assert score.precision == 1.0
    assert score.predicted == int((truth.marking_mask > 0).sum())


def test_segments_are_scored_by_their_pixels() -> None:
    truth = FrameTruth.of(_frame(BOX))
    good = score_segments(np.array([[150, 10, 150, 90]]), truth)
    assert good.precision == 1.0
    assert 0.3 < good.recall < 0.5  # one of the two lines
    bad = score_segments(np.array([[60, 70, 120, 70]]), truth)
    assert bad.precision == 0.0


def test_annotated_junctions_need_both_lines_to_reach_the_crossing() -> None:
    corner = junctions(_frame(BOX))
    assert corner == pytest.approx(np.array([[150.0, 10.0]]))
    apart = _frame({"Side line top": [(20, 10), (80, 10)], "Middle line": [(150, 20), (150, 90)]})
    assert len(junctions(apart)) == 0
    parallel = _frame({"Side line top": [(20, 10), (180, 10)], "Side line bottom": [(20, 90), (180, 92)]})
    assert len(junctions(parallel)) == 0
    circle = _frame({"Circle central": [(20, 10), (180, 10)], "Middle line": [(100, 0), (100, 90)]})
    assert len(junctions(circle)) == 0  # circles are left out


def test_points_score_against_junctions() -> None:
    truth = FrameTruth.of(_frame(BOX))
    score = score_points(np.array([[151, 11], [60, 70]]), truth, tol_px=5)
    assert (score.predicted, score.predicted_matched) == (2, 1)
    assert (score.annotated, score.annotated_matched) == (1, 1)


def test_scores_accumulate_counts() -> None:
    total = Score()
    total += Score(10, 5, 20, 10, 1)
    total += Score(10, 10, 0, 0, 1)
    assert total.precision == 0.75 and total.recall == 0.5 and total.frames == 2
    assert total.f1 == pytest.approx(0.6)
    assert Score().f1 == 0.0


def test_split_is_deterministic_and_about_one_fifth_test() -> None:
    names = [f"league/season/match {k}" for k in range(2000)]
    splits = [split_of(n) for n in names]
    assert splits == [split_of(n) for n in names]
    assert 0.17 < splits.count("test") / len(splits) < 0.23


def test_loader_reads_frames_and_samples_per_match(tmp_path: Path) -> None:
    info = {}
    for k, match in enumerate(["A - B", "A - B", "C - D"]):
        name = f"{k:05d}.jpg"
        cv2.imwrite(str(tmp_path / name), np.zeros((54, 96, 3), np.uint8))
        (tmp_path / f"{k:05d}.json").write_text(
            json.dumps({"Side line top": [{"x": 0.0, "y": 0.5}, {"x": 1.0, "y": 0.25}], "Goal left post left ": []})
        )
        info[name] = {"league": "l", "season": "s", "match": f" {match}", "half": 1}
    (tmp_path / "match_info.json").write_text(json.dumps(info))

    dataset = SoccerNetCalibrationSet(tmp_path)
    frame = dataset.load("00000.jpg")
    assert (frame.width, frame.height) == (96, 54)
    assert frame.match == "l/s/A - B"
    assert list(frame.polylines) == ["Side line top"]  # empty classes dropped, names stripped
    assert frame.polylines["Side line top"] == pytest.approx(np.array([[0, 27], [96, 13.5]]))
    assert sorted(dataset.names("dev") + dataset.names("test")) == sorted(info)
    for split in ("dev", "test"):
        sample = dataset.sample(split, per_match=1)
        assert len({dataset.match_of(n) for n in sample}) == len(sample)


def test_loader_needs_match_info(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        SoccerNetCalibrationSet(tmp_path)

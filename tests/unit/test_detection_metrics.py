"""Detection metrics and the SoccerNet GSR reader, on hand-made inputs."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from backend.vision.evaluation.detection_benchmark import chosen_thresholds, score_report
from backend.vision.evaluation.detection_metrics import Box, ClassTally, DetectionTally, match_frame
from backend.vision.evaluation.soccernet_gsr import GsrSplit, read_sequence


def B(cls, x0, y0, x1, y1, s=1.0) -> Box:
    return Box(cls, x0, y0, x1, y1, s)


def test_matching_is_greedy_by_score_and_one_to_one() -> None:
    truths = [B("player", 0, 0, 10, 10)]
    preds = [B("player", 1, 0, 11, 10, 0.5), B("player", 0, 0, 10, 10, 0.9)]
    assert match_frame(preds, truths) == [None, 0]
    assert match_frame([B("player", 6, 0, 16, 10)], truths) == [None]  # IoU 0.25


def test_perfect_and_partial_average_precision() -> None:
    perfect = ClassTally()
    perfect.add([B("p", 0, 0, 10, 10, 0.9)], [B("p", 0, 0, 10, 10)], 100, 0.5)
    assert perfect.average_precision() == pytest.approx(1.0)
    half = ClassTally()
    # One hit at the top, one annotation never found: recall tops out at 0.5.
    half.add([B("p", 0, 0, 10, 10, 0.9)], [B("p", 0, 0, 10, 10), B("p", 50, 50, 60, 60)], 100, 0.5)
    assert half.average_precision() == pytest.approx(51 / 101)
    assert ClassTally().average_precision() is None


def test_threshold_choice_and_scores_at_threshold() -> None:
    t = ClassTally()
    t.add([B("p", 0, 0, 10, 10, 0.9), B("p", 20, 20, 30, 30, 0.6), B("p", 40, 40, 44, 44, 0.3)],
          [B("p", 0, 0, 10, 10), B("p", 20, 20, 30, 30)], 100, 0.5)
    assert t.best_f1_threshold() == pytest.approx(0.6)
    at = t.at(0.6)
    assert (at["true_positives"], at["false_positives"], at["false_negatives"]) == (2, 0, 0)
    assert at["precision"] == 1 and at["recall"] == 1
    # Both annotations are 10 px tall in a 100 px frame: "large".
    assert at["recall_by_size"]["large (>= 10%)"] == {"annotations": 2, "recall": 1.0}
    low = t.at(0.95)
    assert low["recall"] == 0 and low["precision"] is None


def test_people_ignores_roles_and_roles_are_confused_at_thresholds() -> None:
    tally = DetectionTally()
    tally.add([B("person", 0, 0, 10, 40, 0.8), B("goalkeeper", 50, 0, 60, 40, 0.7), B("ball", 80, 80, 82, 82, 0.4)],
              [B("player", 0, 0, 10, 40), B("referee", 50, 0, 60, 40), B("ball", 80, 80, 82, 82)], 100)
    summary = tally.summary()
    assert summary["classes"]["people"]["ap50"] == pytest.approx(1.0)
    assert summary["classes"]["player"]["ap50"] == 0.0  # "person" is not "player"
    assert summary["roles"] == {"person": {"player": 1}, "goalkeeper": {"referee": 1}}
    assert summary["classes"]["ball"]["at_threshold"]["recall"] == 1.0


def test_thresholds_from_one_report_apply_to_another() -> None:
    row = {"key": "a", "width": 100, "height": 100,
           "predictions": [["player", 0.9, 0, 0, 10, 10], ["player", 0.2, 50, 50, 60, 60]],
           "truths": [["player", 0, 0, 10, 10]]}
    report = {"frames": [row]}
    assert chosen_thresholds(report) == {"player": 0.9, "people": 0.9}
    scored = score_report(report, {"player": 0.1})
    assert scored["classes"]["player"]["at_threshold"]["false_positives"] == 1


def _write_clip(folder: Path) -> None:
    (folder / "img1").mkdir(parents=True)
    labels = {
        "info": {"im_dir": "img1"},
        "images": [
            {"image_id": "1", "file_name": "000001.jpg", "width": 1920, "height": 1080, "is_labeled": True,
             "has_labeled_person": True},
            {"image_id": "2", "file_name": "000002.jpg", "width": 1920, "height": 1080, "is_labeled": False},
        ],
        "annotations": [
            {"image_id": "1", "supercategory": "object", "category_id": 2, "track_id": 7,
             "attributes": {"role": "goalkeeper"}, "bbox_image": {"x": 10, "y": 20, "w": 30, "h": 60}},
            {"image_id": "1", "supercategory": "object", "category_id": 7, "attributes": {"role": "other"},
             "bbox_image": {"x": 0, "y": 0, "w": 5, "h": 5}},
            {"image_id": "1", "supercategory": "object", "category_id": 4, "attributes": None,
             "bbox_image": {"x": 100, "y": 100, "w": 4, "h": 4}},
            {"image_id": "1", "supercategory": "pitch", "category_id": 5},
        ],
    }
    (folder / "Labels-GameState.json").write_text(json.dumps(labels), encoding="utf-8")


def test_gsr_reader_maps_roles_and_skips_unlabelled_frames(tmp_path: Path) -> None:
    _write_clip(tmp_path / "valid" / "SNGS-001")
    frames = read_sequence(tmp_path / "valid" / "SNGS-001")
    assert len(frames) == 1
    boxes = {b.class_name: b for b in frames[0].boxes}
    assert set(boxes) == {"goalkeeper", "other_person", "ball"}
    assert boxes["goalkeeper"].as_list() == [10, 20, 40, 80] and boxes["goalkeeper"].track_id == 7
    assert frames[0].key == "SNGS-001/000001.jpg"
    assert len(GsrSplit(tmp_path, "valid").frames(step=1)) == 1
    with pytest.raises(FileNotFoundError):
        GsrSplit(tmp_path, "test")

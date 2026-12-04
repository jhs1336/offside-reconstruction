"""Hand pose labels (sample drawing, label files, truth arrays) and the 3DSP
reader of the pose benchmark."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pytest
from pydantic import ValidationError

from backend.vision.evaluation.pose_benchmark import dsp_people, dsp_swaps
from backend.vision.pose.labels import (
    PER_INCIDENT,
    PersonPoseLabels,
    PointLabel,
    PoseLabelSample,
    PoseLabelTask,
    draw_sample,
    load_labels,
    make_sample,
    save_labels,
    truth_array,
)
from backend.vision.pose.landmarks import INDEX, LANDMARKS


def _task(i: int, incident: str, height: float, crowded: bool) -> PoseLabelTask:
    return PoseLabelTask(id="", incident_id=incident, detection_id=f"det_{i:03d}", class_name="player",
                         box=(0.0, 0.0, 30.0, height), overlap=0.5 if crowded else 0.0, crowded=crowded)


def test_sample_takes_crowded_share_caps_incidents_and_spreads_heights() -> None:
    people = [_task(i, f"inc_{i % 23}", 40 + i, crowded=i % 5 == 0) for i in range(300)]
    sample = draw_sample(people, size=100, seed=1)
    assert [t.id for t in sample[:3]] == ["p001", "p002", "p003"]
    assert len({(t.incident_id, t.detection_id) for t in sample}) == 100
    assert sum(t.crowded for t in sample) == 40
    per = np.bincount([int(t.incident_id[4:]) for t in sample])
    assert per.max() <= PER_INCIDENT
    heights = np.array([t.box[3] for t in sample if not t.crowded])
    # Three height bands of the uncrowded, 20 each.
    edges = np.quantile([p.box[3] for p in people if not p.crowded], [1 / 3, 2 / 3])
    assert np.bincount(np.searchsorted(edges, heights), minlength=3).tolist() == [20, 20, 20]
    assert draw_sample(people, size=100, seed=1) == sample


def test_sample_is_frozen(tmp_path: Path) -> None:
    (tmp_path / "incidents").mkdir()
    make_sample(tmp_path / "labels", tmp_path / "incidents")
    with pytest.raises(FileExistsError):
        make_sample(tmp_path / "labels", tmp_path / "incidents")


def test_labels_validated_saved_in_order_and_turned_into_truth(tmp_path: Path) -> None:
    with pytest.raises(ValidationError):
        PersonPoseLabels(task_id="p001", points=[PointLabel(name="left_eye", u=0, v=0)])
    with pytest.raises(ValidationError):
        PersonPoseLabels(task_id="p001", points=[PointLabel(name="nose", u=0, v=0)] * 2)
    labels = PersonPoseLabels(task_id="p002", status="done", points=[
        PointLabel(name="right_big_toe", u=5, v=6, visible=False), PointLabel(name="head_top", u=1, v=2)])
    saved = save_labels(labels, tmp_path)
    assert [p.name for p in saved.points] == ["head_top", "right_big_toe"]
    assert load_labels("p002", tmp_path) == saved
    assert load_labels("p001", tmp_path).status == "todo"
    with pytest.raises(ValueError):
        load_labels("../x", tmp_path)

    tasks = [_task(1, "inc_a", 100, False).model_copy(update={"id": "p001"}),
             _task(2, "inc_a", 100, True).model_copy(update={"id": "p002"})]
    sample = PoseLabelSample(created_at=datetime.now(timezone.utc), seed=0, landmarks=[], frames={}, tasks=tasks)
    done, truth = truth_array(sample, {"p001": load_labels("p001", tmp_path), "p002": saved}, LANDMARKS)
    assert [t.id for t in done] == ["p002"]
    assert truth.shape == (1, len(LANDMARKS), 4)
    assert truth[0, INDEX["head_top"]].tolist() == [1, 2, 1, 1]
    assert truth[0, INDEX["right_big_toe"]].tolist() == [5, 6, 1, 0]
    assert np.isnan(truth[0, INDEX["nose"], 0]) and truth[0, INDEX["nose"], 2] == 0


def test_dsp_reader_moves_tracker_box_into_the_crop(tmp_path: Path) -> None:
    shot = tmp_path / "train" / "00001"
    (shot / "gt").mkdir(parents=True)
    (shot / "posture").mkdir()
    (shot / "img").mkdir()
    (shot / "info.ini").write_text("[info]\nid = 00001\nshooter_tracklet_id = 8\n", encoding="utf-8")
    (shot / "gt" / "gt.txt").write_text("1,1,0,0,10,10,0.9,-1,-1,-1\n1,8,503.5,308.0,54.0,76.0,0.8,-1,-1,-1\n",
                                        encoding="utf-8")
    # The crop's top is stored as "x" and its left as "y".
    (shot / "posture" / "001.json").write_text(json.dumps({
        "bbox": {"x": 296, "y": 481, "w": 100, "h": 100},
        "keypoint_2d": {"0": {"name": "Left Knee", "x": 40.0, "y": 60.0}, "1": {"name": "Head", "x": 1, "y": 2}}}),
        encoding="utf-8")
    (person,) = dsp_people(tmp_path)
    assert person["id"] == "00001/001"
    assert person["box"].tolist() == [22.5, 12.0, 76.5, 88.0]
    assert person["truth"][INDEX["left_knee"]].tolist() == [40, 60, 1]
    assert person["truth"][:, 2].sum() == 1  # "Head" is not Halpe's head top: not scored


def test_dsp_swaps_counts_exchanged_pairs() -> None:
    truth = np.full((2, len(LANDMARKS), 3), np.nan)
    for name, u in (("left_shoulder", 10), ("right_shoulder", 0), ("left_hip", 10), ("right_hip", 0),
                    ("left_knee", 10), ("right_knee", 0), ("left_ankle", 10), ("right_ankle", 0)):
        truth[:, INDEX[name]] = (u, 50, 1)
    pred = truth.copy()
    pred[1, [INDEX["left_knee"], INDEX["right_knee"]]] = pred[1, [INDEX["right_knee"], INDEX["left_knee"]]]
    assert dsp_swaps(pred, truth) == pytest.approx(1 / 8)

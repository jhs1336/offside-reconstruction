"""Pose labels API: the sample is drawn from the incidents' detections on
first use and then frozen, a person's labels are saved (in landmark order)
and read back, and bad ids and labels are refused; over synthetic
incidents in a temporary folder."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from backend.api.pose_labels import PoseLabelSource
from backend.vision.pose.labels import LABELLED, load_sample


def _incident(root: Path, name: str, boxes: list[tuple[float, float, float, float]]) -> None:
    folder = root / name
    folder.mkdir(parents=True)
    (folder / "frame.png").write_bytes(b"not read")
    dets = [{"id": f"det_{i:03d}", "class_name": "player",
             "box": {"x_min": x0, "y_min": y0, "x_max": x1, "y_max": y1}} for i, (x0, y0, x1, y1) in enumerate(boxes)]
    dets.append({"id": "det_ball", "class_name": "ball", "box": {"x_min": 1, "y_min": 1, "x_max": 5, "y_max": 5}})
    (folder / "detections.json").write_text(json.dumps(
        {"result": {"image": {"pixel_sha256": name * 2}, "detections": dets}}), encoding="utf-8")


@pytest.fixture
def client(tmp_path: Path):
    from backend.api.main import app

    incidents, root = tmp_path / "incidents", tmp_path / "labels"
    # Two overlapping people (crowded), one alone, one too small, one a close-up.
    _incident(incidents, "inc_a", [(100, 100, 140, 200), (120, 110, 160, 210), (400, 100, 440, 190)])
    _incident(incidents, "inc_b", [(50, 50, 60, 70), (10, 10, 300, 700)])
    with TestClient(app) as c:
        app.state.pose_labels = PoseLabelSource(root, incidents)
        yield c, root


def test_sample_drawn_once_then_frozen(client) -> None:
    c, root = client
    overview = c.get("/api/labels/pose").json()
    assert overview["landmarks"] == list(LABELLED)
    tasks = [t["task"] for t in overview["tasks"]]
    assert [t["id"] for t in tasks] == ["p001", "p002", "p003"]
    assert {t["incident_id"] for t in tasks} == {"inc_a"}
    assert sum(t["crowded"] for t in tasks) == 2
    assert all(t["status"] == "todo" for t in overview["tasks"])
    created = load_sample(root).created_at
    assert c.get("/api/labels/pose").json()["created_at"] == created.isoformat()


def test_labels_saved_and_read_back(client) -> None:
    c, root = client
    c.get("/api/labels/pose")
    body = {"task_id": "p002", "status": "done", "note": "fast",
            "points": [{"name": "left_ankle", "u": 130.5, "v": 199, "visible": False},
                       {"name": "head_top", "u": 131, "v": 101}]}
    saved = c.put("/api/labels/pose/p002", json=body)
    assert saved.status_code == 200, saved.text
    person = c.get("/api/labels/pose/p002").json()
    assert [p["name"] for p in person["labels"]["points"]] == ["head_top", "left_ankle"]
    assert person["labels"]["points"][1]["visible"] is False
    assert person["labels"]["updated_at"] is not None
    summary = {t["task"]["id"]: t for t in c.get("/api/labels/pose").json()["tasks"]}
    assert summary["p002"] | {"task": None} == {"task": None, "status": "done", "points": 2, "visible": 1}
    assert (root / "people" / "p002.json").is_file()


@pytest.mark.parametrize(("path", "body", "code"), [
    ("p999", {"task_id": "p999", "points": []}, 404),
    ("..%2Fsample", {"task_id": "p001", "points": []}, 404),
    ("p001", {"task_id": "p002", "points": []}, 422),
    ("p001", {"task_id": "p001", "status": "done", "points": []}, 422),
    ("p001", {"task_id": "p001", "points": [{"name": "left_eye", "u": 1, "v": 1}]}, 422),
    ("p001", {"task_id": "p001", "points": [{"name": "nose", "u": 1, "v": 1}, {"name": "nose", "u": 2, "v": 2}]}, 422),
])
def test_bad_requests_refused(client, path, body, code) -> None:
    c, _ = client
    c.get("/api/labels/pose")
    assert c.put(f"/api/labels/pose/{path}", json=body).status_code == code

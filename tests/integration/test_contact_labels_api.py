"""Contact labels API: list the clips to label, read a clip's frames and
annotations, save labels (in frame order, within the labelled frames),
over a tiny synthetic GSR clip in a temporary folder."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from PIL import Image

from backend.api.contact_labels import ContactLabelSource
from backend.vision.passes.labels import (
    ClipSuggestions,
    ContactSuggestion,
    load_labels,
    load_split_labels,
    save_suggestions,
)


def _clip(root: Path, split: str, name: str, frames: int) -> None:
    folder = root / split / name
    (folder / "img1").mkdir(parents=True)
    images, annotations = [], []
    for i in range(frames):
        file = f"{i + 1:06d}.jpg"
        Image.new("RGB", (64, 36), (0, 100, 0)).save(folder / "img1" / file)
        images.append({"image_id": str(i), "file_name": file, "width": 64, "height": 36, "is_labeled": True})
        annotations.append({"image_id": str(i), "supercategory": "object", "category_id": 4, "track_id": 1,
                            "bbox_image": {"x": 10 + i, "y": 10, "w": 2, "h": 2}, "attributes": {"role": "ball"}})
        annotations.append({"image_id": str(i), "supercategory": "object", "category_id": 1, "track_id": 7,
                            "bbox_image": {"x": 20, "y": 5, "w": 8, "h": 20},
                            "attributes": {"role": "player", "team": "left"}})
    (folder / "Labels-GameState.json").write_text(json.dumps(
        {"info": {"game_id": 3, "frame_rate": 25}, "images": images, "annotations": annotations}), encoding="utf-8")


@pytest.fixture
def client(tmp_path: Path):
    from backend.api.main import app

    gsr, cache, labels, suggestions = tmp_path / "gsr", tmp_path / "cache", tmp_path / "labels", tmp_path / "suggested"
    _clip(gsr, "valid", "SNGS-021", 6)
    (cache / "valid").mkdir(parents=True)
    (cache / "valid" / "SNGS-021.json").write_text(json.dumps(
        {"clip": "SNGS-021", "match": "3", "fps": 25, "frames_requested": 4}), encoding="utf-8")
    with TestClient(app) as c:
        app.state.contact_labels = ContactLabelSource(gsr, cache, labels, suggestions)
        yield c, labels, suggestions


def test_clips_frames_and_labels(client) -> None:
    c, root, _ = client
    clips = c.get("/api/labels/contacts/clips").json()
    assert clips == [{"split": "valid", "clip": "SNGS-021", "match": "3", "frames_labelled": 4, "labels": 0,
                      "complete": False, "seen_frames": 0}]

    clip = c.get("/api/labels/contacts/valid/SNGS-021").json()
    assert clip["frames_labelled"] == 4 and clip["width"] == 64
    assert clip["ball"] == [[11.0, 11.0], [12.0, 11.0], [13.0, 11.0], [14.0, 11.0]]
    assert clip["labels"]["labels"] == [] and clip["suggestions"] == [] and clip["suggestions_source"] is None

    frame = c.get("/api/labels/contacts/valid/SNGS-021/frames/2").json()
    assert frame["ball"] == [12.0, 10.0, 14.0, 12.0]
    assert frame["people"] == [{"track_id": 7, "class_name": "player", "team": "left", "box": [20.0, 5.0, 28.0, 25.0]}]
    image = c.get("/api/labels/contacts/valid/SNGS-021/frames/2/image")
    assert image.status_code == 200 and image.headers["content-type"] == "image/jpeg"
    # Only the scored frames are served.
    assert c.get("/api/labels/contacts/valid/SNGS-021/frames/4").status_code == 404

    body = {"complete": True, "labels": [{"frame": 3, "kind": "head"},
                                         {"frame": 1, "kind": "foot", "gt_track_id": 7, "sure": False}]}
    saved = c.put("/api/labels/contacts/valid/SNGS-021", json=body).json()
    assert [label["frame"] for label in saved["labels"]] == [1, 3]
    assert saved["frames_labelled"] == 4 and saved["complete"] and saved["updated_at"]
    assert c.get("/api/labels/contacts/clips").json()[0]["labels"] == 2
    stored = load_split_labels("valid", root)
    assert stored["SNGS-021"].labels[0].gt_track_id == 7 and not stored["SNGS-021"].labels[0].sure


def test_suggestions_dismissals_and_seen_frames(client) -> None:
    c, root, suggested = client
    save_suggestions(ClipSuggestions(
        split="valid", clip="SNGS-021", generated_at=datetime.now(timezone.utc), source={"stage": "ab"},
        suggestions=[ContactSuggestion(frame=1, confidence=0.9, shown=True, kind="pass", part="left_foot"),
                     ContactSuggestion(frame=5, confidence=0.4, shown=True, kind="touch")]), suggested)
    clip = c.get("/api/labels/contacts/valid/SNGS-021").json()
    # Only suggestions within the frames to label.
    assert [s["frame"] for s in clip["suggestions"]] == [1]
    assert clip["suggestions_source"] == {"stage": "ab"} and clip["suggestion_radius"] == 3

    body = {"labels": [{"frame": 2, "kind": "foot"}], "dismissed": [1, 1], "seen": [[2, 3], [0, 1]]}
    saved = c.put("/api/labels/contacts/valid/SNGS-021", json=body).json()
    assert saved["dismissed"] == [1] and saved["seen"] == [[0, 3]]
    assert load_labels("valid", "SNGS-021", root).seen_frames() == 4
    assert c.get("/api/labels/contacts/clips").json()[0]["seen_frames"] == 4


def test_rejects_bad_labels_and_paths(client) -> None:
    c, *_ = client
    past = {"labels": [{"frame": 4, "kind": "foot"}]}
    assert c.put("/api/labels/contacts/valid/SNGS-021", json=past).status_code == 422
    wrong_kind = {"labels": [{"frame": 1, "kind": "knee"}]}
    assert c.put("/api/labels/contacts/valid/SNGS-021", json=wrong_kind).status_code == 422
    assert c.get("/api/labels/contacts/train/SNGS-021").status_code == 404
    assert c.get("/api/labels/contacts/valid/notaclip").status_code == 404
    assert c.get("/api/labels/contacts/valid/SNGS-999").status_code == 404

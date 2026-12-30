"""Exact contact frames marked by hand: the moments to mark without what they
were made from, their frames, and answers kept, checked and taken back."""

from __future__ import annotations

from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from PIL import Image

from backend.vision.passes.exact import ExactItem, ExactLabels, load_exact, own_agreement


def item(name: str, first: int, repeats: str | None = None) -> ExactItem:
    return ExactItem(id=name, match="game_1", first=first, last=first + 4, width=64, height=36, at=(30, 20),
                     repeats=repeats, about={"ours": first + 2})


@pytest.fixture
def client(tmp_path: Path):
    from backend.api.main import app

    labels = ExactLabels(tmp_path / "exact")
    labels.save_queue([item("x001", 100), item("x002", 300), item("x003", 101, repeats="x001")])
    (tmp_path / "exact" / "frames" / "x001").mkdir(parents=True)
    Image.new("RGB", (64, 36)).save(tmp_path / "exact" / "frames" / "x001" / "102.jpg")
    training = ExactLabels(tmp_path / "exact-train")
    training.save_queue([item("t001", 100), item("t002", 300)], goal=1)
    with TestClient(app) as c:
        app.state.exact_labels = {"score": labels, "train": training}
        yield c, labels


def test_a_moment_does_not_say_what_it_was_made_from(client) -> None:
    c, _ = client
    moments = c.get("/api/labels/exact").json()["moments"]
    assert moments[0] == {"id": "x001", "first": 100, "last": 104, "width": 64, "height": 36, "at": [30, 20],
                          "answer": None}
    assert len(moments) == 3 and not any({"about", "repeats", "match"} & m.keys() for m in moments)
    assert c.get("/api/labels/exact/x001/frames/102").headers["content-type"] == "image/jpeg"
    for missing in ("x001/frames/103", "x999/frames/102", "..%2Fx001/frames/102"):
        assert c.get(f"/api/labels/exact/{missing}").status_code == 404


def test_answers_are_kept_checked_and_taken_back(client) -> None:
    c, labels = client
    said = c.put("/api/labels/exact/x001", json={"verdict": "frame", "frame": 102})
    assert said.status_code == 200 and said.json()["moments"][0]["answer"]["frame"] == 102
    c.put("/api/labels/exact/x002", json={"verdict": "nobody"})
    c.put("/api/labels/exact/x003", json={"verdict": "frame", "frame": 103})
    assert [(i.id, a.verdict, a.frame) for i, a in load_exact(labels.root)] == [
        ("x001", "frame", 102), ("x002", "nobody", None), ("x003", "frame", 103)]
    assert own_agreement(load_exact(labels.root)) == [1]
    for body in ({"verdict": "frame"}, {"verdict": "frame", "frame": 99}, {"verdict": "nobody", "frame": 102}):
        assert c.put("/api/labels/exact/x001", json=body).status_code == 422
    assert c.put("/api/labels/exact/x999", json={"verdict": "nobody"}).status_code == 404
    with pytest.raises(ValueError, match="has answers"):  # a new queue would leave them without their moments
        labels.save_queue([item("x001", 500)])
    assert c.delete("/api/labels/exact/x001").json()["moments"][0]["answer"] is None
    assert [i.id for i, _ in load_exact(labels.root)] == ["x002", "x003"] and own_agreement(load_exact(labels.root)) == []


def test_the_training_moments_are_kept_apart_and_say_how_many_are_enough(client) -> None:
    c, labels = client
    listed = c.get("/api/labels/exact?set=train").json()
    assert (listed["goal"], [m["id"] for m in listed["moments"]]) == (1, ["t001", "t002"])
    assert c.get("/api/labels/exact").json()["goal"] is None
    said = c.put("/api/labels/exact/t001?set=train", json={"verdict": "frame", "frame": 101}).json()
    assert (said["goal"], said["moments"][0]["answer"]["frame"]) == (1, 101)
    assert labels.answers() == {} and c.put("/api/labels/exact/t001", json={"verdict": "nobody"}).status_code == 404
    assert c.get("/api/labels/exact?set=other").status_code == 422

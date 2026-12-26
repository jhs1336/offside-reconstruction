"""Which models made something, and whether they have been replaced."""

from __future__ import annotations

import json
import os
from pathlib import Path

import pytest

from backend.api import model_versions
from backend.api.incident_store import IncidentStore
from backend.api.model_use import ModelUse
from backend.api.model_versions import compare, made_with
from backend.api.stage_cache import StageCache

INC = "inc_" + "a" * 32


def _use(part: str, weights: str = "a.pt", version: str | None = "1") -> ModelUse:
    return ModelUse(part=part, weights=weights, version=version)


@pytest.mark.parametrize("made, now, said", [
    ([_use("people")], [_use("people"), _use("outlines")], "current"),
    ([_use("people")], [_use("people", version="2")], "replaced"),  # trained again under the same name
    ([_use("people")], [_use("people", "b.pt")], "replaced"),
    ([_use("ball", version=None)], [_use("ball")], "unknown"),
    ([_use("ball", "", None)], [_use("ball")], "unknown"),
    ([_use("ball", "b.pt", None)], [_use("ball")], "replaced"),
    ([_use("body", "x/y", None)], [_use("body", "x/y", None)], "current"),  # its name says which it is
    ([_use("looks", version=None), _use("people")], [_use("looks"), _use("people", version="2")], "replaced"),
    ([_use("looks")], [_use("people")], "replaced"),
    ([], [_use("lines")], None),
    ([_use("lines")], [], None),
])
def test_what_is_replaced(made: list, now: list, said: str | None) -> None:
    assert compare(made, now) == said


def _save(store: IncidentStore, name: str, data: dict) -> Path:
    path = store.root / INC / name
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data), encoding="utf-8")
    return path


def test_records_say_what_made_them(tmp_path: Path) -> None:
    store, cache = IncidentStore(tmp_path / "incidents"), StageCache(tmp_path / "cache")
    detector = {"models": [{"role": "detection", "weights": "roles.pth", "weights_sha256": "abc"},
                           {"role": "segmentation", "weights": "seg.pt", "weights_sha256": "def"}]}
    _save(store, "calibration.json", {"method": "manual_correspondences"})
    _save(store, "detections.json", {"result": {"detector": detector}})
    _save(store, "player_tracks.json", {"result": {"detector": {"models": detector["models"][:1]}, "tracker": {"refine": {}}}})
    _save(store, "player_track_poses.json", {"pose_model": {"weights": "pose"}})
    ball = _save(store, "ball_track.json", {"result": {"detector": {"weights": "ball.pt"}}})
    _save(store, "camera_track.json", {"models": [{"part": "lines", "weights": "l.pt", "version": "9"}], "track": {}})
    _save(store, "bodies_geometric.json", {"result": {"approach": "geometric"}})
    (store.root / INC / "pose_landmarks.json").write_text("{", encoding="utf-8")
    made = made_with(store, INC, cache=cache)
    assert made == {
        "pitch": [], "people": [_use("people", "roles.pth", "abc"), _use("outlines", "seg.pt", "def")],
        "tracks": [_use("people", "roles.pth", "abc"), _use("looks", "", None), _use("keypoints", "pose", None)],
        "ball": [_use("ball", "ball.pt", None)], "camera": [_use("lines", "l.pt", "9")], "bodies": []}
    # A file that was replaced is read again.
    _save(store, "ball_track.json", {"models": [{"part": "ball", "weights": "ball.pt", "version": "2"}],
                                     "result": {"detector": {"weights": "ball.pt"}}})
    os.utime(ball, ns=(1, 1))
    assert made_with(store, INC, cache=cache)["ball"] == [_use("ball", "ball.pt", "2")]
    cache.close()


def test_a_file_is_hashed_as_it_was_first_seen(tmp_path: Path) -> None:
    path = tmp_path / "m.pt"
    path.write_bytes(b"one")
    first, = model_versions.of_lines(path)
    path.write_bytes(b"two")
    assert model_versions.of_lines(path) == [first] and first.version is not None and first.weights == "m.pt"
    assert model_versions.of_lines(tmp_path / "none.pt")[0].version is None

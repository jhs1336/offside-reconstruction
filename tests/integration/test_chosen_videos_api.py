"""Choosing a video anywhere on the computer, in Windows' own dialog: what was chosen there may be read, and nothing else."""

from __future__ import annotations

import shutil
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from backend.api import file_dialog
from backend.api.features import EDITIONS
from backend.api.main import create_app
from tests.integration.test_incidents_api import FFMPEG, _load, media  # noqa: F401  (fixture)

app = create_app(EDITIONS["development"].model_copy(update={"choose_files": True}))  # whatever system this is
pytestmark = pytest.mark.skipif(FFMPEG is None, reason="ffmpeg is not on PATH")


@pytest.fixture
def elsewhere(media: Path, tmp_path: Path) -> Path:  # noqa: F811
    """A video that is in no folder the app looks in."""
    folder = tmp_path / "another drive" / "Cup"
    folder.mkdir(parents=True)
    shutil.copy(media / "clip.mkv", folder / "semi final.mkv")
    (media / "clip.mkv").unlink()
    return folder / "semi final.mkv"


@pytest.fixture
def choosing(monkeypatch) -> list:
    """What the user chooses, one after another."""
    answers: list = []

    def ask(kind, title, button):
        answer = answers.pop(0)
        if isinstance(answer, Exception):
            raise answer
        return answer

    monkeypatch.setattr(file_dialog, "ask", ask)
    return answers


def _open(client: TestClient, path: Path):
    return client.post("/api/videos", json={"source": {"kind": "local_path", "path": str(path)}})


def test_only_what_was_chosen_can_be_opened_also_after_a_restart(elsewhere: Path, choosing: list) -> None:
    other = elsewhere.with_name("private.mkv")
    shutil.copy(elsewhere, other)
    with TestClient(app) as client:
        assert _open(client, elsewhere).status_code == 403
        choosing.append(elsewhere)
        assert client.post("/api/videos/choose").json() == {"path": str(elsewhere)}
        _load(client, elsewhere)
        assert _open(client, other).status_code == 403  # beside it, and nobody chose it
        assert str(other) not in _open(client, other).json()["detail"].split("(", 1)[1]
    with TestClient(app) as client:
        assert _open(client, elsewhere).status_code == 202 and _open(client, other).status_code == 403
        listed, = client.get("/api/videos").json()
        assert (listed["path"], listed["folder"]) == (str(elsewhere), elsewhere.parent.as_posix())


def test_one_in_the_usual_folders_is_not_listed_twice(media: Path, choosing: list) -> None:  # noqa: F811
    with TestClient(app) as client:
        choosing.append(media / "clip.mkv")
        client.post("/api/videos/choose")
        assert [v["file_name"] for v in client.get("/api/videos").json()] == ["clip.mkv"]


def test_an_incident_finds_its_video_where_the_user_shows_it(elsewhere: Path, choosing: list) -> None:
    with TestClient(app) as client:
        choosing.append(elsewhere)
        client.post("/api/videos/choose")
        video = _load(client, elsewhere)
        pts = client.get(f"/api/videos/{video['id']}/frames").json()["pts"]
        incident = client.post("/api/incidents", json={"video_id": video["id"], "pts": pts[3]}).json()["id"]
    moved, another = elsewhere.parent.parent / "final.mkv", elsewhere.with_name("another.mkv")
    shutil.move(elsewhere, moved)
    another.write_bytes(moved.read_bytes() + b"more")
    with TestClient(app) as client:
        gone = client.post(f"/api/incidents/{incident}/open")
        assert gone.status_code == 409 and gone.json()["detail"].startswith("semi final.mkv is not where it was")
        choosing.append(another)
        client.post("/api/videos/choose")
        assert client.post(f"/api/incidents/{incident}/open").status_code == 409  # it is known by what is in it
        choosing.append(moved)
        client.post("/api/videos/choose")
        assert client.post(f"/api/incidents/{incident}/open").status_code == 200
        assert client.get(f"/api/incidents/{incident}").json()["video"]["source_path"] == str(moved)


def test_nothing_chosen_changes_nothing(elsewhere: Path, choosing: list) -> None:
    with TestClient(app) as client:
        choosing += [None, file_dialog.DialogOpen(), OSError("Windows could not show the dialog.")]
        assert client.post("/api/videos/choose").json() == {"path": None}
        assert "open already" in client.post("/api/videos/choose").json()["detail"]
        assert client.post("/api/videos/choose").status_code == 409
        assert client.get("/api/videos").json() == []


def test_the_website_has_no_such_dialog(choosing: list) -> None:
    with TestClient(create_app(EDITIONS["website"])) as client:
        assert client.post("/api/videos/choose").status_code == 403


@pytest.mark.skipif(not file_dialog.CAN_ASK, reason="only on Windows")
def test_there_is_one_dialog_at_a_time(monkeypatch) -> None:
    monkeypatch.setattr(file_dialog, "_ask", lambda *args: pytest.raises(file_dialog.DialogOpen, file_dialog.ask, *args) and None)
    assert file_dialog.ask("video", "Choose a video", "Open") is None
    monkeypatch.setattr(file_dialog, "_ask", lambda *args: Path("x"))
    assert file_dialog.ask("video", "Choose a video", "Open") == Path("x")  # the one before is over

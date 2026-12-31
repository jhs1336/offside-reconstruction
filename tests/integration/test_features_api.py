"""What each edition offers, and that what one does not offer is refused, not
only left out of the interface."""

from __future__ import annotations

import re
import time
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from backend.api import dev_access
from backend.api.features import EDITION_ENV, EDITIONS, from_environment
from backend.api.main import DEVELOPER_ROUTERS, ROUTERS, app, create_app
from tests.integration.test_incidents_api import FFMPEG, _load, _make_clip, media  # noqa: F401  (fixture)

needs_ffmpeg = pytest.mark.skipif(FFMPEG is None, reason="ffmpeg is not on PATH")


def _uploaded(client: TestClient, clip: Path) -> dict:
    """A project with this video, once its frames are timed."""
    url = f"/api/projects/{client.post('/api/projects', json={}).json()['id']}"
    response = client.post(f"{url}/video", files={"file": (clip.name, clip.read_bytes())})
    assert response.status_code == 202, response.text
    deadline = time.monotonic() + 20
    while (project := client.get(url).json())["video"]["status"] == "probing":
        assert time.monotonic() < deadline
        time.sleep(0.05)
    assert project["video"]["status"] == "ready", project
    return project


# --- which edition --------------------------------------------------------------------


def test_the_usual_app_has_everything() -> None:
    assert app.state.features == EDITIONS["development"]
    offered = set(app.openapi()["paths"])
    for router in (*ROUTERS, *DEVELOPER_ROUTERS):
        assert {route.path for route in router.routes if route.include_in_schema} <= offered


@pytest.mark.parametrize(("value", "edition"), [(None, "development"), ("", "development"), (" Website ", "website"),
                                                ("desktop", "desktop")])
def test_the_edition_comes_from_the_environment(value, edition, monkeypatch) -> None:
    monkeypatch.delenv(EDITION_ENV, raising=False)
    if value is not None:
        monkeypatch.setenv(EDITION_ENV, value)
    assert from_environment().edition == edition
    assert create_app().state.features == EDITIONS[edition]


def test_an_unknown_edition_does_not_start(monkeypatch) -> None:
    monkeypatch.setenv(EDITION_ENV, "webiste")
    with pytest.raises(ValueError, match="webiste"):
        create_app()


@pytest.mark.parametrize("edition", EDITIONS)
def test_the_interface_is_told(edition) -> None:
    with TestClient(create_app(EDITIONS[edition])) as client:
        assert client.get("/api/features").json() == EDITIONS[edition].model_dump()
        assert client.get("/health").json() == {"status": "ok"}


# --- what is released -----------------------------------------------------------------


@pytest.mark.parametrize("edition", ["website", "desktop"])
def test_no_developer_tools_even_with_their_key(edition, monkeypatch) -> None:
    monkeypatch.setenv(dev_access.KEY_ENV, "a key")
    with TestClient(create_app(EDITIONS[edition])) as client:
        assert client.app.state.dev_access is None and client.app.state.dev_log is None
        nowhere = client.get("/api/nowhere")
        routes = [(method, re.sub(r"{[^}]*}", "x", route.path)) for router in DEVELOPER_ROUTERS
                  for route in router.routes for method in route.methods - {"HEAD"}]
        assert len(routes) >= 30
        for method, path in routes:
            answer = client.request(method, path, **({"json": {"key": "a key"}} if method in ("POST", "PUT") else {}))
            assert (answer.status_code, answer.content) == (404, nowhere.content), (method, path)


@pytest.mark.parametrize("edition", EDITIONS)
def test_only_the_usual_app_uses_the_spotter(edition) -> None:
    with TestClient(create_app(EDITIONS[edition])) as client:
        assert (client.app.state.pass_scans._spotter is not None) == (edition == "development")


# --- the website ----------------------------------------------------------------------


@needs_ffmpeg
def test_the_website_opens_nothing_on_the_computer(media: Path) -> None:  # noqa: F811
    clip = media / "clip.mkv"
    with TestClient(create_app(EDITIONS["website"])) as client:
        assert client.get("/api/videos").status_code == 403
        assert client.post("/api/videos", json={"source": {"kind": "local_path", "path": str(clip)}}).status_code == 403
        project = client.post("/api/projects", json={}).json()
        answer = client.post(f"/api/projects/{project['id']}/video", data={"path": str(clip)})
        assert answer.status_code == 403 and "folder" in answer.json()["detail"]


@needs_ffmpeg
def test_the_website_keeps_nothing_and_shows_nobody_elses(media: Path, tmp_path: Path) -> None:  # noqa: F811
    with TestClient(app) as usual:  # someone's own incident, in the usual folders
        video = _load(usual, media / "clip.mkv")
        pts = usual.get(f"/api/videos/{video['id']}/frames").json()["pts"]
        assert usual.post("/api/incidents", json={"video_id": video["id"], "pts": pts[3]}).status_code == 201
    before = sorted(p for p in tmp_path.rglob("*") if p.is_file())

    with TestClient(create_app(EDITIONS["website"])) as client:
        state = client.app.state
        folders = [state.incident_store.root, state.projects.root, state.video_store.root, state.stage_cache.path.parent,
                   *state.media_roots]
        assert client.get("/api/incidents").json() == [] and client.get("/api/projects").json() == []
        project = _uploaded(client, media / "clip.mkv")
        url = f"/api/projects/{project['id']}"
        frames = client.get(f"{url}/frames").json()["pts"]
        assert client.put(f"{url}/moment", json={"pts": frames[3]}).status_code == 200
        assert len(client.get("/api/incidents").json()) == 1
        assert list(state.media_roots[0].rglob("clip.mkv"))
    # Gone with everything in it, and the usual folders are as they were.
    assert len({f.parent for f in folders}) == 1 and not folders[0].parent.exists()
    assert sorted(p for p in tmp_path.rglob("*") if p.is_file()) == before


@needs_ffmpeg
def test_the_website_searches_a_short_stretch_only(tmp_path: Path) -> None:
    clip = tmp_path / "long.mkv"
    _make_clip(clip, frames=600)  # 47.6 s: 0.08 s a frame after the first few
    # A clip this long is not taken in the first place (test_uploads_api); the search has its own limit.
    features = EDITIONS["website"].model_copy(update={"longest_video_s": None})
    with TestClient(create_app(features)) as client:
        started = []
        client.app.state.pass_scans.start = lambda store, entry, record: started.append(record)
        video = _uploaded(client, clip)["video"]["id"]
        pts = client.get(f"/api/videos/{video}/frames").json()["pts"]
        scans = f"/api/videos/{video}/pass-scans"
        whole = client.post(scans, json={})
        assert whole.status_code == 403 and "30 seconds" in whole.json()["detail"]
        assert client.get(scans).json()["scans"] == []  # nothing is left of it
        assert client.post(scans, json={"start_pts": pts[100], "end_pts": pts[495]}).status_code == 403  # 31.6 s
        assert started == []
        # What the interface asks for: 15 seconds either side.
        response = client.post(scans, json={"start_pts": pts[100], "end_pts": pts[475]})
        assert response.status_code == 202, response.text
        assert len(started) == 1

        # One that is there and too long is not gone on with either.
        store = client.app.state.video_store
        store.save_scan(started[0].model_copy(update={"last_frame_index": 599}))
        assert client.post(f"{scans}/{started[0].id}/resume").status_code == 403
        assert len(started) == 1


# --- the desktop app ------------------------------------------------------------------


@needs_ffmpeg
def test_the_desktop_app_opens_files_where_they_are_and_keeps_projects(media: Path) -> None:  # noqa: F811
    for _ in range(2):  # the second time it was closed in between
        with TestClient(create_app(EDITIONS["desktop"])) as client:
            assert [v["file_name"] for v in client.get("/api/videos").json()] == ["clip.mkv"]
            _load(client, media / "clip.mkv")
            project = client.post("/api/projects", json={"name": "Kept"}).json()
            answer = client.post(f"/api/projects/{project['id']}/video", files={"file": ("a.mkv", b"x")})
            assert answer.status_code == 403
    with TestClient(create_app(EDITIONS["desktop"])) as client:
        assert [p["name"] for p in client.get("/api/projects").json()] == ["Kept", "Kept"]

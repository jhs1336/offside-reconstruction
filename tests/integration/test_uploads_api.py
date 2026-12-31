"""Sending a file in parts, and what of it is refused."""

from __future__ import annotations

import io
import time
import zipfile
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from backend.api import uploads
from backend.api.features import EDITIONS
from backend.api.main import create_app
from tests.integration.test_incidents_api import FFMPEG, _make_clip

pytestmark = pytest.mark.skipif(FFMPEG is None, reason="ffmpeg is not on PATH")
ID, OTHER = f"upl_{'a' * 32}", f"upl_{'b' * 32}"


@pytest.fixture
def client():
    with TestClient(create_app(EDITIONS["website"])) as client:
        yield client


def _send(client: TestClient, data: bytes, upload: str = ID, part: int = 1000) -> None:
    for at in range(0, len(data), part):
        answer = client.put(f"/api/uploads/{upload}?offset={at}", content=data[at:at + part])
        assert answer.json() == {"received": min(at + part, len(data))}, answer.text


def _ready(client: TestClient, video: dict) -> dict:
    deadline = time.monotonic() + 20
    while video["status"] == "probing":
        assert time.monotonic() < deadline
        time.sleep(0.05)
        video = client.get(f"/api/videos/{video['id']}").json()
    assert video["status"] == "ready", video
    return video


def test_a_video_sent_in_parts_is_opened(client: TestClient, tmp_path: Path) -> None:
    clip = tmp_path / "a clip.mkv"
    _make_clip(clip)
    _send(client, clip.read_bytes())
    answer = client.post(f"/api/uploads/{ID}/video", json={"file_name": "../a clip.mkv"})
    assert answer.status_code == 202, answer.text
    video = _ready(client, answer.json())
    assert video["file_name"] == "a clip.mkv"
    # An incident can be made of it, and what was sent is not there a second time.
    pts = client.get(f"/api/videos/{video['id']}/frames").json()["pts"]
    assert client.post("/api/incidents", json={"video_id": video["id"], "pts": pts[3]}).status_code == 201
    assert client.post(f"/api/uploads/{ID}/video", json={"file_name": "a.mkv"}).status_code == 404


def test_a_part_that_may_have_arrived_can_be_sent_again(client: TestClient) -> None:
    url = f"/api/uploads/{ID}"
    assert client.put(f"{url}?offset=0", content=b"abc").json() == {"received": 3}
    again = client.put(f"{url}?offset=0", content=b"abc")
    assert again.status_code == 409 and again.json()["received"] == 3
    ahead = client.put(f"{url}?offset=9", content=b"x")
    assert ahead.status_code == 409 and ahead.json()["received"] == 3
    assert client.put(f"{url}?offset=3", content=b"de").json() == {"received": 5}


@pytest.mark.parametrize("name", ["..%2f..%2fx", "upl_1", f"UPL_{'a' * 32}"])
def test_an_id_is_never_a_path(client: TestClient, name: str) -> None:
    assert client.put(f"/api/uploads/{name}?offset=0", content=b"x").status_code in (404, 422)
    outside = client.app.state.media_roots[0].parent / "outside"
    outside.write_bytes(b"x")
    # The form is not checked by the route's own pattern.
    assert client.post("/api/projects/import", data={"upload": "../../../outside"}).status_code == 404
    assert outside.exists()


def test_what_is_too_large_or_too_long_is_refused(client: TestClient, tmp_path: Path, monkeypatch) -> None:
    long, clip = tmp_path / "long.mkv", tmp_path / "clip.mkv"
    _make_clip(long, frames=600)  # 47.6 s
    _make_clip(clip)
    _send(client, long.read_bytes(), part=1 << 20)
    refused = client.post(f"/api/uploads/{ID}/video", json={"file_name": "long.mkv"})
    assert refused.status_code == 413 and "48 seconds" in refused.json()["detail"], refused.text
    # By the project's own route too.
    project = client.post("/api/projects", json={}).json()["id"]
    refused = client.post(f"/api/projects/{project}/video", files={"file": ("long.mkv", long.read_bytes())})
    assert refused.status_code == 413
    assert not [p for p in client.app.state.media_roots[0].rglob("*") if p.is_file()]

    with monkeypatch.context() as patch:
        patch.setattr(uploads, "LARGEST_PART", 10)
        assert client.put(f"/api/uploads/{OTHER}?offset=0", content=b"x" * 11).status_code == 413
    client.app.state.uploads._largest = 15
    assert client.put(f"/api/uploads/{OTHER}?offset=0", content=b"x" * 10).status_code == 200
    assert client.put(f"/api/uploads/{OTHER}?offset=10", content=b"x" * 6).status_code == 413
    assert client.put(f"/api/uploads/{OTHER}?offset=0", content=b"x").status_code == 200  # nothing is left of it

    client.app.state.uploads._largest = None
    small = client.app.state.features.model_copy(update={"largest_video_mb": 0.001})
    monkeypatch.setattr(client.app.state, "features", small)
    _send(client, clip.read_bytes(), f"upl_{'c' * 32}")
    refused = client.post(f"/api/uploads/upl_{'c' * 32}/video", json={"file_name": "clip.mkv"})
    assert refused.status_code == 413 and "MB" in refused.json()["detail"]


def test_what_is_no_video_is_refused(client: TestClient) -> None:
    _send(client, b"not a video at all")
    assert client.post(f"/api/uploads/{ID}/video", json={"file_name": "a.mp4"}).status_code == 400
    _send(client, b"not a video at all")
    assert client.post(f"/api/uploads/{ID}/video", json={"file_name": "a.txt"}).status_code == 400


def test_a_project_comes_back_as_it_was_and_finds_its_video_when_that_is_sent(tmp_path: Path) -> None:
    """What the website does: an incident is saved in the browser as its
    export, and opened by another backend under the same addresses."""
    clip = tmp_path / "clip.mkv"
    _make_clip(clip)
    with TestClient(create_app(EDITIONS["website"])) as first:
        _send(first, clip.read_bytes(), part=1 << 20)
        video = _ready(first, first.post(f"/api/uploads/{ID}/video", json={"file_name": "clip.mkv"}).json())
        pts = first.get(f"/api/videos/{video['id']}/frames").json()["pts"]
        incident = first.post("/api/incidents", json={"video_id": video["id"], "pts": pts[3]}).json()["id"]
        project = first.post("/api/projects", json={"incident_id": incident}).json()["id"]
        first.patch(f"/api/projects/{project}", json={"name": "Cup final"})
        saved = first.get(f"/api/projects/{project}/export?video=false").content

    with TestClient(create_app(EDITIONS["website"])) as second:
        _send(second, saved, part=1 << 20)
        made = second.post("/api/projects/import", data={"upload": ID}).json()
        assert (made["incident_id"], made["project_id"], made["name"]) == (incident, project, "Cup final")
        assert not made["copy_of_one_here"] and not made["video_found"] and made["left_out"] == []
        assert second.post(f"/api/incidents/{incident}/open").status_code in (403, 409)
        _send(second, clip.read_bytes(), OTHER, part=1 << 20)
        # Under another name: it is known by what is in it.
        second.post(f"/api/uploads/{OTHER}/video", json={"file_name": "again.mkv"})
        assert _ready(second, second.post(f"/api/incidents/{incident}/open").json())["id"] == video["id"]


def test_where_files_are_opened_in_place_nothing_is_sent() -> None:
    with TestClient(create_app(EDITIONS["desktop"])) as client:
        assert client.put(f"/api/uploads/{ID}?offset=0", content=b"x").status_code == 403
        assert client.post("/api/projects/import", data={"upload": ID}).status_code == 403


def test_what_somebody_has_already_is_not_exported_again(tmp_path: Path) -> None:
    """The website saves after every change: only what changed is sent."""
    clip = tmp_path / "clip.mkv"
    _make_clip(clip)
    with TestClient(create_app(EDITIONS["website"])) as client:
        _send(client, clip.read_bytes(), part=1 << 20)
        video = _ready(client, client.post(f"/api/uploads/{ID}/video", json={"file_name": "clip.mkv"}).json())
        pts = client.get(f"/api/videos/{video['id']}/frames").json()["pts"]
        incident = client.post("/api/incidents", json={"video_id": video["id"], "pts": pts[3]}).json()["id"]
        url = f"/api/projects/{client.post('/api/projects', json={'incident_id': incident}).json()['id']}/export"

        def export(*have: str) -> tuple[zipfile.ZipFile, list[str]]:
            answer = client.get(url, params={"have": list(have)})
            assert answer.status_code == 200, answer.text
            return zipfile.ZipFile(io.BytesIO(answer.content)), answer.headers["x-offside-unchanged"].split(",")

        whole, left_out = export()
        assert left_out == [""]
        frame = f"incident/frame.png~{whole.getinfo('incident/frame.png').CRC:x}"
        record = f"incident/incident.json~{whole.getinfo('incident/incident.json').CRC:x}"
        rest, left_out = export(frame, record)
        assert left_out == ["incident/frame.png", "incident/incident.json"]
        assert set(whole.namelist()) - set(rest.namelist()) == set(left_out)

        client.put(f"/api/incidents/{incident}/annotations", json={"note": "Changed", "points": []})
        rest, left_out = export(frame, record)
        assert left_out == ["incident/frame.png"] and b"Changed" in rest.read("incident/incident.json")
        # Nothing is looked for by a name that is no file of an incident, nor left out for one.
        assert export("incident/../../x~0", "project.json~0", "x~0")[1] == [""]
        assert client.get(url, params={"have": ["incident/frame.png~zz"]}).status_code == 422

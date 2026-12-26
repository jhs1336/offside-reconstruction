"""The developer tools: there only with a key, and what they do to an
incident's files. Nothing is deleted at once, and everything can be put back."""

from __future__ import annotations

import io
import json
import logging
import zipfile
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from backend.api import dev_access, dev_files, dev_tools
from backend.api.dev_access import COOKIE, SESSION_S, DevAccess, configured_key
from backend.api.main import app
from tests.integration.test_calibration_api import _incident
from tests.integration.test_calibration_api import client as pitch_client  # noqa: F401  (fixture)
from tests.integration.test_incidents_api import FFMPEG, client, incident, media  # noqa: F401  (fixtures)

needs_ffmpeg = pytest.mark.skipif(FFMPEG is None, reason="ffmpeg is not on PATH")
KEY = "a key for the tests"
UNKNOWN = "inc_" + "0" * 32
DEV_ROUTES = [*dev_access.router.routes, *dev_tools.router.routes]


@pytest.fixture(autouse=True)
def _own_folders(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("OFFSIDE_VIDEOS_DIR", str(tmp_path / "videos"))
    monkeypatch.setenv("OFFSIDE_INCIDENTS_DIR", str(tmp_path / "incidents"))
    monkeypatch.setenv(dev_access.KEY_ENV, KEY)
    monkeypatch.setattr(dev_access, "WRONG_KEY_S", 0)


def _unlock(client: TestClient) -> None:  # noqa: F811
    assert client.post("/api/dev/session", json={"key": KEY}).status_code == 200


def _every_route(client: TestClient):  # noqa: F811
    for route in DEV_ROUTES:
        path = route.path.replace("{incident_id}", UNKNOWN).replace("{name:path}", "x").replace("{name}", "x")
        path = path.replace("{entry_id}", "x").replace("{video_id}", "x")
        for method in route.methods - {"HEAD"}:
            # Bodies that would pass, so that only the lock can answer.
            body = {"key": "x"} if path == "/api/dev/session" else {"names": ["x"]}
            sent = {"json": body} if method in ("POST", "PUT") else {}
            yield method, path, client.request(method, path, **sent)


# --- the key --------------------------------------------------------------------------


def test_without_a_key_there_is_nothing(monkeypatch) -> None:
    monkeypatch.setenv(dev_access.KEY_ENV, "")
    with TestClient(app) as c:
        assert app.state.dev_log is None
        nowhere = c.get("/api/nowhere")
        answers = list(_every_route(c))
        assert len(answers) >= 20
        for method, path, answer in answers:
            assert (answer.status_code, answer.content) == (404, nowhere.content), (method, path)


def test_with_a_key_everything_is_locked_until_it_is_given() -> None:
    with TestClient(app) as c:
        for method, path, answer in _every_route(c):
            if path != "/api/dev/session":
                assert answer.status_code == 401, (method, path)
        assert c.get("/api/dev/session").status_code == 401
        assert c.post("/api/dev/session", json={"key": "wrong"}).status_code == 403
        assert c.get("/api/dev/session").status_code == 401

        opened = c.post("/api/dev/session", json={"key": f" {KEY} "})
        assert opened.status_code == 200
        cookie = opened.headers["set-cookie"]
        assert "HttpOnly" in cookie and "SameSite=strict" in cookie and "Path=/api/dev" in cookie and KEY not in cookie
        assert c.get("/api/dev/session").json() == {"open": True}

        assert c.delete("/api/dev/session").status_code == 200
        assert c.get("/api/dev/session").status_code == 401


def test_the_routes_are_not_in_the_api_docs() -> None:
    with TestClient(app) as c:
        assert not [p for p in c.get("/openapi.json").json()["paths"] if p.startswith("/api/dev")]


def test_sessions_end_and_cannot_be_made_up() -> None:
    access = DevAccess(KEY)
    session = access.session(now=1000)
    assert access.valid(session, now=1000 + SESSION_S - 1)
    assert not access.valid(session, now=1000 + SESSION_S)
    assert not DevAccess("another key").valid(session, now=1000)
    expires, signature = session.split(".")
    for made_up in (None, "", ".", expires, f"{int(expires) + 1}.{signature}", f"-1.{signature}", f"²³.{signature}",
                    f"{expires}.é"):
        assert not access.valid(made_up, now=1000), made_up


def test_where_the_key_is_read_from(tmp_path: Path, monkeypatch) -> None:
    file = tmp_path / ".env"
    file.write_text('# mine\nOFFSIDE_DEV_TOOLS_KEY="from $the file"\n', encoding="utf-8-sig")
    assert configured_key(file) == KEY  # the environment comes first
    monkeypatch.setenv(dev_access.KEY_ENV, "  ")
    assert configured_key(file) is None  # set to nothing: off
    monkeypatch.delenv(dev_access.KEY_ENV)
    assert configured_key(file) == "from $the file"
    assert configured_key(tmp_path / "missing") is None


# --- an incident's files --------------------------------------------------------------


@needs_ffmpeg
def test_files_are_listed_read_and_archived(client: TestClient, incident: dict) -> None:  # noqa: F811
    _unlock(client)
    base = f"/api/dev/incidents/{incident['id']}"
    files = {f["name"]: f for f in client.get(f"{base}/files").json()}
    assert list(files) == ["incident.json", "frame.png"]
    assert not files["incident.json"]["removable"] and files["incident.json"]["editable"]
    assert client.get(f"{base}/files/incident.json").json()["id"] == incident["id"]
    assert client.get(f"{base}/files/frame.png").headers["content-type"] == "image/png"
    for name in ("missing.json", "..", "..%2F..%2Fx", "%2E%2E%5Cx"):
        assert client.get(f"{base}/files/{name}").status_code in (404, 405), name
    assert client.get(f"/api/dev/incidents/{UNKNOWN}/files").status_code == 404

    answer = client.get(f"{base}/archive")
    with zipfile.ZipFile(io.BytesIO(answer.content)) as archive:
        assert archive.namelist() == [f"{incident['id']}/frame.png", f"{incident['id']}/incident.json"]


@needs_ffmpeg
def test_a_removed_file_can_be_put_back(pitch_client: TestClient) -> None:  # noqa: F811
    c = pitch_client
    _unlock(c)
    record = _incident(c)
    base, dev = f"/api/incidents/{record['id']}", f"/api/dev/incidents/{record['id']}"
    folder = app.state.incident_store.root / record["id"]
    (folder / "selection.json").write_text('{"first": 1}', encoding="utf-8")

    assert c.post(f"{dev}/files/remove", json={"names": ["incident.json"]}).status_code == 404
    assert c.post(f"{dev}/files/remove", json={"names": ["selection.json", "missing"]}).status_code == 404
    assert (folder / "selection.json").is_file()  # all of them or none

    entry = c.post(f"{dev}/files/remove", json={"names": ["selection.json"]}).json()
    assert entry["kind"] == "files" and entry["names"] == ["selection.json"]
    assert not (folder / "selection.json").exists()
    assert [i["id"] for i in c.get("/api/incidents").json()] == [record["id"]]  # the trash is no incident

    # Something newer took its place: that goes to the trash when the old one comes back.
    (folder / "selection.json").write_text('{"second": 2}', encoding="utf-8")
    assert c.post(f"/api/dev/trash/{entry['id']}/restore").status_code == 200
    assert json.loads((folder / "selection.json").read_text(encoding="utf-8")) == {"first": 1}
    (newer,) = c.get("/api/dev/trash").json()
    assert newer["id"] != entry["id"] and newer["names"] == ["selection.json"]

    assert c.get(base).status_code == 200


@needs_ffmpeg
def test_a_removed_incident_can_be_put_back_or_deleted(client: TestClient, incident: dict) -> None:  # noqa: F811
    _unlock(client)
    dev = f"/api/dev/incidents/{incident['id']}"
    entry = client.delete(dev).json()
    assert entry["kind"] == "incident" and entry["title"].startswith("clip.mkv, 0:00.")
    assert client.get("/api/incidents").json() == [] and client.get(f"/api/incidents/{incident['id']}").status_code == 404
    assert client.delete(dev).status_code == 404

    assert client.post(f"/api/dev/trash/{entry['id']}/restore").status_code == 200
    assert client.get(f"/api/incidents/{incident['id']}").json() == incident
    assert client.get("/api/dev/trash").json() == []

    entry = client.delete(dev).json()
    for bad in ("x", "..", "20261223T000000-00000000"):
        assert client.delete(f"/api/dev/trash/{bad}").status_code in (404, 405)
    assert client.delete(f"/api/dev/trash/{entry['id']}").json() == []
    assert client.post(f"/api/dev/trash/{entry['id']}/restore").status_code == 404
    root = app.state.incident_store.root
    assert not (root / incident["id"]).exists() and not list((root / dev_files.TRASH).iterdir())


@needs_ffmpeg
def test_files_in_use_stay_where_they_are(client: TestClient, incident: dict, monkeypatch) -> None:  # noqa: F811
    _unlock(client)
    folder = app.state.incident_store.root / incident["id"]
    for name in ("a.json", "b.json"):
        (folder / name).write_text("{}", encoding="utf-8")
    move = dev_files.os.replace

    def busy(source, target):
        if Path(source).name == "b.json":
            raise PermissionError(13, "in use")
        move(source, target)

    monkeypatch.setattr(dev_files.os, "replace", busy)
    answer = client.post(f"/api/dev/incidents/{incident['id']}/files/remove", json={"names": ["a.json", "b.json"]})
    assert answer.status_code == 409 and "open" in answer.json()["detail"]
    assert (folder / "a.json").is_file() and (folder / "b.json").is_file()
    assert client.get("/api/dev/trash").json() == []


@needs_ffmpeg
def test_nothing_is_removed_while_the_incident_is_followed(client: TestClient, incident: dict) -> None:  # noqa: F811
    from backend.api.ball_tracking import _Job
    from backend.api.ball_tracking_models import BallTrackProgress

    _unlock(client)
    app.state.ball_tracking._jobs[incident["id"]] = job = _Job(BallTrackProgress(done=3, total=9))
    assert client.get("/api/dev/jobs").json() == [
        {"kind": "ball", "id": incident["id"], "state": "running", "stage": None, "done": 3, "total": 9, "error": None}]
    assert client.delete(f"/api/dev/incidents/{incident['id']}").status_code == 409
    job.running = False
    assert client.get("/api/dev/jobs").json()[0]["state"] == "done"
    assert client.delete(f"/api/dev/incidents/{incident['id']}").status_code == 200


@needs_ffmpeg
def test_a_record_edited_by_hand_has_to_be_a_valid_one(client: TestClient, incident: dict) -> None:  # noqa: F811
    _unlock(client)
    file = f"/api/dev/incidents/{incident['id']}/files/incident.json"
    record = client.get(file).json()
    record["annotations"]["note"] = "Edited"
    assert client.put(file, json=record).status_code == 200
    assert client.get(f"/api/incidents/{incident['id']}").json()["annotations"]["note"] == "Edited"
    (before,) = client.get("/api/dev/trash").json()
    assert before["names"] == ["incident.json"]

    wrong = client.put(file, json={**record, "timing": {}})
    assert wrong.status_code == 422 and "timing.pts" in wrong.json()["detail"]
    assert client.put(file, json={**record, "id": UNKNOWN}).status_code == 422
    assert client.put(file.replace("incident.json", "frame.png"), json={}).status_code == 404
    assert client.get(file).json()["annotations"]["note"] == "Edited" and len(client.get("/api/dev/trash").json()) == 1

    assert client.post(f"/api/dev/trash/{before['id']}/restore").status_code == 200
    assert client.get(f"/api/incidents/{incident['id']}").json() == incident


@needs_ffmpeg
def test_a_copy_is_an_incident_of_its_own(pitch_client: TestClient) -> None:  # noqa: F811
    from tests.integration.test_calibration_api import _camera_points

    c = pitch_client
    _unlock(c)
    record = _incident(c)
    base = f"/api/incidents/{record['id']}"
    assert c.put(f"{base}/calibration", json={"points": _camera_points()}).status_code == 200

    answer = c.post(f"/api/dev/incidents/{record['id']}/copy")
    assert answer.status_code == 201
    copy = answer.json()
    assert copy["id"] != record["id"] and copy["annotations"]["note"].startswith("Copy.")
    assert [i["id"] for i in c.get("/api/incidents").json()] == [copy["id"], record["id"]]
    mine, theirs = (c.get(f"/api/incidents/{i}/calibration").json() for i in (record["id"], copy["id"]))
    assert theirs == {**mine, "incident_id": copy["id"]}
    assert c.get(f"/api/incidents/{copy['id']}/frame").content == c.get(f"{base}/frame").content

    c.delete(f"/api/dev/incidents/{copy['id']}")
    assert c.get(f"{base}/calibration").json() == mine
    assert not list(app.state.incident_store.root.glob(".staging-*"))


# --- the backend ----------------------------------------------------------------------


@needs_ffmpeg
def test_what_the_backend_says_of_itself(client: TestClient, incident: dict, tmp_path: Path) -> None:  # noqa: F811
    _unlock(client)
    body = client.get("/api/dev/backend").json()
    assert {s["name"] for s in body["settings"]} == {"OFFSIDE_MEDIA_ROOTS", "OFFSIDE_INCIDENTS_DIR",
                                                     "OFFSIDE_VIDEOS_DIR", "OFFSIDE_PROJECTS_DIR",
                                                     "OFFSIDE_CACHE_DIR", "OFFSIDE_CACHE_GB", "OFFSIDE_GROUND_POSE"}
    assert KEY not in json.dumps(body)
    assert [s["items"] for s in body["storage"]][:3] == [1, 0, 0]
    assert [s["label"].split(":")[0] for s in body["storage"]][3:] == ["Projects", "Cache"]
    client.delete(f"/api/dev/incidents/{incident['id']}")
    stored = client.get("/api/dev/backend").json()["storage"]
    assert [s["items"] for s in stored][:3] == [0, 0, 1] and stored[0]["size_bytes"] == 0 and stored[2]["size_bytes"] > 0

    assert "/api/incidents/{incident_id}/pipeline" in client.get("/api/dev/routes").json()["paths"]


def test_idle_models_are_released() -> None:
    with TestClient(app) as c:
        _unlock(c)
        app.state.detection._detector = object()
        app.state.bodies._models["any"] = object()
        assert c.get("/api/dev/backend").json()["loaded"] == ["People detector", "3D bodies: any"]
        with app.state.bodies.lock:  # in use: it stays
            assert c.post("/api/dev/models/release").json() == ["People detector"]
        assert c.post("/api/dev/models/release").json() == ["3D bodies: any"]
        assert c.get("/api/dev/backend").json()["loaded"] == []


@needs_ffmpeg
def test_videos_and_what_is_saved_about_them(client: TestClient, incident: dict) -> None:  # noqa: F811
    _unlock(client)
    video = incident["video"]["video_id"]
    folder = app.state.video_store.root / video
    (folder / "pass_scans").mkdir(parents=True)
    (folder / "pass_scans" / "scan.json").write_text("{}", encoding="utf-8")
    (folder.parent / "secret.json").write_text("{}", encoding="utf-8")
    (known,) = client.get("/api/dev/videos").json()
    assert known["id"] == video and known["file_name"] == "clip.mkv" and known["found"] and known["state"] == "ready"
    assert known["incidents"] == [incident["id"]] and [f["name"] for f in known["files"]] == ["pass_scans/scan.json"]
    assert client.get(f"/api/dev/videos/{video}/files/pass_scans/scan.json").json() == {}
    for name in ("..%2Fsecret.json", "missing.json", "%2E%2E%5Csecret.json"):
        assert client.get(f"/api/dev/videos/{video}/files/{name}").status_code == 404, name


def test_the_log_has_each_line_once() -> None:
    with TestClient(app) as c:
        _unlock(c)
        logger = logging.getLogger("uvicorn.error")
        logger.warning("a line")
        try:
            raise ValueError("went wrong")
        except ValueError:
            logging.getLogger("backend.somewhere").exception("a failure")
        lines = [x for x in c.get("/api/dev/log").json() if x["logger"] in ("uvicorn.error", "backend.somewhere")]
        assert [x["text"].splitlines()[0] for x in lines] == ["a line", "a failure"]
        assert "ValueError: went wrong" in lines[1]["text"]
        assert c.get("/api/dev/log", params={"after": lines[1]["number"]}).json() == []
        kept = app.state.dev_log
    assert kept not in logging.getLogger().handlers

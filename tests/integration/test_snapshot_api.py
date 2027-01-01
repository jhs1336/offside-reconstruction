"""What the website saves to show a finished incident without a backend: the
same answers as the backend gives, about exactly what is in the project's file."""

from __future__ import annotations

import io
import json
import zipfile

import pytest
from fastapi.testclient import TestClient

from backend.api import project_archive
from backend.api.bodies import BodyService
from backend.api.main import app
from backend.api.snapshot import INDEX, same_question
from tests.integration.test_bodies_api import BoxModel
from tests.integration.test_ground_positions_api import poses  # noqa: F401  (fixture)
from tests.integration.test_selection_api import _ready
from tests.integration.test_teams_api import FFMPEG, client  # noqa: F401  (fixture)

pytestmark = pytest.mark.skipif(FFMPEG is None, reason="ffmpeg is not on PATH")


@pytest.fixture
def finished(client: TestClient, poses) -> tuple[TestClient, str, str]:  # noqa: F811
    """An incident with bodies and an answer: its address, and its project's."""
    base, _ = _ready(client, ground=True)
    client.put(f"{base}/selection/ball", json={"image": [236, 139]})
    app.state.bodies = BodyService(factory=BoxModel)
    assert client.post(f"{base}/bodies?placement=contact").status_code == 200
    project = client.post("/api/projects", json={"incident_id": base.rsplit("/", 1)[1]}).json()["id"]
    return client, base, f"/api/projects/{project}"


def _zip(data: bytes) -> zipfile.ZipFile:
    return zipfile.ZipFile(io.BytesIO(data))


def test_it_answers_as_the_backend_does(finished) -> None:
    client, base, project = finished
    answer = client.get(f"{project}/snapshot")
    assert answer.status_code == 200, answer.text
    made, file = _zip(answer.content), _zip(client.get(f"{project}/export").content)
    index = json.loads(made.read(INDEX))
    assert index["files"] == {i.filename: f"{i.CRC:x}" for i in file.infolist() if i.filename != project_archive.MANIFEST}

    for question, said in index["answers"].items():
        now = client.get(question)
        data = (file if said["entry"].startswith("incident/") else made).read(said["entry"])
        assert (now.status_code, now.headers["content-type"].partition(";")[0], now.content) == (
            said["status"], said["type"], data), question

    scene = client.get(f"{base}/scene?approach=auto").json()["scene"]
    # The largest part is only in the project's file.
    assert index["answers"][same_question(scene["bodies"]["mesh_url"])]["entry"].startswith("incident/")
    assert index["answers"][f"{base}/frame"]["entry"].startswith("incident/")
    for a in scene["offside"]["result"]["attackers"]:
        assert f"{base}/quality?about={a['key']}" in index["answers"]
    # There is no such thing: that is an answer too.
    assert index["answers"][f"{base}/ball-track"]["status"] in (200, 404)


def test_what_one_has_already_is_left_out(finished) -> None:
    client, base, project = finished
    before = _zip(client.get(f"{project}/snapshot").content)
    have = [n for n in before.namelist() if n != INDEX]
    assert client.put(f"{base}/selection/opponents-out-of-view", json={"count": 1}).status_code == 200
    answer = client.get(f"{project}/snapshot", params={"have": have})
    after = _zip(answer.content)
    same = answer.headers["x-offside-unchanged"].split(",")
    assert same and set(same) < set(have) and not set(same) & set(after.namelist())
    answers = json.loads(after.read(INDEX))["answers"]
    assert {a["entry"] for a in answers.values() if a["entry"].startswith("answers/")} == {*same, *after.namelist()} - {INDEX}
    assert json.loads(after.read(answers[f"{base}/selection"]["entry"])) == client.get(f"{base}/selection").json()


def test_only_of_one_that_is_finished_and_left_alone(client: TestClient, finished, monkeypatch) -> None:  # noqa: F811
    client, base, project = finished
    # Something is saved while the answers are given.
    real, calls = project_archive.versions, []

    def changing(*args):
        calls.append(args)
        return {**real(*args), "incident/selection.json": len(calls)}

    monkeypatch.setattr(project_archive, "versions", changing)
    assert client.get(f"{project}/snapshot").status_code == 409
    monkeypatch.undo()
    assert client.get(f"{project}/snapshot").status_code == 200
    # The bodies are of the people found before.
    client.detector.shift = 1.0  # type: ignore[attr-defined]
    assert client.post(f"{base}/detection").status_code == 200
    assert client.get(f"{project}/snapshot").status_code == 409


def test_without_an_answer_or_a_project_there_is_none(client: TestClient) -> None:  # noqa: F811
    base, _ = _ready(client)
    project = client.post("/api/projects", json={"incident_id": base.rsplit("/", 1)[1]}).json()["id"]
    answer = client.get(f"/api/projects/{project}/snapshot")
    assert answer.status_code == 409 and "not finished" in answer.json()["detail"]
    assert client.get("/api/projects/prj_" + "0" * 32 + "/snapshot").status_code == 404
    empty = client.post("/api/projects", json={}).json()["id"]
    assert client.get(f"/api/projects/{empty}/snapshot").status_code == 404

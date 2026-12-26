"""What a project keeps besides its results: names and progress, the answers it
has had, the jobs that have run, and all of it as one file."""

from __future__ import annotations

import io
import json
import shutil
import zipfile
from pathlib import Path
from urllib.parse import unquote

import pytest
from fastapi.testclient import TestClient

from backend.api import dev_files, project_archive
from backend.api.incident_store import IncidentStore
from backend.api.job_history import JobHistory
from backend.api.jobs import JobManager
from backend.api.video_registry import VideoRegistry
from tests.integration.test_ground_positions_api import poses  # noqa: F401  (fixture)
from tests.integration.test_projects_api import _calibrated_and_detected, _ended, _project_of, _until, api, incident  # noqa: F401
from tests.integration.test_teams_api import FFMPEG, client  # noqa: F401  (fixture)

pytestmark = pytest.mark.skipif(FFMPEG is None, reason="ffmpeg is not on PATH")
UNKNOWN = "inc_" + "0" * 32


def _reconstructed(api: TestClient, incident: dict) -> str:  # noqa: F811
    url = _calibrated_and_detected(api, incident)
    assert _ended(api, api.post(f"{url}/reconstruction"))["state"] == "done"
    return url


# --- names and progress ---------------------------------------------------------------


def test_names_and_progress_are_kept_with_the_incident(api: TestClient, incident: dict) -> None:  # noqa: F811
    url = f"/api/incidents/{incident['id']}/workspace"
    assert api.get(url).status_code == 200 and api.get(url).json() is None
    saved = api.patch(url, json={"names": {"det_001": "Müller", "team0": "Bayern"}, "confirmed": 3}).json()
    assert saved["names"] == {"det_001": "Müller", "team0": "Bayern"} and saved["confirmed"] == 3
    # Only what is sent changes, and a name taken away is gone.
    saved = api.patch(url, json={"names": {"det_001": "", "det_002": "Kane"}, "held": True}).json()
    assert saved["names"] == {"team0": "Bayern", "det_002": "Kane"} and saved["confirmed"] == 3 and saved["held"]
    assert api.get(url).json() == saved
    for wrong in ({"confirmed": 9}, {"names": {"x": "y" * 201}}, {"nonsense": 1}, {"flights": ["moon"]}):
        assert api.patch(url, json=wrong).status_code == 422, wrong
    assert api.get(f"/api/incidents/{UNKNOWN}/workspace").status_code == 404
    assert api.patch(f"/api/incidents/{UNKNOWN}/workspace", json={"held": True}).status_code == 404
    # A damaged one does not keep the incident from opening.
    (api.app.state.incident_store.root / incident["id"] / "workspace.json").write_text("{", encoding="utf-8")
    assert api.get(url).json() is None and api.patch(url, json={"held": True}).json()["names"] == {}


def test_names_stay_with_the_person_when_everyone_is_looked_for_again(api: TestClient, incident: dict) -> None:  # noqa: F811
    base = f"/api/incidents/{incident['id']}"
    api.post(f"{base}/detection")
    api.patch(f"{base}/workspace", json={"names": {"det_001": "Müller", "man_001": "Neuer", "team0": "Bayern"},
                                         "referees": ["det_008"]})
    api.detector.shift, api.detector.prefix = 3.0, "new"
    warnings = api.post(f"{base}/detection").json()["result"]["warnings"]
    saved = api.get(f"{base}/workspace").json()
    assert saved["names"] == {"new_001": "Müller", "man_001": "Neuer", "team0": "Bayern"}
    assert saved["referees"] == ["new_008"] and not [w for w in warnings if "name" in w]
    # Nobody is near where they were: the name is not given to someone else.
    api.detector.shift, api.detector.prefix = 25.0, "far"
    warnings = api.post(f"{base}/detection").json()["result"]["warnings"]
    assert api.get(f"{base}/workspace").json()["names"] == {"man_001": "Neuer", "team0": "Bayern"}
    assert "1 name you gave could not be matched to anyone found now and was dropped." in warnings


def test_a_name_puts_nothing_out_of_date(api: TestClient, incident: dict) -> None:  # noqa: F811
    from backend.api.answers import inputs_version

    store = api.app.state.incident_store
    before = inputs_version(store, incident["id"], "auto", "image")
    api.patch(f"/api/incidents/{incident['id']}/workspace", json={"names": {"det_001": "Müller"}})
    assert inputs_version(store, incident["id"], "auto", "image") == before


# --- earlier answers ------------------------------------------------------------------


def test_an_answer_can_be_set_beside_the_one_before_a_correction(api: TestClient, incident: dict) -> None:  # noqa: F811
    url, base = _calibrated_and_detected(api, incident), f"/api/incidents/{incident['id']}"
    assert api.post(f"{base}/teams").status_code == 200
    # Without bodies the answer is on its way to another, unless the user goes on without them.
    assert api.get(f"{url}/analysis").json()["result"]["line"] is not None
    assert api.get(f"{base}/offside/history").json() == []
    api.patch(f"{base}/workspace", json={"skipped_bodies": True})
    only, = api.get(f"{base}/offside/history").json()
    assert only["approach"] is None and only["current"] and only["changes"] == []

    assert _ended(api, api.post(f"{url}/reconstruction"))["state"] == "done"
    api.get(f"{base}/scene")
    line = api.get(f"{base}/offside").json()["result"]["line"]
    api.put(f"{base}/offside/boundary", json={"x_m": round(line["world_x_m"] + 1, 2)})
    api.get(f"{base}/scene")  # as the app asks
    moved, rebuilt, first = api.get(f"{base}/offside/history").json()
    assert (moved["current"], rebuilt["current"]) == (True, False) and first["number"] == only["number"]
    assert "The bodies were rebuilt." in rebuilt["changes"] and rebuilt["approach"] == "hybrid"
    assert len(moved["changes"]) == 1 and moved["changes"][0].startswith("The boundary is at x")
    assert abs(moved["line_goal_distance_m"] - rebuilt["line_goal_distance_m"]) == pytest.approx(1, abs=0.02)
    # The one before is there in full.
    full = api.get(f"{base}/offside/history/{rebuilt['number']}").json()
    assert full["result"]["line"] == line and full["corrections"] == []
    assert api.get(f"{base}/offside/history/99999").status_code == 404
    # Other ways to ask, and asking again, are not other answers.
    api.get(f"{base}/offside?approach=none")
    assert len(api.get(f"{base}/offside/history").json()) == 3
    assert api.get(f"/api/incidents/{UNKNOWN}/offside/history").status_code == 404


# --- jobs -----------------------------------------------------------------------------


def test_the_jobs_of_a_project_are_known_after_a_restart(api: TestClient, incident: dict) -> None:  # noqa: F811
    url, state = _calibrated_and_detected(api, incident), api.app.state
    state.jobs.close()
    state.jobs = JobManager(history=JobHistory(state.job_history.database))
    detection, calibration = api.get(url).json()["jobs"]
    assert (detection["kind"], calibration["kind"]) == ("detection", "calibration")
    stage, = detection["stages"]
    assert stage["label"] == "Finding everyone and the ball" and stage["id"] == "people" and stage["finished_at"]
    assert api.get(f"/api/jobs/{detection['id']}").json() == detection
    listed = api.get(f"/api/jobs?incident_id={incident['id']}").json()
    assert listed == [detection, calibration] and api.get("/api/jobs?active=true").json() == []
    assert [j["id"] for j in api.get("/api/jobs?limit=1").json()] == [detection["id"]]


# --- one file -------------------------------------------------------------------------


def _export(api: TestClient, url: str, video: bool = False) -> bytes:  # noqa: F811
    response = api.get(f"{url}/export", params={"video": video})
    assert response.status_code == 200, response.text
    return response.content


def _import(api: TestClient, data: bytes):  # noqa: F811
    return api.post("/api/projects/import", files={"file": ("x.offside.zip", data)})


def _elsewhere(api: TestClient, tmp_path: Path) -> Path:  # noqa: F811
    """Another computer: nothing of this one is there."""
    from backend.api.answer_history import AnswerHistory
    from backend.api.answers import AnalysisStore
    from backend.api.project_store import ProjectStore
    from backend.api.video_store import VideoStore

    state, there = api.app.state, tmp_path / "there"
    state.jobs.close()
    state.video_registry.close()
    (there / "media").mkdir(parents=True)
    state.media_roots = [(there / "media").resolve()]
    state.incident_store, state.video_store = IncidentStore(there / "incidents"), VideoStore(there / "videos")
    state.projects = ProjectStore(there / "projects")
    state.analyses, state.answer_history = AnalysisStore(state.projects.database), AnswerHistory(state.projects.database)
    state.job_history = JobHistory(state.projects.database)
    state.jobs, state.video_registry = JobManager(history=state.job_history), VideoRegistry()
    return there


def _everything(api: TestClient, incident_id: str) -> dict:  # noqa: F811
    """What a person sees of an incident, whatever its ID."""
    base = f"/api/incidents/{incident_id}"
    out = {part: api.get(f"{base}/{part}").json() for part in (
        "calibration", "detection", "selection", "workspace", "offside", "bodies?approach=hybrid", "scene", "pipeline")}
    out["history"] = [{k: v for k, v in a.items() if k != "number"} for a in api.get(f"{base}/offside/history").json()]
    return json.loads(json.dumps(out).replace(incident_id, "the incident"))


def test_a_project_opens_elsewhere_as_it_was(api: TestClient, incident: dict, tmp_path: Path) -> None:  # noqa: F811
    url, base = _reconstructed(api, incident), f"/api/incidents/{incident['id']}"
    api.patch(f"{base}/workspace", json={"names": {"det_001": "Müller"}, "confirmed": 5})
    api.get(f"{base}/offside")
    api.put(f"{base}/selection/attack/direction", json={"direction": "right"})
    project, before = api.get(url).json(), _everything(api, incident["id"])
    assert len(before["history"]) == 2
    video = (api.media_root / "clip.mkv").read_bytes()
    response = api.get(f"{url}/export?video=true")
    name = unquote(response.headers["content-disposition"].split("''")[1])
    assert name == f"{project['name']}.offside.zip"
    with zipfile.ZipFile(io.BytesIO(response.content)) as archive:
        assert archive.testzip() is None and archive.read("video/clip.mkv") == video

    there = _elsewhere(api, tmp_path)
    assert api.get("/api/projects").json() == []
    response = _import(api, response.content)
    assert response.status_code == 201, response.text
    made = response.json()
    assert made == {"project_id": project["id"], "incident_id": incident["id"], "name": project["name"],
                    "copy_of_one_here": False, "video_found": True, "left_out": []}
    assert _everything(api, incident["id"]) == before
    now = _until(lambda: api.get(url).json(), lambda p: p["video"]["status"] == "ready")
    assert {**now, "updated_at": 0, "video": 0} == {**project, "updated_at": 0, "video": 0, "jobs": now["jobs"]}
    assert [(j["kind"], j["stages"]) for j in now["jobs"]] == [(j["kind"], j["stages"]) for j in project["jobs"]]
    stored, = (there / "media").rglob("*.mkv")
    assert stored.read_bytes() == video
    assert api.post(f"{base}/open").status_code == 200  # the incident finds it there too
    assert not list((there / "incidents").glob(".staging*"))
    # What is made next is told from the last answer it came with.
    api.put(f"{base}/offside/boundary", json={"x_m": 90})
    newest = api.get(f"{base}/offside/history").json()[0]
    assert len(newest["changes"]) == 1 and newest["changes"][0].startswith("The boundary is at x 90")


def test_a_project_that_is_here_comes_in_beside_it(api: TestClient, incident: dict) -> None:  # noqa: F811
    url = _reconstructed(api, incident)
    before, data = _everything(api, incident["id"]), _export(api, url, video=True)
    made = _import(api, data).json()
    assert made["copy_of_one_here"] and made["name"].endswith("(copy)") and made["video_found"]
    assert made["project_id"] not in url and made["incident_id"] != incident["id"]
    assert _everything(api, incident["id"]) == before == _everything(api, made["incident_id"])
    assert len(api.get("/api/projects").json()) == 2
    # The video is here: there is no second one.
    assert len(list(api.media_root.rglob("*.mkv"))) == 1
    # One in the trash can still be put back after its file has come in.
    api.delete(url)
    third = _import(api, data).json()
    assert third["incident_id"] not in (incident["id"], made["incident_id"])
    entry, = dev_files.list_trash(api.app.state.incident_store)
    dev_files.restore(api.app.state.incident_store, entry.id)
    assert _everything(api, incident["id"]) == before


def test_without_its_video_it_is_found_once_it_is_there(api: TestClient, incident: dict, tmp_path: Path) -> None:  # noqa: F811
    url, base = _calibrated_and_detected(api, incident), f"/api/incidents/{incident['id']}"
    data, clip = _export(api, url), api.media_root / "clip.mkv"
    with zipfile.ZipFile(io.BytesIO(data)) as archive:
        assert not [n for n in archive.namelist() if n.startswith("video/")]
    there = _elsewhere(api, tmp_path)
    made = _import(api, data).json()
    assert not made["video_found"]
    assert api.get(url).json()["video"]["status"] == "failed" and api.post(f"{base}/open").status_code in (403, 409)
    assert api.get(f"{base}/frame").status_code == 200  # the chosen frame does not need it
    assert api.get(f"{url}/export?video=true").status_code == 409
    # Under another name, in a folder of its own.
    (there / "media" / "games").mkdir()
    shutil.copy(clip, there / "media" / "games" / "final.mkv")
    (there / "media" / "clip.mkv").write_bytes(b"another one of that name")
    assert api.post(f"{base}/open").status_code == 200
    project = _until(lambda: api.get(url).json(), lambda p: p["video"]["status"] != "probing")
    assert project["video"]["status"] == "ready"
    assert api.get(base).json()["video"]["source_path"].endswith("final.mkv")


def test_an_empty_project_can_be_kept_too(api: TestClient) -> None:  # noqa: F811
    project = api.post("/api/projects", json={"name": 'a/b: "c"?'}).json()
    url = f"/api/projects/{project['id']}"
    response = api.get(f"{url}/export")
    assert unquote(response.headers["content-disposition"]).endswith("''a_b_ _c__.offside.zip")
    made = _import(api, response.content).json()
    assert made["incident_id"] is None and made["name"] == 'a/b: "c"? (copy)'
    assert api.get("/api/projects/prj_" + "0" * 32 + "/export").status_code == 404
    assert api.get(f"{url}/export?video=true").status_code == 409


def _changed(data: bytes, change) -> bytes:
    """The same zip, with what ``change`` makes of its files."""
    with zipfile.ZipFile(io.BytesIO(data)) as archive:
        files = {n: archive.read(n) for n in archive.namelist()}
    change(files)
    out = io.BytesIO()
    with zipfile.ZipFile(out, "w") as archive:
        for name, content in files.items():
            archive.writestr(name, content)
    return out.getvalue()


def test_what_is_not_a_project_changes_nothing(api: TestClient, incident: dict, tmp_path: Path, monkeypatch) -> None:  # noqa: F811
    good = _export(api, _reconstructed(api, incident), video=True)
    there = _elsewhere(api, tmp_path)

    def manifest(**changes):
        def change(files):
            files["project.json"] = json.dumps({**json.loads(files["project.json"]), **changes}).encode()
        return change

    def project(**changes):
        def change(files):
            data = json.loads(files["project.json"])
            files["project.json"] = json.dumps({**data, "project": {**data["project"], **changes}}).encode()
        return change

    def put(name: str, content: bytes):
        return lambda files: files.update({name: content})

    other = json.dumps({"incident_id": UNKNOWN, "updated_at": "2026-12-01T00:00:00Z"}).encode()
    cases = {
        "no zip": (b"hello", "not a project"),
        "cut off": (good[:len(good) // 2], "not a project"),
        "another zip": (_changed(good, lambda f: f.pop("project.json")), "not a project"),
        "another format": (_changed(good, manifest(format="x")), "not a project"),
        "later": (_changed(good, manifest(version=99)), "later version"),
        "an odd id": (_changed(good, project(incident_id="../../evil")), "damaged"),
        "a bad record": (_changed(good, put("incident/detections.json", b"{}")), "detections.json"),
        "another incident's": (_changed(good, put("incident/workspace.json", other)), "workspace.json"),
        "no frame": (_changed(good, lambda f: f.pop("incident/frame.png")), "frame.png"),
        "a bad frame": (_changed(good, put("incident/frame.png", b"\x89PNG\r\n\x1a\nnope")), "frame.png"),
        "bad meshes": (_changed(good, put("incident/bodies_hybrid.glb", b"MZ")), "bodies_hybrid.glb"),
        "another video": (_changed(good, put("video/clip.mkv", b"another")), "video/clip.mkv"),
    }
    for case, (data, said) in cases.items():
        response = _import(api, data)
        assert response.status_code == 422 and said in response.json()["detail"], (case, response.text)
        assert [p for p in there.rglob("*") if p.is_file() and p.suffix not in (".db", ".db-wal", ".db-shm")] == [], case
        assert api.get("/api/projects").json() == [], case
    # Too large, whatever it is.
    with monkeypatch.context() as m:
        m.setattr(project_archive, "LARGEST", 100)
        assert _import(api, good).status_code == 422
    # When saving fails at the very end, what was put in place is taken away again.
    with monkeypatch.context() as m:
        m.setattr(api.app.state.projects, "save", lambda record: (_ for _ in ()).throw(OSError("the disk is full")))
        response = _import(api, good)
        assert response.status_code == 500 and "disk is full" in response.json()["detail"]
    assert api.get("/api/incidents").json() == [] and not list(there.rglob("*.mkv"))

    # Files it does not know are left out, wherever they say they belong.
    def strange(files):
        files.update({"incident/later.json": b"{}", "incident/../../evil.json": b"{}", "../evil.json": b"{}"})

    response = _import(api, _changed(good, strange))
    assert response.status_code == 201 and response.json()["left_out"] == ["../../evil.json", "later.json"]
    assert not list(tmp_path.rglob("evil.json")) and not list(there.rglob("later.json"))


def test_what_is_deleted_for_good_takes_its_history_along(api: TestClient, incident: dict) -> None:  # noqa: F811
    from backend.api.dev_tools import delete_for_good

    url, state = _reconstructed(api, incident), api.app.state
    api.get(f"{url}/analysis")
    api.delete(url)
    entry, = dev_files.list_trash(state.incident_store)
    # In the trash it can still be put back, with its history.
    assert state.answer_history.list(incident["id"]) and state.job_history.list(incident["id"])

    class Asked:
        app = api.app

    delete_for_good(entry.id, Asked())
    assert not state.answer_history.list(incident["id"]) and not state.job_history.list(incident["id"])

"""Project API: from a video to an offside margin through jobs, over the
teams test's synthetic video with stand-in models."""

from __future__ import annotations

import threading
import time
from pathlib import Path
from types import SimpleNamespace

import cv2
import pytest
from fastapi.testclient import TestClient

from backend.api import projects as projects_api
from backend.api.bodies import BodyService
from backend.api.detection_service import DetectionService
from backend.api.jobs import JobError
from backend.api.pose_landmarks import LandmarkService
from backend.api.project_models import TrackingOptions
from backend.api.project_store import ProjectStore
from backend.api.stage_cache import StageCache
from tests.integration.test_bodies_api import PosableBox
from tests.integration.test_ground_positions_api import _points, poses  # noqa: F401  (fixture)
from tests.integration.test_pose_landmarks_api import UprightSkeleton
from tests.integration.test_teams_api import FFMPEG, _incident, client  # noqa: F401  (fixture)

needs_ffmpeg = pytest.mark.skipif(FFMPEG is None, reason="ffmpeg is not on PATH")
NOBODY = "prj_" + "0" * 32


@pytest.fixture
def api(client: TestClient, poses, tmp_path: Path):  # noqa: F811
    client.app.state.projects = ProjectStore(tmp_path / "projects")
    client.app.state.bodies = BodyService(factory=PosableBox)
    client.app.state.pose_landmarks = LandmarkService(factory=UprightSkeleton)
    return client


@pytest.fixture
def incident(api: TestClient) -> dict:
    return _incident(api)[0]


def _until(read, ready, seconds: float = 30):
    deadline = time.monotonic() + seconds
    while not ready(value := read()):
        assert time.monotonic() < deadline, value
        time.sleep(0.02)
    return value


def _ended(api: TestClient, response) -> dict:
    assert response.status_code == 202, response.text
    url = f"/api/jobs/{response.json()['id']}"
    return _until(lambda: api.get(url).json(), lambda j: j["state"] not in ("queued", "running"))


def _project_of(api: TestClient, incident: dict) -> str:
    response = api.post("/api/projects", json={"incident_id": incident["id"]})
    assert response.status_code == 201, response.text
    return f"/api/projects/{response.json()['id']}"


def _calibrated_and_detected(api: TestClient, incident: dict) -> str:
    url = _project_of(api, incident)
    for job in (api.post(f"{url}/calibration", json={"points": _points()}), api.post(f"{url}/detection")):
        assert _ended(api, job)["state"] == "done"
    return url


def _stages(project: dict) -> dict[str, str]:
    return {s["id"]: s["state"] for s in project["stages"]}


@needs_ffmpeg
def test_from_a_video_to_a_margin(api: TestClient, incident: dict) -> None:
    clip = api.media_root / "clip.mkv"
    response = api.post("/api/projects", json={"name": "Final"})
    assert response.status_code == 201
    project = response.json()
    assert project["name"] == "Final" and project["video"] is None and project["moment"] is None
    url = f"/api/projects/{project['id']}"

    response = api.post(f"{url}/video", data={"path": str(clip)})
    assert response.status_code == 202, response.text
    _until(lambda: api.get(url).json(), lambda p: p["video"]["status"] == "ready")
    frames = api.get(f"{url}/frames").json()
    assert frames["frame_count"] == len(frames["pts"]) == 12 and frames["moment_pts"] is None
    assert api.get(frames["image_url"].replace("{pts}", str(frames["pts"][3]))).headers["content-type"] == "image/jpeg"

    project = api.put(f"{url}/moment", json={"pts": frames["pts"][6]}).json()
    moment = project["moment"]
    assert moment["frame_index"] == 6 and moment["incident_id"] != incident["id"]
    assert _stages(project)["people"] == "missing"
    # The same frame again changes nothing.
    assert api.put(f"{url}/moment", json={"pts": frames["pts"][6]}).json()["moment"] == moment

    job = _ended(api, api.post(f"{url}/calibration", json={"points": _points()}))
    assert (job["state"], job["kind"], job["error"]) == ("done", "calibration", None)
    assert api.get(job["result_url"]).json()["method"] == "manual_correspondences"
    job = _ended(api, api.post(f"{url}/detection"))
    assert job["state"] == "done" and len(api.get(job["result_url"]).json()["result"]["detections"]) == 9

    # Everything the bodies rest on is made on the way.
    job = _ended(api, api.post(f"{url}/reconstruction"))
    assert (job["state"], job["done"], job["total"], job["error"]) == ("done", 4, 4, None)
    assert api.get(job["result_url"]).json()["state"] == "current"
    project = api.get(url).json()
    assert {s: _stages(project)[s] for s in ("pitch", "people", "teams", "feet", "landmarks")} == {
        s: "done" for s in ("pitch", "people", "teams", "feet", "landmarks")}
    assert [j["kind"] for j in project["jobs"]] == ["reconstruction", "detection", "calibration"]
    # Asked for again, only the bodies are made again.
    assert _ended(api, api.post(f"{url}/reconstruction", json={"people": "roles"}))["total"] == 1

    answer = api.get(f"{url}/analysis")
    assert answer.status_code == 200, answer.text
    own = api.get(f"/api/incidents/{moment['incident_id']}/offside").json()
    assert answer.json()["result"] == own["result"] and own["result"]["line"] is not None
    scene = api.get(f"{url}/scene").json()
    assert scene["state"] == "ready" and scene["scene"]["bodies"]["approach"] == "hybrid"
    assert scene["scene"]["offside"]["result"] == own["result"]


@needs_ffmpeg
def test_a_request_does_not_wait_for_the_model(api: TestClient, incident: dict) -> None:
    url = _project_of(api, incident)
    started, go, plain = threading.Event(), threading.Event(), api.detector

    class Slow:
        def detect(self, image_rgb, pitch=None):
            started.set()
            assert go.wait(30)
            return plain.detect(image_rgb, pitch)

    api.app.state.detection = DetectionService(Slow, roles=lambda: True)
    try:
        response = api.post(f"{url}/detection")
        assert response.status_code == 202 and started.wait(10)
        job = api.get(f"/api/jobs/{response.json()['id']}").json()
        assert job["state"] == "running" and job["stage"] == "Finding everyone and the ball" and job["total"] == 1
        # Everything else still answers, and asking again does not start another.
        assert api.get("/health").status_code == 200
        assert api.get(url).json()["jobs"][0]["state"] == "running"
        assert api.post(f"{url}/detection").json()["id"] == job["id"]
        # Another job waits its turn; the moment stays while something is made for it.
        queued = api.post(f"{url}/calibration", json={"points": _points()})
        assert api.get(f"/api/jobs/{queued.json()['id']}").json()["state"] == "queued"
        assert api.post(f"{url}/calibration", json={"points": _points()[:5]}).status_code == 409
        pts = api.get(f"{url}/frames").json()["pts"]
        assert api.put(f"{url}/moment", json={"pts": pts[2]}).status_code == 409
    finally:
        go.set()
    assert _ended(api, response)["state"] == "done" and _ended(api, queued)["state"] == "done"


@needs_ffmpeg
def test_a_job_that_cannot_be_done_says_why(api: TestClient, incident: dict) -> None:
    url = _project_of(api, incident)

    def missing():
        raise RuntimeError("no weights")

    api.app.state.detection = DetectionService(missing, roles=lambda: True)
    job = _ended(api, api.post(f"{url}/detection"))
    assert job["state"] == "failed" and "no weights" in job["error"]
    # The points do not make a pitch: found out while fitting.
    job = _ended(api, api.post(f"{url}/calibration", json={"points": _points()[:2]}))
    assert job["state"] == "failed" and job["error"]
    assert api.get(f"/api/incidents/{incident['id']}/calibration").status_code == 404


@needs_ffmpeg
def test_bodies_are_made_without_what_only_helps_them(api: TestClient, incident: dict) -> None:
    url = _calibrated_and_detected(api, incident)

    def missing():
        raise RuntimeError("no weights")

    api.app.state.pose_landmarks = LandmarkService(factory=missing)
    job = _ended(api, api.post(f"{url}/reconstruction"))
    assert (job["state"], job["error"]) == ("done", None)
    # It is not passed over in silence: with them the bodies would be better.
    stages = {s["id"]: s for s in api.get(url).json()["stages"]}
    assert stages["landmarks"]["state"] == "missing" and stages["bodies"]["state"] == "improvable"
    assert "head, hands and feet" in stages["bodies"]["reason"]


@needs_ffmpeg
def test_a_preview_is_only_to_look_at_and_makes_way_for_the_bodies(api: TestClient, incident: dict) -> None:
    url, base = _calibrated_and_detected(api, incident), f"/api/incidents/{incident['id']}"
    job = _ended(api, api.post(f"{url}/preview"))
    assert (job["state"], job["kind"], job["error"], job["total"]) == ("done", "preview", None, 4)
    record = api.get(job["result_url"]).json()
    assert record["state"] == "current" and record["record"]["preview"]

    # It is drawn, and nothing takes it for the bodies: they are still to be made, and there is no verdict.
    scene = api.get(f"{url}/scene").json()["scene"]
    assert scene["bodies"]["preview"] and scene["bodies"]["count"] > 0
    assert _stages(api.get(url).json())["bodies"] == "missing"
    result = api.get(f"{url}/analysis").json()["result"]
    assert result["attackers"] and all(a["classification"] == "indeterminate" for a in result["attackers"])
    assert all("preview" in {d["code"] for d in a["doubts"]} for a in result["attackers"])
    assert api.get(f"{base}/offside/history").json() == []
    assert api.get(f"{base}/quality").json()["verdict"] == "insufficient"

    # Going on without bodies: it is removed, and everyone is measured where they stand.
    assert api.delete(f"{url}/preview").status_code == 200
    answer = api.get(f"{url}/analysis").json()
    assert answer["inputs"]["approach"] is None and answer["corrections"] == []
    assert "preview" not in {d["code"] for d in answer["result"]["doubts"]}
    assert _ended(api, api.post(f"{url}/preview"))["state"] == "done"

    assert _ended(api, api.post(f"{url}/reconstruction"))["state"] == "done"
    assert api.get(f"{base}/bodies?approach=appearance").json()["state"] == "none"
    assert api.get(f"{base}/bodies/appearance.glb").status_code == 404
    scene = api.get(f"{url}/scene").json()["scene"]
    assert scene["bodies"]["approach"] == "hybrid" and not scene["bodies"]["preview"]
    assert "preview" not in {d["code"] for d in scene["offside"]["result"]["doubts"]}
    # There are bodies now: a preview would only be worse.
    assert api.post(f"{url}/preview").status_code == 409


@needs_ffmpeg
def test_bodies_made_as_the_preview_was_take_its_place_too(api: TestClient, incident: dict) -> None:
    url, base = _calibrated_and_detected(api, incident), f"/api/incidents/{incident['id']}"
    assert _ended(api, api.post(f"{url}/preview"))["state"] == "done"
    assert _ended(api, api.post(f"{url}/reconstruction", json={"approach": "appearance"}))["state"] == "done"
    status = api.get(f"{base}/bodies?approach=appearance").json()
    assert status["state"] == "current" and not status["record"]["preview"]
    assert api.post(f"{base}/bodies?approach=hybrid&preview=true").status_code == 422


@needs_ffmpeg
def test_a_preview_that_is_not_wanted_any_more_does_not_come_after_all(api: TestClient, incident: dict) -> None:
    url = _calibrated_and_detected(api, incident)
    started, go = threading.Event(), threading.Event()

    class Slow(PosableBox):
        """Past the last place it can be stopped at."""

        def estimate(self, *args, **kwargs):
            started.set()
            assert go.wait(30)
            return super().estimate(*args, **kwargs)

    api.app.state.bodies = BodyService(factory=Slow)
    try:
        response = api.post(f"{url}/preview")
        assert started.wait(30)
        assert api.delete(f"{url}/preview").status_code == 200
    finally:
        go.set()
    _ended(api, response)
    assert api.get(f"/api/incidents/{incident['id']}/bodies?approach=appearance").json()["state"] == "none"


@needs_ffmpeg
def test_no_preview_where_it_would_not_be_quick(api: TestClient, incident: dict, monkeypatch) -> None:
    url = _calibrated_and_detected(api, incident)
    monkeypatch.setattr(BodyService, "quick", lambda self: False)
    assert api.post(f"{url}/preview").status_code == 409
    assert "bodies" not in {j["stage_id"] for j in api.get(url).json()["jobs"]}


@pytest.fixture
def held(api: TestClient, tmp_path: Path):
    """A body model that waits, and a cache for what it finds."""
    class Held(PosableBox):
        started, go = threading.Event(), threading.Event()

        def estimate(self, *args, **kwargs):
            self.started.set()
            assert self.go.wait(30)
            return super().estimate(*args, **kwargs)

    cache = StageCache(tmp_path / "bodies-cache")
    api.app.state.bodies = BodyService(factory=Held, cache=cache)
    yield Held
    Held.go.set()
    api.app.state.jobs.make_way(seconds=30)
    cache.close()


@needs_ffmpeg
def test_preparing_shows_nothing_and_the_bodies_are_still_to_be_made(api: TestClient, incident: dict, held) -> None:
    url, base = _calibrated_and_detected(api, incident), f"/api/incidents/{incident['id']}"
    held.go.set()
    job = _ended(api, api.post(f"{url}/preparation"))
    assert (job["state"], job["kind"], job["error"], job["total"]) == ("done", "preparation", None, 4)
    assert all(api.get(f"{base}/bodies?approach={a}").json()["state"] == "none" for a in ("hybrid", "appearance", "geometric"))
    assert api.get(f"{url}/scene").json()["scene"]["bodies"] is None
    assert _stages(api.get(url).json())["bodies"] == "missing"

    # What they rest on was made with it.
    job = _ended(api, api.post(f"{url}/reconstruction"))
    assert (job["state"], job["total"]) == ("done", 1)
    assert api.get(f"{base}/bodies?approach=hybrid").json()["state"] == "current"
    assert api.post(f"{url}/preparation").status_code == 409


@needs_ffmpeg
def test_preparing_makes_way_for_what_is_asked_for(api: TestClient, incident: dict, held) -> None:
    url = _calibrated_and_detected(api, incident)
    ahead = api.post(f"{url}/preparation")
    assert held.started.wait(30)
    detection = api.post(f"{url}/detection")
    assert api.get(f"/api/jobs/{ahead.json()['id']}").json()["cancelling"]
    held.go.set()
    assert _ended(api, ahead)["state"] == "cancelled" and _ended(api, detection)["state"] == "done"

    # The bodies themselves wait for it instead: it is their own work.
    held.started.clear()
    held.go.clear()
    ahead = api.post(f"{url}/preparation")
    assert held.started.wait(30)
    bodies = api.post(f"{url}/reconstruction")
    assert not api.get(f"/api/jobs/{ahead.json()['id']}").json()["cancelling"]
    held.go.set()
    assert _ended(api, ahead)["state"] == "done" and _ended(api, bodies)["state"] == "done"


@needs_ffmpeg
def test_a_project_can_be_deleted_while_it_is_prepared(api: TestClient, incident: dict, held) -> None:
    url = _calibrated_and_detected(api, incident)
    ahead = api.post(f"{url}/preparation")
    assert held.started.wait(30)
    threading.Timer(0.2, held.go.set).start()
    assert api.delete(url).status_code == 200
    assert api.get(f"/api/jobs/{ahead.json()['id']}").json()["state"] == "cancelled"


@needs_ffmpeg
def test_nothing_is_prepared_where_it_would_be_lost_or_slow(api: TestClient, incident: dict, held, monkeypatch) -> None:
    url = _calibrated_and_detected(api, incident)
    with monkeypatch.context() as m:
        m.setattr(BodyService, "quick", lambda self: False)
        assert api.post(f"{url}/preparation").status_code == 409
    api.app.state.bodies = BodyService(factory=PosableBox)
    assert api.post(f"{url}/preparation").status_code == 409


@needs_ffmpeg
def test_preparing_goes_on_beside_the_ball_and_nothing_else_that_is_followed(api: TestClient, incident: dict, held) -> None:
    url = _calibrated_and_detected(api, incident)
    jobs, go = api.app.state.jobs, threading.Event()

    def following(parts):
        return jobs.start("tracking", "p", incident["id"], lambda _: [("Following", lambda: go.wait(30))], "", TrackingOptions(parts=parts))

    try:
        followed = following(["tracks"])
        assert api.post(f"{url}/preparation").status_code == 409
        go.set()
        _until(lambda: jobs.get(followed.id), lambda j: not j.active)
        go.clear()
        following(["ball"])
        ahead = api.post(f"{url}/preparation")
        assert ahead.status_code == 202 and held.started.wait(30)
        # Asked for the ball again: still beside it. The players: not.
        assert api.post(f"{url}/tracking", json={"parts": ["ball"]}).status_code == 202
        assert not jobs.get(ahead.json()["id"]).cancelling
        assert api.post(f"{url}/tracking", json={"parts": ["tracks"]}).status_code == 202
        assert jobs.get(ahead.json()["id"]).cancelling
    finally:
        go.set()
        held.go.set()
    assert _ended(api, ahead)["state"] == "cancelled"


def test_the_ball_is_followed_again_alone_when_it_failed_beside_the_bodies(monkeypatch) -> None:
    tries, ahead = [], [True, False]

    def once(request, control, name, incident_id, start):
        tries.append(name)
        if len(tries) != 2:
            raise JobError("out of memory")

    jobs = SimpleNamespace(make_way=lambda seconds: ahead.pop(0))
    request = SimpleNamespace(app=SimpleNamespace(state=SimpleNamespace(jobs=jobs)))
    monkeypatch.setattr(projects_api, "_follow_once", once)
    projects_api._follow(request, None, "ball_tracking", "inc", None)
    assert tries == ["ball_tracking"] * 2
    # With nothing beside it, trying again would not help; nor is it the reason for the others.
    for name in ("ball_tracking", "player_tracking"):
        with pytest.raises(JobError):
            projects_api._follow(request, None, name, "inc", None)
    assert len(tries) == 4


@needs_ffmpeg
def test_steps_out_of_order_say_what_comes_first(api: TestClient, incident: dict) -> None:
    empty = f"/api/projects/{api.post('/api/projects', json={}).json()['id']}"
    for method, step, body in (("get", "frames", None), ("put", "moment", {"pts": 0})):
        response = api.request(method, f"{empty}/{step}", json=body)
        assert response.status_code == 409 and "video" in response.json()["detail"]
    for method, step, body in (("post", "calibration", {"points": []}), ("post", "detection", None),
                               ("post", "tracking", None), ("post", "reconstruction", None), ("get", "analysis", None),
                               ("get", "scene", None)):
        response = api.request(method, f"{empty}/{step}", json=body)
        assert response.status_code == 409 and "Choose the frame" in response.json()["detail"], step

    url = _project_of(api, incident)
    assert "Detect" in api.post(f"{url}/reconstruction").json()["detail"]
    assert _ended(api, api.post(f"{url}/detection"))["state"] == "done"
    for method, step in (("post", "reconstruction"), ("get", "analysis")):
        response = api.request(method, f"{url}/{step}")
        assert response.status_code == 409 and "Calibrate" in response.json()["detail"]
    # What is wrong with the request itself is said at once, not by a job.
    outside = [{"landmark_id": "left_penalty_spot", "u": 9999, "v": 10}]
    assert api.post(f"{url}/calibration", json={"points": outside}).status_code == 422
    assert api.post(f"{url}/reconstruction", json={"approach": "magic"}).status_code == 422
    assert api.post(f"{url}/reconstruction", json={"frames": 99}).status_code == 422


def test_unknown_ids(api: TestClient) -> None:
    for bad in (NOBODY, "..", "nope"):
        assert api.get(f"/api/projects/{bad}").status_code == 404
    for method, step in (("get", "frames"), ("post", "video"), ("post", "detection"), ("post", "tracking"),
                         ("post", "reconstruction"), ("get", "analysis"), ("get", "scene")):
        assert api.request(method, f"/api/projects/{NOBODY}/{step}").status_code == 404, step
    assert api.post("/api/projects", json={"incident_id": "inc_" + "0" * 32}).status_code == 404
    response = api.get("/api/jobs/job_nope")
    assert response.status_code == 404 and "Unknown job" in response.json()["detail"]
    assert api.post("/api/jobs/job_nope/cancel").status_code == 404
    assert api.delete(f"/api/projects/{NOBODY}").status_code == 404


@needs_ffmpeg
def test_an_incident_has_one_project(api: TestClient, incident: dict) -> None:
    url = _project_of(api, incident)
    project = api.get(url).json()
    assert project["name"].startswith("clip.mkv, 0.") and project["moment"]["incident_id"] == incident["id"]
    again = api.post("/api/projects", json={"incident_id": incident["id"]})
    assert again.status_code == 200 and again.json()["id"] == project["id"]
    # Removed since: the project is still there, without its moment.
    (api.app.state.incident_store.root / incident["id"] / "incident.json").unlink()
    project = api.get(url).json()
    assert project["moment"] is None and project["stages"] == [] and project["video"]["status"] == "ready"


@needs_ffmpeg
def test_uploads_are_kept_under_their_name_once(api: TestClient, incident: dict) -> None:
    clip = (api.media_root / "clip.mkv").read_bytes()
    project = api.post("/api/projects", json={}).json()
    url, folder = f"/api/projects/{project['id']}", api.media_root / "uploads" / project["id"]

    def upload(name: str, data: bytes = clip):
        return api.post(f"{url}/video", files={"file": (name, data)})

    response = upload("C:\\games\\Bayern: München?.mkv")
    assert response.status_code == 202, response.text
    assert response.json()["video"]["file_name"] in ("Bayern_ München_.mkv", "clip.mkv")  # the same content, open already
    assert [p.name for p in folder.iterdir()] == ["Bayern_ München_.mkv"]
    assert upload("Bayern_ München_.mkv").status_code == 202 and len(list(folder.iterdir())) == 1
    assert upload("Bayern_ München_.mkv", clip + b"x").status_code == 202
    assert sorted(p.name for p in folder.iterdir()) == ["Bayern_ München_ (2).mkv", "Bayern_ München_.mkv"]

    for name in ("notes.txt", "..", "../../evil.exe"):
        response = upload(name)
        assert response.status_code == 400 and "not a video" in response.json()["detail"], name
    assert api.post(f"{url}/video").status_code == 422
    assert api.post(f"{url}/video", data={"path": "x"}, files={"file": ("a.mkv", clip)}).status_code == 422
    outside = api.media_root.parent / "outside.mkv"
    outside.write_bytes(clip)
    assert api.post(f"{url}/video", data={"path": str(outside)}).status_code == 403
    assert len(list(folder.iterdir())) == 2


@needs_ffmpeg
def test_the_video_stays_the_one_the_moment_is_from(api: TestClient, incident: dict) -> None:
    from backend.api.video_registry import VideoRegistry

    url = _project_of(api, incident)
    clip = api.media_root / "clip.mkv"
    response = api.post(f"{url}/video", files={"file": ("other.mkv", clip.read_bytes() + b"x")})
    assert response.status_code == 409 and "another video" in response.json()["detail"]
    assert not list((api.media_root / "uploads").rglob("*.*"))  # nothing is left of it

    # After a restart nothing is open: the project opens its video again.
    api.app.state.video_registry.close()
    api.app.state.video_registry = VideoRegistry()
    _until(lambda: api.get(url).json(), lambda p: p["video"]["status"] == "ready")
    # Another video put in its place, or none, is said, and the project still opens.
    for change, said in ((lambda: clip.write_bytes(clip.read_bytes() + b"x"), "no longer the video"),
                         (clip.unlink, "File not found")):
        api.app.state.video_registry.close()
        api.app.state.video_registry = VideoRegistry()
        change()
        project = api.get(url).json()
        assert project["video"]["status"] == "failed" and said in project["video"]["error"]
        assert project["moment"]["incident_id"] == incident["id"]
        response = api.get(f"{url}/frames")
        assert response.status_code == 409 and said in response.json()["detail"]


@needs_ffmpeg
def test_another_moment_starts_afresh(api: TestClient, incident: dict) -> None:
    url = _calibrated_and_detected(api, incident)
    pts = api.get(f"{url}/frames").json()["pts"]
    project = api.put(f"{url}/moment", json={"pts": pts[2]}).json()
    assert project["moment"]["frame_index"] == 2 and _stages(project)["pitch"] == "missing" and project["jobs"] == []
    assert api.get(f"/api/incidents/{incident['id']}/detection").status_code == 200  # the one before is kept
    assert api.put(f"{url}/moment", json={"pts": 123456789}).status_code == 404


@needs_ffmpeg
def test_the_developer_tools_know_of_the_jobs(api: TestClient, incident: dict) -> None:
    from backend.api.dev_tools import _jobs

    _calibrated_and_detected(api, incident)
    assert {(j.kind, j.id, j.state) for j in _jobs(api.app)} == {
        ("calibration", incident["id"], "done"), ("detection", incident["id"], "done")}


@needs_ffmpeg
def test_projects_are_listed_the_newest_first(api: TestClient, incident: dict) -> None:
    assert api.get("/api/projects").json() == []
    first = api.get(_project_of(api, incident)).json()
    second = api.post("/api/projects", json={"name": "Empty"}).json()
    folder = api.app.state.projects.root / ("prj_" + "f" * 32)
    folder.mkdir()
    (folder / "project.json").write_text("{ damaged", encoding="utf-8")
    listed = api.get("/api/projects").json()
    assert [p["id"] for p in listed] == [second["id"], first["id"]]
    assert listed[0]["moment"] is None and listed[0]["video_file_name"] is None
    assert listed[1] == {**{k: first[k] for k in ("id", "name", "created_at", "updated_at", "moment")},
                         "video_file_name": "clip.mkv", "named": False}


@needs_ffmpeg
def test_a_deleted_project_can_be_put_back(api: TestClient, incident: dict) -> None:
    from backend.api import dev_files

    url = _calibrated_and_detected(api, incident)
    store = api.app.state.incident_store
    response = api.delete(url)
    assert response.status_code == 200 and response.json()["incident_id"] == incident["id"]
    assert api.get(url).status_code == 404 and api.get("/api/projects").json() == []
    assert api.get(f"/api/incidents/{incident['id']}").status_code == 404
    assert (api.media_root / "clip.mkv").is_file()

    entry, = dev_files.list_trash(store)
    assert entry.kind == "incident" and entry.incident_id == incident["id"]
    dev_files.restore(store, entry.id)
    project = api.get(_project_of(api, incident)).json()
    assert _stages(project)["people"] == "done" and project["moment"]["incident_id"] == incident["id"]
    # An empty one is just gone.
    empty = api.post("/api/projects", json={}).json()["id"]
    assert api.delete(f"/api/projects/{empty}").json() is None  # there is nothing to put back
    assert not (api.app.state.projects.root / empty).exists() and len(dev_files.list_trash(store)) == 0


@needs_ffmpeg
def test_a_rebuild_says_how_far_it_is_and_stops_inside_the_body_model(api: TestClient, incident: dict) -> None:
    url = _calibrated_and_detected(api, incident)
    half, go, passes = threading.Event(), threading.Event(), []

    class Slow(PosableBox):
        def estimate(self, image_rgb, intrinsics, requests, settings, progress=None):
            for n in range(1, 5):
                progress(n, 4)
                passes.append(n)
                if n == 2:
                    half.set()
                    assert go.wait(30)
            return super().estimate(image_rgb, intrinsics, requests, settings)

    api.app.state.bodies = BodyService(factory=Slow)
    try:
        response = api.post(f"{url}/reconstruction")
        assert half.wait(30)
        job = api.get(f"/api/jobs/{response.json()['id']}").json()
        assert (job["stage_id"], job["stage"], job["done"]) == ("bodies", "Rebuilding everyone in 3D", 3)
        assert job["progress"] == {"done": 2, "total": 4, "part": "bodies", "share": pytest.approx(0.175)}
        assert job["first_progress"]["done"] == 1 and job["first_progress_at"] >= job["stage_started_at"]
        assert api.post(f"/api/jobs/{job['id']}/cancel").json()["cancelling"]
    finally:
        go.set()
    job = _ended(api, response)
    assert job["state"] == "cancelled" and job["error"] is None and passes == [1, 2]
    # What it rests on was made and stays; there are no bodies, and it can be asked for again.
    stages = _stages(api.get(url).json())
    assert stages["landmarks"] == "done" and stages["bodies"] == "missing"
    api.app.state.bodies = BodyService(factory=PosableBox)
    again = _ended(api, api.post(f"{url}/reconstruction"))
    assert (again["state"], again["total"]) == ("done", 1)


@needs_ffmpeg
def test_cancelling_and_deleting_while_a_model_runs(api: TestClient, incident: dict) -> None:
    url = _project_of(api, incident)
    started, go, plain = threading.Event(), threading.Event(), api.detector

    class Slow:
        def detect(self, image_rgb, pitch=None):
            started.set()
            assert go.wait(30)
            return plain.detect(image_rgb, pitch)

    api.app.state.detection = DetectionService(Slow, roles=lambda: True)
    try:
        running = api.post(f"{url}/detection")
        assert started.wait(10)
        queued = api.post(f"{url}/calibration", json={"points": _points()}).json()
        assert api.post(f"/api/jobs/{queued['id']}/cancel").json()["state"] == "cancelled"
        response = api.delete(url)
        assert response.status_code == 409 and "Cancel" in response.json()["detail"]
        # The model is in the middle of its only frame: that is still finished and saved.
        job = api.post(f"/api/jobs/{running.json()['id']}/cancel").json()
        assert job["state"] == "running" and job["cancelling"]
    finally:
        go.set()
    assert _ended(api, running)["state"] == "done"
    assert _stages(api.get(url).json())["pitch"] == "missing"
    assert api.delete(url).status_code == 200

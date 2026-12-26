"""A project's tracking job: the camera, the players and the ball followed
one after another, over the camera test's synthetic footage with stand-in
models. It checks the plumbing (order, what is due, progress, stopping), not
accuracy."""

from __future__ import annotations

import threading
import time
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from backend.api.ball_tracking import BallTrackingService
from backend.api.camera_tracking import CameraTrackingService
from backend.api.detection_service import DetectionService
from backend.api.ground_positions import PoseService
from backend.api.player_tracking import PlayerTrackingService
from backend.api.project_store import ProjectStore
from tests.integration.test_ball_tracking_api import RollingBall
from tests.integration.test_camera_tracking_api import FFMPEG, StillCalibrator, _incident, client  # noqa: F401
from tests.integration.test_ground_positions_api import FeetAtBottom
from tests.integration.test_player_tracking_api import WalkingDetector

pytestmark = pytest.mark.skipif(FFMPEG is None, reason="ffmpeg is not on PATH")
SHORT = {"before_s": 0.4, "after_s": 0.4}
PARTS = ("camera", "tracks", "places", "ball")


class Counted:
    """A detector that can be held at a frame."""

    def __init__(self, inner) -> None:
        self.inner, self.calls = inner, 0
        self.hold_at: int | None = None
        self.held, self.go = threading.Event(), threading.Event()

    def load(self) -> None:
        pass

    def detect(self, *args, **kwargs):
        self.calls += 1
        if self.calls == self.hold_at:
            self.held.set()
            assert self.go.wait(30)
        return self.inner.detect(*args, **kwargs)


@pytest.fixture
def api(client: TestClient, tmp_path: Path):  # noqa: F811
    state = client.app.state
    client.calibrator, client.people = StillCalibrator(), Counted(WalkingDetector())
    state.detection = DetectionService(WalkingDetector, roles=lambda: True)
    state.projects = ProjectStore(tmp_path / "projects")
    state.camera_tracking = CameraTrackingService(calibrator=lambda: client.calibrator)
    state.player_tracking = PlayerTrackingService(detector=lambda: client.people,
                                                  poses=PoseService(factory=FeetAtBottom))
    state.ball_tracking = BallTrackingService(detector=lambda: (RollingBall(), 0.5, None))
    yield client
    client.people.go.set()


@pytest.fixture
def url(api: TestClient) -> str:
    incident, _ = _incident(api)
    return f"/api/projects/{api.post('/api/projects', json={'incident_id': incident['id']}).json()['id']}"


def _ended(api: TestClient, job: dict, seen: set | None = None) -> dict:
    deadline = time.monotonic() + 60
    while job["state"] in ("queued", "running"):
        assert time.monotonic() < deadline, job
        if seen is not None:
            seen.add((job["stage"], (job["progress"] or {}).get("total")))
            seen.add(job["stage_id"])
        time.sleep(0.02)
        job = api.get(f"/api/jobs/{job['id']}").json()
    return job


def _track(api: TestClient, url: str, **options) -> dict:
    response = api.post(f"{url}/tracking", json={**SHORT, **options})
    assert response.status_code == 202, response.text
    return response.json()


def _stages(api: TestClient, url: str) -> dict[str, tuple[str, str | None]]:
    return {s["id"]: (s["state"], s["made_at"]) for s in api.get(url).json()["stages"] if s["id"] in PARTS}


def test_everything_is_followed_then_only_what_is_due(api: TestClient, url: str) -> None:
    assert {s for s, _ in _stages(api, url).values()} == {"missing"}
    seen: set = set()
    job = _ended(api, _track(api, url), seen)
    assert (job["state"], job["error"], job["done"], job["total"]) == ("done", None, 4, 4)
    assert job["kind"] == "tracking" and api.get(job["result_url"]).status_code == 200
    # How far each was, counted in its frames (10 either side of the moment).
    assert ("Following the players", 21) in seen
    assert {"tracks", "ball"} <= seen
    made = _stages(api, url)
    assert {s for s, _ in made.values()} == {"done"}
    assert made["camera"][1] < made["tracks"][1] < made["places"][1] < made["ball"][1]

    # Nothing is due: nothing is made again.
    calls = api.people.calls
    assert _ended(api, _track(api, url))["state"] == "done"
    assert _stages(api, url) == made and api.people.calls == calls
    # A part asked for by name is, and only that.
    job = _ended(api, _track(api, url, parts=["ball"]))
    assert job["total"] == 1
    now = _stages(api, url)
    assert now["ball"][1] > made["ball"][1] and {p: now[p] for p in PARTS[:3]} == {p: made[p] for p in PARTS[:3]}
    # Whatever the order they are named in, each comes after what it is made from.
    job = _ended(api, _track(api, url, parts=["places", "camera"]))
    later = _stages(api, url)
    assert job["total"] == 2 and later["camera"][1] < later["places"][1] and later["places"][0] == "done"


def test_a_part_that_cannot_be_made_fails_with_the_reason(api: TestClient, url: str) -> None:
    job = _ended(api, _track(api, url, parts=["places"]))
    assert job["state"] == "failed" and job["error"] == "Track the people around the incident first."

    def missing():
        raise RuntimeError("no weights")

    api.app.state.ball_tracking = BallTrackingService(detector=missing)
    job = _ended(api, _track(api, url, parts=["ball"]))
    assert job["state"] == "failed" and "no weights" in job["error"]
    # The others are made all the same, and every reason is given.
    api.app.state.camera_tracking = CameraTrackingService(calibrator=missing)
    job = _ended(api, _track(api, url))
    assert job["state"] == "failed" and job["error"].count("no weights") == 2
    stages = _stages(api, url)
    assert [p for p in PARTS if stages[p][0] == "done"] == ["tracks"]
    assert api.post(f"{url}/tracking", json={"parts": []}).status_code == 422
    assert api.post(f"{url}/tracking", json={"parts": ["referee"]}).status_code == 422


def test_it_stops_between_two_frames_and_keeps_what_was_made(api: TestClient, url: str) -> None:
    api.people.hold_at = 5
    job = _track(api, url)
    assert api.people.held.wait(60)
    # The frame's own work goes on meanwhile, but bodies wait to know who is in the air.
    detection = api.post(f"{url}/detection")
    assert detection.status_code == 202
    assert "followed" in _why_not_bodies(api, url)
    assert api.delete(url).status_code == 409
    asked = api.post(f"/api/jobs/{job['id']}/cancel").json()
    assert asked["cancelling"] and asked["stage"] == "Following the players"
    # A page opened now finds it, and nothing that has ended.
    incident = job["incident_id"]
    listed = api.get("/api/jobs", params={"incident_id": incident, "active": True}).json()
    assert job["id"] in [j["id"] for j in listed] and {j["state"] for j in listed} <= {"queued", "running"}
    assert api.get("/api/jobs", params={"incident_id": "inc_other"}).json() == []
    time.sleep(0.5)  # the job passes it on
    api.people.go.set()
    job = _ended(api, job)
    assert job["state"] == "cancelled" and job["error"] is None and job["done"] == 1
    assert api.people.calls == 5  # not one frame more
    stages = _stages(api, url)
    assert stages["camera"][0] == "done" and stages["tracks"][0] == "missing" and stages["ball"][0] == "missing"

    # It goes on from there when asked again.
    api.people.inner = WalkingDetector()
    _ended(api, detection.json())
    job = _ended(api, _track(api, url))
    assert job["state"] == "done", job["error"]
    assert {s for s, _ in _stages(api, url).values()} == {"done"} and _stages(api, url)["camera"] == stages["camera"]


def _why_not_bodies(api: TestClient, url: str) -> str:
    """Why the bodies are refused, with a stand-in for the calibration and detection they need."""
    from backend.api import projects

    real = projects.selection_api._ready, projects.frame_camera
    projects.selection_api._ready = lambda *_: type("Ready", (), {"calibration": None, "people": ["someone"]})
    projects.frame_camera = lambda _: None
    try:
        response = api.post(f"{url}/reconstruction")
    finally:
        projects.selection_api._ready, projects.frame_camera = real
    assert response.status_code == 409
    return response.json()["detail"]

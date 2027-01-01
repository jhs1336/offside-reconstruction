"""The website's backend answers one visitor, and none after them."""

from __future__ import annotations

import importlib.util
import json
import re
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from backend.api.features import EDITIONS
from backend.api.main import ROUTERS, create_app

SERVE = Path(__file__).resolve().parents[2] / "deploy" / "website" / "serve.py"


@pytest.fixture
def serve(monkeypatch):
    spec = importlib.util.spec_from_file_location("website_serve", SERVE)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    monkeypatch.setattr(module, "LEAVE_AFTER_S", 0)
    return module


def _of(session: str) -> dict[str, str]:
    return {"x-modal-server-session-id": session}


def test_another_visitor_sees_nothing_of_the_first(serve) -> None:
    left = []
    with TestClient(serve.OneVisitor(create_app(EDITIONS["website"]), lambda: left.append(True))) as client:
        assert client.post("/api/projects", json={"name": "Mine"}, headers=_of("first")).status_code == 201
        assert [p["name"] for p in client.get("/api/projects", headers=_of("first")).json()] == ["Mine"]
        assert not left

        other = client.get("/api/projects", headers=_of("second"))
        assert other.status_code == 503 and "Mine" not in other.text
        # On its way out it answers nobody, and it leaves once.
        assert client.get("/api/projects", headers=_of("first")).status_code == 503
        assert client.get("/api/projects", headers=_of("second")).status_code == 503
        assert left == [True]


def test_without_a_session_there_is_no_answer(serve) -> None:
    left = []
    with TestClient(serve.OneVisitor(create_app(EDITIONS["website"]), lambda: left.append(True))) as client:
        assert client.get("/api/projects").status_code == 403
        assert client.get("/api/projects", headers=_of("first")).json() == []
    assert not left


def test_the_backends_own_answers_are_marked(serve) -> None:
    """The Worker takes any other for Modal's: that there is no backend."""
    with TestClient(serve.OneVisitor(create_app(EDITIONS["website"]), lambda: None)) as client:
        assert client.get("/api/projects", headers=_of("first")).headers["x-offside-backend"] == "1"
        assert client.get("/api/nowhere", headers=_of("first")).headers["x-offside-backend"] == "1"
        assert "x-offside-backend" not in client.get("/api/projects").headers
        assert "x-offside-backend" not in client.get("/api/projects", headers=_of("second")).headers


# --- what a model is run for ----------------------------------------------------------

#: These change or make something without a model that takes a graphics card for long.
WITHOUT_A_MODEL = """
DELETE /api/cache
POST /api/calibration/automatic/warm-up
POST /api/calibration/solve
POST /api/detection/warm-up
POST /api/incidents
DELETE /api/incidents/*/detection/detections/*/role
PUT /api/incidents/*/detection/detections/*/role
POST /api/incidents/*/calibration/solve
POST /api/incidents/*/detection/by-hand
POST /api/incidents/*/line-colours/sample
PUT /api/incidents/*/annotations
POST /api/incidents/*/open
POST /api/incidents/*/offside/history/*/return
PUT /api/incidents/*/offside/bodies
DELETE /api/incidents/*/offside/bodies
PUT /api/incidents/*/offside/boundary
DELETE /api/incidents/*/offside/boundary
PUT /api/incidents/*/offside/opponents/*
DELETE /api/incidents/*/offside/opponents/*
PUT /api/incidents/*/offside/parts/*
DELETE /api/incidents/*/offside/parts/*
PUT /api/incidents/*/offside/second-last
DELETE /api/incidents/*/offside/second-last
POST /api/incidents/*/player-tracks/corrections
DELETE /api/incidents/*/player-tracks/corrections
DELETE /api/incidents/*/player-tracks/corrections/last
PUT /api/incidents/*/player-tracks/teams/tracks/*
DELETE /api/incidents/*/player-tracks/teams/tracks/*
POST /api/incidents/*/report
POST /api/incidents/*/scene
DELETE /api/incidents/*/selection
PUT /api/incidents/*/selection/attack/direction
DELETE /api/incidents/*/selection/attack/direction
PUT /api/incidents/*/selection/attack/team
DELETE /api/incidents/*/selection/attack/team
PUT /api/incidents/*/selection/ball
DELETE /api/incidents/*/selection/ball
DELETE /api/incidents/*/selection/ball/height
PUT /api/incidents/*/selection/confirmed
DELETE /api/incidents/*/selection/confirmed/*
PUT /api/incidents/*/selection/members/*/placement
DELETE /api/incidents/*/selection/members/*/placement
PUT /api/incidents/*/selection/members/*/role
DELETE /api/incidents/*/selection/members/*/role
POST /api/incidents/*/selection/missing/*
DELETE /api/incidents/*/selection/missing/*
DELETE /api/incidents/*/selection/not-there
PUT /api/incidents/*/selection/opponents-out-of-view
DELETE /api/incidents/*/selection/opponents-out-of-view
POST /api/incidents/*/selection/people
DELETE /api/incidents/*/selection/people/*
PUT /api/incidents/*/selection/people/*/team
PUT /api/incidents/*/selection/receiver
DELETE /api/incidents/*/selection/receiver
PUT /api/incidents/*/teams/members/*
DELETE /api/incidents/*/teams/members/*
PUT /api/incidents/*/verdict
DELETE /api/incidents/*/verdict
PATCH /api/incidents/*/workspace
POST /api/incidents/*/world
POST /api/jobs/*/cancel
POST /api/projects
POST /api/projects/import
DELETE /api/projects/*
PATCH /api/projects/*
DELETE /api/projects/*/preview
PUT /api/projects/*/moment
POST /api/projects/*/video
DELETE /api/projects/deleted/*
POST /api/projects/deleted/*/restore
PUT /api/uploads/*
POST /api/uploads/*/video
POST /api/videos
POST /api/videos/choose
DELETE /api/videos/*/pass-scans/*
POST /api/videos/*/pass-scans/*/stop
PUT /api/videos/*/field-settings
""".split("\n")[1:-1]


def test_every_route_is_known_to_run_a_model_or_not(serve) -> None:
    """A new one has to be put in one of the two lists: a model that is not in
    runs-models.json would be run for any visitor, any number of times."""
    listed = json.loads(serve.ROUTES.read_text(encoding="utf-8"))
    runs = {*listed["for_an_incident"], *listed["for_a_video"]}
    there = {f"{method} {re.sub(r'{[^}]*}', '*', route.path)}" for router in ROUTERS for route in router.routes
             for method in route.methods - {"GET", "HEAD"}}
    assert runs.isdisjoint(WITHOUT_A_MODEL)
    assert there == runs | set(WITHOUT_A_MODEL)


class _App:
    """Stands for the backend: it says which request got through."""

    def __init__(self) -> None:
        self.asked: list[str] = []

    class state:  # noqa: N801
        class projects:  # noqa: N801
            @staticmethod
            def get(name):
                return type("P", (), {"incident_id": {"prj_1": "inc_1", "prj_2": "inc_2"}[name]})

        class incident_store:  # noqa: N801
            @staticmethod
            def list():
                return [type("I", (), {"id": "inc_1"})]

            @staticmethod
            def get(_):
                return type("I", (), {"video": type("V", (), {"video_id": "vid_1"})})

    async def __call__(self, scope, receive, send) -> None:
        if scope["type"] == "lifespan":
            return
        self.asked.append(f"{scope['method']} {scope['path']}")
        await send({"type": "http.response.start", "status": 409 if "fails" in scope["path"] else 202, "headers": []})
        await send({"type": "http.response.body", "body": b"{}"})


def test_a_model_is_run_only_for_the_incidents_allowed(serve) -> None:
    app = _App()
    client = TestClient(serve.Allowance(app))

    def ask(path: str, may_run: str | None, method: str = "POST"):
        return client.request(method, path, headers={} if may_run is None else {"x-offside-may-run": may_run})

    # Any incident, and it says which one it was, by its own name or its project's.
    assert ask("/api/projects/prj_2/tracking", "*").headers["x-offside-ran"] == "inc_2"
    assert ask("/api/incidents/inc_7/calibration", "*", "PUT").headers["x-offside-ran"] == "inc_7"
    # Only those allowed.
    assert ask("/api/projects/prj_1/detection", "inc_1,inc_5").status_code == 202
    before = list(app.asked)
    refused = ask("/api/projects/prj_2/detection", "inc_1,inc_5")
    assert refused.status_code == 429 and "for today" in refused.json()["detail"]
    assert ask("/api/projects/prj_9/detection", "inc_1").status_code == 429  # it does not exist
    assert ask("/api/incidents/inc_1/detection", "").status_code == 429  # the Worker did not take it for one
    assert app.asked == before
    # Searching a video: before there is an incident, or for one that is allowed.
    assert ask("/api/videos/vid_1/pass-scans", "*").status_code == 202
    assert ask("/api/videos/vid_1/pass-scans", "inc_1").status_code == 202
    assert ask("/api/videos/vid_1/pass-scans", "inc_5").status_code == 429
    # What takes no model is not looked at, and what was not started does not count.
    assert "x-offside-ran" not in ask("/api/incidents/inc_9/open", "").headers
    assert ask("/api/incidents/inc_9/open", "").status_code == 202
    assert "x-offside-ran" not in ask("/api/incidents/fails/detection", "*").headers
    # This account's own scripts come without the Worker.
    assert ask("/api/incidents/inc_9/detection", None).status_code == 202

"""Final scene API: the world scene with the selection, the bodies'
meshes, what each part came from and what does not fit, built live and
stored with a copy of the meshes. Over the world test's synthetic frame."""

from __future__ import annotations

import pytest
from fastapi.testclient import TestClient

from backend.api.bodies import BodyService
from tests.integration.test_bodies_api import BoxModel
from tests.integration.test_ground_positions_api import _points, poses  # noqa: F401  (fixture)
from tests.integration.test_selection_api import _ready
from tests.integration.test_teams_api import FFMPEG, _incident, client  # noqa: F401  (fixture)


def test_unknown_incident() -> None:
    from backend.api.main import app

    with TestClient(app) as c:
        assert c.get("/api/incidents/inc_" + "0" * 32 + "/scene").status_code == 404
        assert c.get("/api/incidents/inc_" + "0" * 32 + "/scene/stored").status_code == 404


@pytest.mark.skipif(FFMPEG is None, reason="ffmpeg is not on PATH")
def test_unavailable_without_detections(client: TestClient) -> None:  # noqa: F811
    incident, _ = _incident(client)
    body = client.get(f"/api/incidents/{incident['id']}/scene").json()
    assert body["state"] == "unavailable" and "Detect" in body["reason"]
    assert client.post(f"/api/incidents/{incident['id']}/scene").status_code == 409
    listed = {s["id"]: s for s in client.get("/api/scenes").json()}
    assert listed[incident["id"]]["detections"] is False and listed[incident["id"]]["bodies"] == []


@pytest.mark.skipif(FFMPEG is None, reason="ffmpeg is not on PATH")
def test_final_scene(client: TestClient) -> None:  # noqa: F811
    from backend.api.main import app

    base, _ = _ready(client)
    client.put(f"{base}/selection/ball", json={"image": [236, 139]})
    incident_id = base.rsplit("/", 1)[1]

    # No bodies yet: the people stand at their ground positions, and the scene says so.
    status = client.get(f"{base}/scene").json()
    assert status["state"] == "ready" and status["requested"] == "auto" and status["stored_at"] is None
    scene = status["scene"]
    world = client.get(f"{base}/world").json()
    assert scene["world"] == world["scene"] and scene["reprojection"] == world["reprojection"]
    assert scene["selection"] == client.get(f"{base}/selection").json()["selection"]
    assert scene["incident"]["id"] == incident_id and scene["frame_url"] == f"{base}/frame"
    assert scene["bodies"] is None
    components = {c["name"]: c for c in scene["components"]}
    assert list(components) == ["frame", "calibration", "camera", "detections", "tracking", "bodies", "ball",
                                "goals", "offside_reference"]
    assert components["camera"]["state"] == "ok" and components["goals"]["state"] == "ok"
    assert components["bodies"]["state"] == "missing" and components["tracking"]["state"] == "missing"
    assert isinstance(scene["checks"], list)
    # The offside estimate of what the scene shows, the ball being the user's.
    assert scene["offside"] == client.get(f"{base}/offside").json()
    line = scene["offside"]["result"]["line"]
    assert f"{line['goal_distance_m']:.2f} m from the left goal line" in components["offside_reference"]["detail"]

    # With bodies, auto takes them; their meshes are at the bodies' URL.
    app.state.bodies = BodyService(factory=BoxModel)
    assert client.post(f"{base}/bodies?placement=contact").status_code == 200
    scene = client.get(f"{base}/scene").json()["scene"]
    assert scene["world"]["approach"] == "appearance" and scene["bodies"]["approach"] == "appearance"
    assert scene["bodies"]["count"] == sum(o["body"] is not None for o in scene["world"]["objects"]) > 0
    live_mesh = client.get(scene["bodies"]["mesh_url"])
    assert live_mesh.status_code == 200
    assert client.get(f"{base}/scene?approach=none").json()["scene"]["bodies"] is None

    # Stored with its own copy of the meshes; current until an input changes.
    stored = client.post(f"{base}/scene").json()
    assert stored["scene"]["bodies"]["mesh_url"].startswith(f"{base}/scene/stored/bodies.glb")
    assert client.get(f"{base}/scene/stored").json() == stored
    assert client.get(stored["scene"]["bodies"]["mesh_url"]).content == live_mesh.content
    status = client.get(f"{base}/scene").json()
    assert status["stored_at"] == stored["created_at"] and status["stored_current"] is True
    assert {s["id"]: s for s in client.get("/api/scenes").json()}[incident_id]["stored_at"] is not None
    client.put(f"{base}/selection/ball", json={"image": [240, 139]})
    assert client.get(f"{base}/scene").json()["stored_current"] is False

    # Stored without bodies: the old copy of the meshes goes.
    client.post(f"{base}/scene?approach=none")
    assert client.get(f"{base}/scene/stored/bodies.glb").status_code == 404

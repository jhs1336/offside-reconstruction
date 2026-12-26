"""The whole way to an answer by hand, where the detector cannot run: the
pitch, everyone and the ball placed by the user, and no bodies."""

from __future__ import annotations

import pytest
from fastapi.testclient import TestClient

from backend.api.detection_service import DetectionService
from tests.integration.test_ground_positions_api import _points
from tests.integration.test_teams_api import FFMPEG, _incident, client  # noqa: F401  (fixture)


def _broken():
    raise RuntimeError("no weights here")


@pytest.mark.skipif(FFMPEG is None, reason="ffmpeg is not on PATH")
def test_without_a_detector_everyone_can_be_placed_by_hand(client: TestClient) -> None:  # noqa: F811
    client.app.state.detection = DetectionService(_broken, roles=lambda: True)
    incident, _ = _incident(client)
    base = f"/api/incidents/{incident['id']}"
    assert client.put(f"{base}/calibration", json={"points": _points()}).status_code == 200
    failed = client.post(f"{base}/detection")
    assert failed.status_code == 503 and "no weights here" in failed.json()["detail"]
    assert client.post(f"{base}/selection/people", json={"image": [60, 60]}).status_code == 409  # nothing to add them to

    record = client.post(f"{base}/detection/by-hand").json()
    assert record["result"]["detections"] == [] and record["result"]["detector"]["name"] == "by hand"
    status = client.get(f"{base}/selection").json()
    # Nobody's feet are left to find: nothing waits for the pose network.
    assert status["state"] == "ready" and status["inputs"]["placement"] == "ground_positions"
    stages = {s["id"]: s for s in client.get(f"{base}/pipeline").json()["stages"]}
    assert stages["people"]["state"] == "done" and stages["feet"]["state"] == "done"

    def add(u: float, v: float, team: int) -> str:
        before = {p["key"] for p in client.get(f"{base}/selection").json()["selection"]["people"]}
        after = client.post(f"{base}/selection/people", json={"image": [u, v], "team": team}).json()
        return next(p["key"] for p in after["selection"]["people"] if p["key"] not in before)

    last, second, attacker, passer = add(100, 100, 0), add(130, 105, 0), add(180, 110, 1), add(236, 139, 1)
    assert client.put(f"{base}/selection/ball", json={"image": [236, 139]}).status_code == 200
    client.put(f"{base}/selection/attack/direction", json={"direction": "left"})
    selection = client.get(f"{base}/selection").json()["selection"]
    assert selection["attack"]["team"] == 1  # the passer's
    answer = client.get(f"{base}/offside").json()
    assert {a["key"] for a in answer["result"]["attackers"]} == {attacker}
    assert {o["key"] for o in answer["inputs"]["opponents"]} == {last, second} and passer
    assert client.get(f"{base}/scene").json()["scene"]["offside"]["result"] == answer["result"]

    # No outline, no body: said before anything is started.
    refused = client.post(f"{base}/bodies?approach=geometric")
    assert refused.status_code == 409 and "found nobody" in refused.json()["detail"]
    project = client.post("/api/projects", json={"incident_id": incident["id"]}).json()["id"]
    assert client.post(f"/api/projects/{project}/reconstruction").status_code == 409


@pytest.mark.skipif(FFMPEG is None, reason="ffmpeg is not on PATH")
def test_going_on_by_hand_never_replaces_what_was_found(client: TestClient) -> None:  # noqa: F811
    incident, _ = _incident(client)
    base = f"/api/incidents/{incident['id']}"
    found = client.post(f"{base}/detection").json()
    assert found["result"]["detections"]
    assert client.post(f"{base}/detection/by-hand").json() == found == client.get(f"{base}/detection").json()
    assert client.post("/api/incidents/inc_" + "0" * 32 + "/detection/by-hand").status_code == 404

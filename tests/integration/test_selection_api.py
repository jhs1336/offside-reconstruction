"""Offside selection API: made from the saved detections, teams, ground
positions and calibration; corrected by hand (attack, roles, ball, people,
placements); corrections kept when detecting again. Over the teams test's
synthetic frame (four red and four blue players and a referee), calibrated
onto the left penalty area as in the ground-positions test: the red team
stands at the left goal line and the blue team to its right."""

from __future__ import annotations

import pytest
from fastapi.testclient import TestClient

from tests.integration.test_ground_positions_api import _points, poses  # noqa: F401  (fixture)
from tests.integration.test_teams_api import FFMPEG, _incident, client  # noqa: F401  (fixture)


def _ready(client: TestClient, *, ground: bool = False) -> tuple[str, dict]:  # noqa: F811
    incident, _ = _incident(client)
    base = f"/api/incidents/{incident['id']}"
    assert client.post(f"{base}/detection").status_code == 200
    assert client.put(f"{base}/calibration", json={"points": _points()}).status_code == 200
    assert client.post(f"{base}/teams").status_code == 200
    if ground:
        assert client.post(f"{base}/ground-positions").status_code == 200
    body = client.get(f"{base}/selection").json()
    assert body["state"] == "ready", body
    return base, body


def _roles(body: dict) -> dict[str, str | None]:
    return {m["key"]: m["role"] for m in body["selection"]["members"]}


def _people(body: dict) -> dict[str, dict]:
    return {p["key"]: p for p in body["selection"]["people"]}


def test_unknown_incident() -> None:
    from backend.api.main import app

    with TestClient(app) as c:
        assert c.get("/api/incidents/inc_" + "0" * 32 + "/selection").status_code == 404


@pytest.mark.skipif(FFMPEG is None, reason="ffmpeg is not on PATH")
def test_needs_detections_and_calibration(client: TestClient) -> None:  # noqa: F811
    incident, _ = _incident(client)
    base = f"/api/incidents/{incident['id']}"
    body = client.get(f"{base}/selection").json()
    assert body["state"] == "unavailable" and "Detect" in body["reason"]
    assert client.put(f"{base}/selection/attack/direction", json={"direction": "left"}).status_code == 409
    assert client.post(f"{base}/detection").status_code == 200
    body = client.get(f"{base}/selection").json()
    assert body["state"] == "unavailable" and "Calibrate" in body["reason"]


@pytest.mark.skipif(FFMPEG is None, reason="ffmpeg is not on PATH")
def test_suggestion_and_corrections(client: TestClient) -> None:  # noqa: F811
    base, body = _ready(client)
    url = f"{base}/selection"
    selection = body["selection"]
    people = _people(body)
    # Every shown person is one object of the scene, keyed by detection ID.
    assert sorted(people) == [f"det_{k:03d}" for k in range(9)]
    assert people["det_008"]["class_name"] == "referee" and people["det_008"]["team"] is None
    assert body["inputs"]["placement"] == "boxes" and people["det_000"]["method"] == "box"
    assert body["corrected_at"] is None and selection["camera"] is not None
    # Red stands at the left goal, so it defends it; its last two are the relevant defenders.
    red = people["det_000"]["team"]
    assert selection["attack"]["team"] == 1 - red and selection["attack"]["direction"] == "left"
    assert [k for k, r in _roles(body).items() if r] == ["det_000", "det_001"]
    assert selection["line"]["key"] == "det_001" and selection["ball"] is None
    assert any("No ball" in w for w in selection["warnings"])

    # The ball, clicked at det_004's feet: it becomes the passer.
    body = client.put(f"{url}/ball", json={"image": [236, 139]}).json()
    ball = body["selection"]["ball"]
    assert ball["origin"] == "clicked" and ball["source"] == "corrected" and ball["height_m"] == pytest.approx(0.11)
    assert ball["world_m"][1] == pytest.approx(0.11) and body["corrected_at"] is not None
    assert _roles(body)["det_004"] == "passer"
    # Its height alone: the clicked point stays, the pitch point under it moves.
    raised = client.put(f"{url}/ball", json={"height_m": 2.0}).json()["selection"]["ball"]
    assert raised["image"] == ball["image"] and raised["world_m"][1] == 2.0 and raised["pitch_m"] != ball["pitch_m"]
    assert client.put(f"{url}/ball", json={"image": [9999, 10]}).status_code == 422
    client.put(f"{url}/ball", json={"height_m": 0.11})

    # The other direction: the system's stays beside the user's.
    body = client.put(f"{url}/attack/direction", json={"direction": "right"}).json()
    attack = body["selection"]["attack"]
    assert attack["direction"] == "right" and attack["direction_source"] == "corrected"
    assert attack["automatic_direction"] == "left"
    defenders = [k for k, r in _roles(body).items() if r == "defender"]
    assert defenders and all(_people(body)[k]["team"] == red for k in defenders)
    body = client.put(f"{url}/attack/team", json={"team": red}).json()
    assert body["selection"]["attack"]["team"] == red and body["selection"]["attack"]["automatic_team"] == 1 - red
    client.delete(f"{url}/attack/team")
    body = client.delete(f"{url}/attack/direction").json()
    assert body["selection"]["attack"]["direction"] == "left"

    # Roles by hand; one passer at a time; no roles for referees.
    body = client.put(f"{url}/members/det_005/role", json={"role": "attacker"}).json()
    m = {x["key"]: x for x in body["selection"]["members"]}
    assert m["det_005"]["role"] == "attacker" and m["det_005"]["source"] == "corrected"
    assert m["det_005"]["automatic_role"] is None and m["det_005"]["reason"]
    client.put(f"{url}/members/det_004/role", json={"role": "passer"})
    body = client.put(f"{url}/members/det_006/role", json={"role": "passer"}).json()
    roles = _roles(body)
    assert roles["det_006"] == "passer" and roles["det_004"] != "passer"
    response = client.put(f"{url}/members/det_008/role", json={"role": "defender"})
    assert response.status_code == 409 and "referee" in response.json()["detail"]
    assert client.put(f"{url}/members/det_999/role", json={"role": "attacker"}).status_code == 404
    body = client.delete(f"{url}/members/det_005/role").json()
    assert _roles(body)["det_005"] is None

    # A team corrected through the teams routes is followed.
    assert client.put(f"{base}/teams/members/det_002", json={"team": 1 - red}).status_code == 200
    person = _people(client.get(url).json())["det_002"]
    assert person["team"] == 1 - red and person["team_source"] == "corrected"

    # A person the detector missed, then moved, put in no team and removed.
    body = client.post(f"{url}/people", json={"image": [300, 150], "team": red, "role": "defender"}).json()
    added = _people(body)["man_000"]
    assert added["origin"] == "manual" and added["method"] == "clicked" and added["team"] == red
    assert _roles(body)["man_000"] == "defender"
    moved = client.put(f"{url}/members/man_000/placement", json={"image": [310, 150]}).json()
    assert _people(moved)["man_000"]["pitch_m"] != added["pitch_m"]
    assert _people(client.put(f"{url}/people/man_000/team", json={"team": None}).json())["man_000"]["team"] is None
    assert client.post(f"{url}/people", json={"image": [9999, 10]}).status_code == 422
    body = client.delete(f"{url}/people/man_000").json()
    assert "man_000" not in _people(body) and "man_000" not in _roles(body)

    # A detected person put where the user clicked, and back.
    body = client.put(f"{url}/members/det_001/placement", json={"image": [90, 150]}).json()
    p = _people(body)["det_001"]
    assert p["method"] == "clicked" and p["placement_source"] == "corrected" and p["automatic_pitch_m"] is not None
    assert p["image"] == [90.0, 150.0]
    body = client.delete(f"{url}/members/det_001/placement").json()
    assert _people(body)["det_001"]["method"] == "box"
    client.put(f"{url}/members/det_001/placement", json={"image": [90, 150]})

    # Detecting again renames and moves the boxes a little: the corrections follow.
    client.detector.shift, client.detector.prefix = 1.0, "new"
    assert client.post(f"{base}/detection").status_code == 200
    body = client.get(url).json()
    assert body["lost"] == 0 and _roles(body)["new_006"] == "passer"
    assert _people(body)["new_001"]["method"] == "clicked"
    assert any("No teams" in w for w in body["selection"]["warnings"])  # the teams are of the old detections
    assert client.post(f"{base}/teams").status_code == 200
    assert client.get(url).json()["inputs"]["teams_created_at"] is not None

    # Back to the system's selection.
    body = client.delete(url).json()
    assert body["corrected_at"] is None and body["selection"]["ball"] is None
    assert all(m["source"] == "automatic" for m in body["selection"]["members"])


@pytest.mark.skipif(FFMPEG is None, reason="ffmpeg is not on PATH")
def test_people_stand_on_their_feet_with_ground_positions(client: TestClient, poses) -> None:  # noqa: F811
    base, body = _ready(client, ground=True)
    assert body["inputs"]["placement"] == "ground_positions"
    person = _people(body)["det_000"]
    assert person["method"] == "feet" and person["uncertainty_m"] is not None
    assert not any("bottoms of their boxes" in w for w in body["selection"]["warnings"])

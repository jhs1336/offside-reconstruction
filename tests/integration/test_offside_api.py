"""Offside API: the attack, the ranked opponents and the ball from the
saved incident, following the user's choices. Over the selection test's
synthetic frame: the red team stands at the left goal line."""

from __future__ import annotations

import pytest
from fastapi.testclient import TestClient

from backend.api.bodies import BodyService
from tests.integration.test_bodies_api import BoxModel
from tests.integration.test_ground_positions_api import poses  # noqa: F401  (fixture)
from tests.integration.test_selection_api import _ready
from tests.integration.test_teams_api import FFMPEG, _incident, client  # noqa: F401  (fixture)


@pytest.mark.skipif(FFMPEG is None, reason="ffmpeg is not on PATH")
def test_offside_inputs(client: TestClient) -> None:  # noqa: F811
    from backend.api.main import app

    base, body = _ready(client)
    people = {p["key"]: p for p in body["selection"]["people"]}
    status = client.get(f"{base}/offside").json()
    r = status["inputs"]
    assert status["state"] == "ready" and r["attack"]["direction"] == "left" and r["attack"]["sign"] == -1
    red = people["det_000"]["team"]
    assert r["attack"]["team"] == 1 - red
    # Two of the red team stand behind the goal line: left out until the user makes them defenders.
    reds = sorted((k for k, p in people.items() if p["team"] == red), key=lambda k: people[k]["pitch_m"][0])
    assert sorted(r["off_pitch"]) == ["det_000", "det_001"] and all(people[k]["pitch_m"][0] < -0.5 for k in r["off_pitch"])
    assert [o["key"] for o in r["opponents"]] == [k for k in reds if k not in r["off_pitch"]]
    for key in r["off_pitch"]:
        client.put(f"{base}/selection/members/{key}/role", json={"role": "defender"})
    r = client.get(f"{base}/offside").json()["inputs"]
    # The red team, nearest the left goal line first.
    keys = [o["key"] for o in r["opponents"]]
    assert keys == reds and r["off_pitch"] == []
    assert [o["goal_distance_m"] for o in r["opponents"][:2]] == [0, 0]
    assert {o["geometry"] for o in r["opponents"]} == {"ground"} and r["ball"] is None
    frame = client.get(base).json()["timing"]
    # The boundary is the second-last opponent's, the blue team's margins are measured from it.
    line, attackers = status["result"]["line"], status["result"]["attackers"]
    assert line["set_by"] == "second_last_opponent" and not line["complete"]  # no ball
    assert line["world_x_m"] == pytest.approx(105 - line["attack_x_m"]) or line["world_x_m"] == pytest.approx(-line["attack_x_m"])
    blues = {k for k, p in people.items() if p["team"] == 1 - red}
    assert attackers and {a["key"] for a in attackers} <= blues
    margins = [a["margin_m"] for a in attackers]
    assert margins == sorted(margins, reverse=True)
    for a in attackers:
        u = a["uncertainty"]
        assert u["range_m"] > 0 and u["sigma_m"] ** 2 == pytest.approx(sum(c["sigma_m"] ** 2 for c in u["components"]), rel=0.01)
        assert a["chance_beyond"] is None and a["classification"] != "offside_position"
    assert r["moment"] == {"frame_index": frame["frame_index"], "time_s": frame["time_s"]}

    # How many opponents are out of the frame, said by the user.
    url = f"{base}/selection/opponents-out-of-view"
    for count, expected in ((0, keys[1]), (1, keys[0]), (2, None)):
        assert client.put(url, json={"count": count}).json()["selection"]["opponents_out_of_view"] == count
        assert client.get(f"{base}/offside").json()["inputs"]["second_last"]["key"] == expected
    assert client.put(url, json={"count": 3}).status_code == 422
    assert client.delete(url).json()["selection"]["opponents_out_of_view"] is None
    assert client.get(f"{base}/offside").json()["inputs"] == r

    # The other team attacks: the opponents are the blue team.
    for key in reds[:2]:
        client.delete(f"{base}/selection/members/{key}/role")
    client.put(f"{base}/selection/attack/team", json={"team": red})
    blue = client.get(f"{base}/offside").json()["inputs"]
    assert {people[o["key"]]["team"] for o in blue["opponents"]} == {1 - red}
    client.delete(f"{base}/selection/attack/team")

    # A ball lifted off the pitch moves along its ray, and is not where the pitch homography puts it.
    client.put(f"{base}/selection/ball", json={"image": [236, 139]})
    low = client.get(f"{base}/offside").json()["inputs"]["ball"]
    client.put(f"{base}/selection/ball", json={"height_m": 2.0})
    high = client.get(f"{base}/offside").json()["inputs"]["ball"]
    assert low["height_m"] == pytest.approx(0.11) and high["height_m"] == pytest.approx(2.0)
    assert high["state"] == "airborne" and high["centre_attack_x_m"] != pytest.approx(low["centre_attack_x_m"], abs=0.05)
    lined = client.get(f"{base}/offside").json()["result"]["line"]
    assert lined["complete"] and lined["attack_x_m"] == max(lined["ball_attack_x_m"], lined["second_last_attack_x_m"])
    assert high["on_ground_attack_x_m"] == pytest.approx(low["centre_attack_x_m"], abs=0.02)

    # With bodies, their eligible parts are measured (the stand-in's box has no known arms: its landmarks).
    app.state.bodies = BodyService(factory=BoxModel)
    assert client.post(f"{base}/bodies?placement=contact").status_code == 200
    r = client.get(f"{base}/offside").json()["inputs"]
    assert r["approach"] == "appearance" and "joints" in {o["geometry"] for o in r["opponents"]}
    assert client.get(f"{base}/offside?approach=none").json()["inputs"]["approach"] is None


@pytest.mark.skipif(FFMPEG is None, reason="ffmpeg is not on PATH")
def test_unavailable(client: TestClient) -> None:  # noqa: F811
    incident, _ = _incident(client)
    status = client.get(f"/api/incidents/{incident['id']}/offside").json()
    assert status["state"] == "unavailable" and "Detect" in status["reason"]
    assert client.get("/api/incidents/inc_" + "0" * 32 + "/offside").status_code == 404

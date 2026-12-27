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
def test_corrections_keep_the_systems_estimate(client: TestClient) -> None:  # noqa: F811
    from backend.api.main import app

    base, body = _ready(client)
    people = {p["key"]: p for p in body["selection"]["people"]}
    get = lambda **q: client.get(f"{base}/offside", params=q).json()  # noqa: E731
    first = get()
    assert first["corrections"] == [] and first["automatic"] is None and first["available_bodies"] == []
    system = {"inputs": first["inputs"], "result": first["result"]}
    opponents = [o["key"] for o in first["inputs"]["opponents"]]
    line, attacker = first["result"]["line"], first["result"]["attackers"][0]["key"]

    def check(status, *kinds):
        """The system's estimate is still there, untouched, beside the corrected one."""
        assert [c["kind"] for c in status["corrections"]] == list(kinds)
        assert {k: status["automatic"][k] for k in system} == system and status["automatic"]["notes"] == []

    # The second-last opponent.
    other = next(k for k in opponents if k != line["key"])
    r = client.put(f"{base}/offside/second-last", json={"key": other})
    assert r.status_code == 200 and r.json()["state"] == "ready" and r.json()["corrected_at"] is not None
    status = get()
    check(status, "second_last")
    assert status["inputs"]["second_last"]["status"] == "chosen" and status["result"]["line"]["key"] == other
    assert client.put(f"{base}/offside/second-last", json={"key": attacker}).status_code == 409
    assert client.put(f"{base}/offside/second-last", json={"key": "det_099"}).status_code == 404
    client.delete(f"{base}/offside/second-last")
    assert get() == first

    # Whether an opponent counts at all, in both directions.
    assert client.put(f"{base}/offside/opponents/{line['key']}", json={"counts": False}).status_code == 200
    status = get()
    check(status, "counted")
    assert status["inputs"]["not_counted"] == [line["key"]] and status["choices"]["counted"] == {line["key"]: False}
    # That leaves one, and there is no ball: nothing to draw a line from.
    assert status["result"]["line"] is None
    assert client.put(f"{base}/offside/second-last", json={"key": line["key"]}).status_code == 409
    assert client.delete(f"{base}/offside/opponents/{line['key']}").status_code == 200 and get() == first
    outside = first["inputs"]["off_pitch"][0]
    client.put(f"{base}/offside/opponents/{outside}", json={"counts": True})
    status = get()
    counted = next(o for o in status["inputs"]["opponents"] if o["key"] == outside)
    assert counted["beyond_goal_line"] and counted["goal_distance_m"] == 0 and outside not in status["inputs"]["off_pitch"]
    client.delete(f"{base}/offside/opponents/{outside}")
    assert client.put(f"{base}/offside/opponents/{attacker}", json={"counts": False}).status_code == 409
    assert get() == first

    # The boundary, by its place or by a point of the pitch in the frame.
    x = line["world_x_m"] + 0.5
    assert client.put(f"{base}/offside/boundary", json={"x_m": x}).status_code == 200
    status = get()
    check(status, "boundary")
    assert status["result"]["line"]["set_by"] == "user" and status["result"]["line"]["moved_m"] == pytest.approx(-0.5, abs=1e-3)
    assert status["choices"]["boundary_x_m"] == pytest.approx(x, abs=1e-3)
    p = people[attacker]
    client.put(f"{base}/offside/boundary", json={"image": p["image"]})
    assert get()["result"]["line"]["world_x_m"] == pytest.approx(p["pitch_m"][0], abs=0.01)
    for bad in ({}, {"x_m": 200}, {"x_m": 5, "image": [1, 1]}, {"image": [-5, 10]}):
        assert client.put(f"{base}/offside/boundary", json=bad).status_code == 422
    # Made for this direction of attack only.
    client.put(f"{base}/selection/attack/direction", json={"direction": "right"})
    status = get()
    assert status["choices"]["boundary_x_m"] is None and any("other goal" in w for w in status["inputs"]["warnings"])
    client.delete(f"{base}/selection/attack/direction")
    client.delete(f"{base}/offside/boundary")

    # A body part, marked on the frame (there are no bodies to choose a part of).
    u, v = p["image"]
    client.put(f"{base}/offside/parts/{attacker}", json={"part": "left foot", "image": [u, v]})
    status = get()
    check(status, "body_part")
    a = next(a for a in status["result"]["attackers"] if a["key"] == attacker)
    assert a["leading"]["point"]["part"] == "left foot" and a["leading"]["point"]["origin"] == "marked"
    assert client.put(f"{base}/offside/parts/{attacker}", json={"part": "left hand"}).status_code == 422
    assert client.put(f"{base}/offside/parts/{attacker}", json={"part": "head", "image": [1, 239]}).status_code == 422
    client.delete(f"{base}/offside/parts/{attacker}")
    assert get() == first

    # The reconstruction people are measured on: the scene is drawn with it too.
    assert client.put(f"{base}/offside/bodies", json={"bodies": "appearance"}).status_code == 409
    app.state.bodies = BodyService(factory=BoxModel)
    assert client.post(f"{base}/bodies?placement=contact").status_code == 200
    assert get()["inputs"]["approach"] == "appearance" and get()["available_bodies"] == ["appearance"]
    client.put(f"{base}/offside/bodies", json={"bodies": "none"})
    status = get()
    assert [c["kind"] for c in status["corrections"]] == ["bodies"]
    assert status["inputs"]["approach"] is None and status["automatic"]["inputs"]["approach"] == "appearance"
    scene = client.get(f"{base}/scene").json()["scene"]
    assert scene["bodies"] is None and scene["offside"] == status
    # Asked for by name, they are shown and measured on for that request only.
    assert client.get(f"{base}/scene?approach=appearance").json()["scene"]["offside"]["inputs"]["approach"] == "appearance"

    # The ball is a correction as well, and a stored scene keeps both estimates.
    client.put(f"{base}/selection/ball", json={"image": [236, 139]})
    stored = client.post(f"{base}/scene").json()["scene"]["offside"]
    assert [c["kind"] for c in stored["corrections"]] == ["ball", "bodies"]
    assert stored["result"]["line"]["complete"] and not stored["automatic"]["result"]["line"]["complete"]
    client.delete(f"{base}/selection")
    assert get()["automatic"] is None and client.get(f"{base}/scene/stored").json()["scene"]["offside"] == stored


@pytest.mark.skipif(FFMPEG is None, reason="ffmpeg is not on PATH")
def test_corrections_follow_the_same_people_when_detecting_again(client: TestClient) -> None:  # noqa: F811
    base, body = _ready(client)
    first = client.get(f"{base}/offside").json()
    second = first["inputs"]["opponents"][0]["key"]
    attacker = first["result"]["attackers"][0]["key"]
    image = next(p["image"] for p in body["selection"]["people"] if p["key"] == attacker)
    client.put(f"{base}/offside/second-last", json={"key": second})
    client.put(f"{base}/offside/parts/{attacker}", json={"part": "left foot", "image": image})
    # The boxes are found again under other names, a little to the side.
    client.detector.shift, client.detector.prefix = 1.0, "new"
    assert client.post(f"{base}/detection").status_code == 200 and client.post(f"{base}/teams").status_code == 200
    assert client.get(f"{base}/selection").json()["lost"] == 0
    choices = client.get(f"{base}/offside").json()["choices"]
    assert choices["second_last"] == second.replace("det", "new")
    assert [p["key"] for p in choices["parts"]] == [attacker.replace("det", "new")]


@pytest.mark.skipif(FFMPEG is None, reason="ffmpeg is not on PATH")
def test_unavailable(client: TestClient) -> None:  # noqa: F811
    incident, _ = _incident(client)
    status = client.get(f"/api/incidents/{incident['id']}/offside").json()
    assert status["state"] == "unavailable" and "Detect" in status["reason"]
    assert client.get("/api/incidents/inc_" + "0" * 32 + "/offside").status_code == 404

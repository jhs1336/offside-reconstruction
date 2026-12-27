"""Confirming what was found: what it counts for, and when it lapses. Over the
selection test's synthetic frame."""

from __future__ import annotations

import json

import pytest
from fastapi.testclient import TestClient

from backend.api.pipeline import PipelineStage, SuggestedMoment
from tests.integration.test_ground_positions_api import _points
from tests.integration.test_selection_api import _people, _ready
from tests.integration.test_teams_api import FFMPEG, _incident, client  # noqa: F401  (fixture)

pytestmark = pytest.mark.skipif(FFMPEG is None, reason="ffmpeg is not on PATH")


def test_the_pitch_is_confirmed_before_anyone_is_found_and_lapses_with_it(client: TestClient) -> None:  # noqa: F811
    incident, _ = _incident(client)
    base = f"/api/incidents/{incident['id']}"
    url = f"{base}/selection/confirmed"
    assert client.put(url, json={"what": "pitch"}).status_code == 409  # there is none
    client.put(f"{base}/calibration", json={"points": _points()})
    before = client.get(f"{base}/quality").json()
    body = client.put(url, json={"what": "pitch"}).json()
    assert body["state"] == "unavailable" and body["confirmed"] == {"pitch": "said"}
    # As good as certain to be the right pitch, it is relied on more.
    pitch = [next(f["score"] for s in q["stages"] if s["stage"] == "pitch" for f in s["factors"] if f["code"] == "by_hand")
             for q in (before, client.get(f"{base}/quality").json())]
    assert pitch[1] > pitch[0]
    # Everyone else needs people first.
    assert client.put(url, json={"what": "everyone"}).status_code == 409
    client.post(f"{base}/detection")
    client.post(f"{base}/teams")
    assert client.get(f"{base}/selection").json()["confirmed"] == {"pitch": "said"}
    assert client.delete(f"{url}/pitch").json()["confirmed"] == {}
    client.put(url, json={"what": "pitch"})
    # The same pitch saved again is the one that was confirmed; another is not.
    client.put(f"{base}/calibration", json={"points": _points()})
    assert client.get(f"{base}/selection").json()["confirmed"] == {"pitch": "said"}
    client.put(f"{base}/calibration", json={"points": _points()[:-1]})
    assert client.get(f"{base}/selection").json()["confirmed"] == {}


def test_a_pitch_from_as_few_marks_as_it_takes_is_not_for_the_eye(client: TestClient) -> None:  # noqa: F811
    incident, _ = _incident(client)
    base = f"/api/incidents/{incident['id']}"
    assert client.put(f"{base}/calibration", json={"points": _points()[:4]}).status_code == 200
    answer = client.put(f"{base}/selection/confirmed", json={"what": "pitch"})
    assert answer.status_code == 409 and "add a line or a corner" in answer.json()["detail"]


def _found_again(client: TestClient, base: str) -> None:  # noqa: F811
    """As by another model: the same people, at another time."""
    path = client.app.state.incident_store._folder(base.split("/")[-1]) / "detections.json"
    record = json.loads(path.read_text(encoding="utf-8"))
    path.write_text(json.dumps({**record, "created_at": "2026-12-24T10:00:00Z"}), encoding="utf-8")


def test_people_are_confirmed_in_the_team_they_have(client: TestClient) -> None:  # noqa: F811
    base, status = _ready(client)
    url = f"{base}/selection/confirmed"
    # Two of the defenders stand off the pitch here: these are the next.
    who, other = [o["key"] for o in client.get(f"{base}/offside").json()["inputs"]["opponents"]][:2]
    team = _people(status)[who]["team"]
    assert client.put(url, json={"what": "person", "key": "nobody"}).status_code == 404
    assert client.put(url, json={"what": "person", "key": "det_008"}).status_code == 409  # the referee
    line, quality = client.get(f"{base}/offside").json(), client.get(f"{base}/quality").json()
    body = client.put(url, json={"what": "person", "key": who}).json()
    assert _people(body)[who]["confirmed"] == "said" and _people(body)[other]["confirmed"] is None
    # Nothing of the calculation changes, and nothing counts as corrected.
    after = client.get(f"{base}/offside").json()
    assert after["corrections"] == [] and after["result"] == line["result"]
    now = client.get(f"{base}/quality").json()
    assert now["sound"] >= quality["sound"] and now["exact"] == quality["exact"]
    factors = {s["stage"]: s["factors"] for s in now["stages"]}
    assert next(f for f in factors["teams"] if f["key"] == who)["score"] == 1
    assert next(f for f in factors["people"] if f["key"] == who)["code"] == "by_hand"
    assert who not in {c["key"] for c in now["checks"]}
    # In another team it no longer holds; found again, it does.
    client.put(f"{base}/teams/members/{who}", json={"team": 1 - team})
    assert _people(client.get(f"{base}/selection").json())[who]["confirmed"] is None
    client.delete(f"{base}/teams/members/{who}")
    client.put(url, json={"what": "everyone"})
    _found_again(client, base)
    client.post(f"{base}/teams")
    body = client.get(f"{base}/selection").json()
    assert _people(body)[who]["confirmed"] == "said" and body["confirmed"] == {} and body["lost"] == 0
    assert _people(client.delete(f"{url}/person", params={"key": who}).json())[who]["confirmed"] is None


def test_whatever_lowers_the_score_and_can_be_seen_can_be_confirmed(client: TestClient) -> None:  # noqa: F811
    base, _ = _ready(client)
    client.put(f"{base}/selection/ball", json={"image": [236, 139]})

    def read() -> dict:
        return client.get(f"{base}/quality").json()

    body, pressed = read(), 0
    assert body["raises"]
    while body["raises"]:
        first = body["raises"][0]
        assert first["score"] > body["score"]
        if first["what"] == "unseen":
            count = client.get(f"{base}/offside").json()["inputs"]["hidden"]["count"]
            done = client.put(f"{base}/selection/opponents-out-of-view", json={"count": count})
        else:
            done = client.put(f"{base}/selection/confirmed", json={"what": first["what"], "key": first["key"]})
        assert done.status_code == 200
        after = read()
        # It does what it said, and is not offered again.
        assert after["score"] >= first["score"] - 1
        assert (first["what"], first["key"]) not in {(c["what"], c["key"]) for c in after["raises"]}
        body, pressed = after, pressed + 1
        assert pressed < 20


def test_everyone_found_settles_the_question(client: TestClient) -> None:  # noqa: F811
    base, _ = _ready(client)
    client.put(f"{base}/selection/ball", json={"image": [236, 139]})
    keys = [a["key"] for a in client.get(f"{base}/offside").json()["result"]["attackers"]]
    before = client.get(f"{base}/quality").json()
    body = client.put(f"{base}/selection/confirmed", json={"what": "everyone"}).json()
    assert body["confirmed"] == {"everyone": "said"} and client.get(f"{base}/quality").json()["sound"] >= before["sound"]
    assert all(c["what"] != "everyone" for k in keys for c in client.get(f"{base}/quality", params={"about": k}).json()["checks"])


def test_a_likelier_moment_widens_the_range_until_theirs_is_said_to_be_right(client: TestClient, monkeypatch) -> None:  # noqa: F811
    base, _ = _ready(client)
    before = client.get(f"{base}/offside").json()["result"]["attackers"]
    stage = PipelineStage(id="moment", state="improvable", reason="The nearest touch of the ball is 4 frames later.")
    other = SuggestedMoment(scan_id="s", touch_id="t", frame_index=4, offset=4, confidence=0.25)
    monkeypatch.setattr("backend.api.pipeline._moment", lambda videos, incident: (stage, other))
    wider = client.get(f"{base}/offside").json()["result"]["attackers"]
    assert all(b["uncertainty"]["range_m"] > a["uncertainty"]["range_m"] and b["margin_m"] == a["margin_m"] for a, b in zip(before, wider))
    # The scene shows the same.
    assert client.get(f"{base}/scene").json()["scene"]["offside"]["result"]["attackers"] == wider
    client.patch(f"{base}/workspace", json={"moment_kept": True})
    assert client.get(f"{base}/offside").json()["result"]["attackers"] == before

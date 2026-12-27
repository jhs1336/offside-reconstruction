"""Quality API: each stage's score from the saved records, and whether there is
enough to go on, over the selection test's synthetic frame."""

from __future__ import annotations

import pytest
from fastapi.testclient import TestClient

from tests.integration.test_ground_positions_api import _points, poses  # noqa: F401  (fixture)
from tests.integration.test_selection_api import _ready
from tests.integration.test_teams_api import FFMPEG, _incident, client  # noqa: F401  (fixture)

needs_ffmpeg = pytest.mark.skipif(FFMPEG is None, reason="ffmpeg is not on PATH")


def test_unknown_incident(client: TestClient) -> None:  # noqa: F811
    assert client.get("/api/incidents/inc_" + "0" * 32 + "/quality").status_code == 404


@needs_ffmpeg
def test_what_is_missing_is_said_before_there_is_an_answer(client: TestClient, poses) -> None:  # noqa: F811
    incident, _ = _incident(client)
    base = f"/api/incidents/{incident['id']}"

    def read() -> tuple[dict, dict]:
        body = client.get(f"{base}/quality").json()
        return body, {s["stage"]: s for s in body["stages"]}

    body, stages = read()
    assert body["verdict"] == "insufficient" and body["reasons"][0]["stage"] == "people" and body["about"] is None
    assert list(stages) == ["moment", "pitch", "people", "teams", "feet", "camera", "tracks", "places", "ball", "landmarks",
                            "bodies", "answer"]
    assert [k for k, s in stages.items() if s["score"] is not None] == ["moment"]
    assert client.post(f"{base}/detection").status_code == 200
    assert read()[0]["reasons"][0]["stage"] == "pitch"


@needs_ffmpeg
def test_the_verdict_follows_the_answer(client: TestClient) -> None:  # noqa: F811
    base, status = _ready(client)
    people = {p["key"]: p for p in status["selection"]["people"]}

    def read(**q) -> tuple[dict, dict]:
        body = client.get(f"{base}/quality", params=q).json()
        return body, {s["stage"]: s for s in body["stages"]}

    result = client.get(f"{base}/offside").json()["result"]
    body, stages = read()
    # No ball: nothing can be scored worse. The reconstruction is judged by what that does to the line.
    assert stages["ball"]["score"] == 0 and stages["ball"]["matters"]
    assert body["score"] <= min(body["exact"], body["sound"])
    withheld = all(a["doubts"] for a in result["attackers"])
    assert body["verdict"] == ("insufficient" if withheld else "limited" if body["score"] < 50 else "enough")
    assert abs(sum(x["share"] for x in body["losses"]) - 1) < 0.05
    assert [x["share"] for x in body["losses"]] == sorted((x["share"] for x in body["losses"]), reverse=True)
    for s in stages.values():
        values = [f["score"] for f in s["factors"]]
        assert values == sorted(values) and s["score"] == (round(100 * values[0]) if values else None)
    # It is judged by all of them, whoever is asked about: only the questions are theirs.
    other, line = result["attackers"][-1]["key"], result["line"]["key"]
    for a in result["attackers"]:
        theirs = read(about=a["key"])[0]
        assert theirs["about"] == a["key"] and {**theirs, "about": None, "checks": []} == {**body, "about": None, "checks": []}
        assert not (a["doubts"] and theirs["checks"])
    nearest = min(result["attackers"], key=lambda a: abs(a["margin_m"]))["key"]
    # An attacker is before the user's eyes: who they are is not in question, only where.
    assert line in {f["key"] for f in stages["teams"]["factors"]} and nearest not in {f["key"] for f in stages["teams"]["factors"]}
    assert {nearest, line} <= {f["key"] for f in stages["feet"]["factors"]}
    assert "attack" not in {x["code"] for x in body["losses"]}
    assert read(about="nobody")[0]["about"] in people
    # A defender nobody saw would only put someone who is onside further onside.
    for a in result["attackers"]:
        asked = {x["what"] for x in read(about=a["key"])[0]["checks"]}
        assert a["margin_m"] >= -a["uncertainty"]["range_m"] or not asked & {"everyone", "unseen"}

    # A ball placed by hand counts as found; a team set by hand is certain, or confirmed.
    client.put(f"{base}/selection/ball", json={"image": [236, 139]})
    client.put(f"{base}/teams/members/{line}", json={"team": people[line]["team"]})
    _, stages = read(about=other)
    assert {f["code"] for f in stages["ball"]["factors"]} >= {"by_hand"}
    assert next(f for f in stages["teams"]["factors"] if f["key"] == line)["score"] == 1
    # Naming the second-last opponent settles who sets the line: nobody else's mistakes count.
    before = read(about=other)[0]
    assert client.put(f"{base}/offside/second-last", json={"key": line}).status_code == 200
    after = read(about=other)[0]
    assert not {x["code"] for x in after["losses"]} & {"missed", "unseen", "person"} and after["sound"] >= before["sound"]

"""What the user makes of an answer: going back to an earlier one, deciding,
the report of it, and a project's name and its place in the trash."""

from __future__ import annotations

import io
import json

import pytest
from fastapi.testclient import TestClient
from PIL import Image

from backend.api import report
from backend.api.project_store import is_named, plain_name
from tests.integration.test_ground_positions_api import _points, poses  # noqa: F401  (fixture)
from tests.integration.test_project_storage_api import UNKNOWN, _elsewhere, _export, _import, _reconstructed
from tests.integration.test_projects_api import _ended, api, incident  # noqa: F401
from tests.integration.test_teams_api import FFMPEG, client  # noqa: F401  (fixture)

pytestmark = pytest.mark.skipif(FFMPEG is None, reason="ffmpeg is not on PATH")


def _history(api: TestClient, base: str) -> list[dict]:  # noqa: F811
    return api.get(f"{base}/offside/history").json()


def _by_hand(api: TestClient, base: str) -> dict:  # noqa: F811
    """Everything the user can set, as it counts."""
    selection = api.get(f"{base}/selection").json()["selection"]
    return {"people": sorted((p["key"], p["class_name"], p["team"], p["team_source"]) for p in selection["people"]),
            "roles": sorted((m["key"], m["role"], m["source"]) for m in selection["members"]),
            "attack": selection["attack"]["direction"], "choices": api.get(f"{base}/offside").json()["choices"],
            "pitch": api.get(f"{base}/calibration").json()["homography_pitch_to_image"]}


# --- going back -----------------------------------------------------------------------


def test_an_earlier_answer_can_be_gone_back_to_and_left_again(api: TestClient, incident: dict) -> None:  # noqa: F811
    _reconstructed(api, incident)
    base = f"/api/incidents/{incident['id']}"
    assert api.post(f"{base}/teams").status_code == 200
    first_answer, first = api.get(f"{base}/offside").json(), _by_hand(api, base)
    attacker = first_answer["result"]["attackers"][0]["key"]
    line = first_answer["result"]["line"]["world_x_m"]
    api.put(f"{base}/offside/boundary", json={"x_m": round(line + 1, 2)})
    api.get(f"{base}/offside")
    # Someone in the other team, someone a referee, a player added, all before the next answer.
    others = [p["key"] for p in api.get(f"{base}/selection").json()["selection"]["people"] if p["key"] != attacker]
    team = next(p["team"] for p in api.get(f"{base}/selection").json()["selection"]["people"] if p["key"] == others[0])
    api.put(f"{base}/teams/members/{others[0]}", json={"team": 1 - (team or 0)})
    api.put(f"{base}/detection/detections/{others[1]}/role", json={"class_name": "referee"})
    api.post(f"{base}/teams")
    api.post(f"{base}/selection/people", json={"image": [300, 200], "team": 0})
    second, before = _by_hand(api, base), _history(api, base)
    assert second != first and second["choices"]["boundary_x_m"] is not None
    # A referee puts the bodies out of date, so what was set since the line is not written down yet.
    assert [a["corrected"] for a in before] == ["other", "other"]

    start = before[-1]
    done = api.post(f"{base}/offside/history/{start['number']}/return")
    assert done.status_code == 200, done.text
    assert done.json() == {"changed": ["people", "teams", "selection"], "lost": 0}
    assert _by_hand(api, base) == first
    # Making someone a referee put the bodies out of date; back to a player, they are theirs again.
    answer = api.get(f"{base}/offside").json()
    assert answer["result"] == first_answer["result"] and answer["corrections"] == []
    now = _history(api, base)
    assert now[0]["back_to"] == start["made_at"] and now[0]["current"] and now[0]["corrected"] == "same"
    # It was before it was left: nothing is lost.
    assert [a["number"] for a in now[2:]] == [a["number"] for a in before] and now[1]["corrected"] == "other"
    assert now[-1]["corrected"] == "same"
    # Going to the same again changes nothing, and is not a step.
    assert api.post(f"{base}/offside/history/{start['number']}/return").json() == {"changed": [], "lost": 0}
    assert len(_history(api, base)) == len(now)

    # And back again to what was left.
    left = now[1]
    # Another backend numbers them otherwise: when it was given counts, if that is said.
    at = {"made_at": left["made_at"]}
    assert api.post(f"{base}/offside/history/{left['number']}/return", params={"made_at": "2020-01-01T00:00:00Z"}).status_code == 404
    assert api.post(f"{base}/offside/history/{start['number']}/return", params=at).json()["changed"] == ["people", "teams", "selection"]
    assert _by_hand(api, base) == second
    # The next answer written down came of that; the one after it did not.
    api.put(f"{base}/offside/bodies", json={"bodies": "none"})
    assert _history(api, base)[0]["back_to"] == left["made_at"]
    api.put(f"{base}/offside/boundary", json={"x_m": round(line + 2, 2)})
    assert _history(api, base)[0]["back_to"] is None


def test_going_back_takes_the_pitch_along(api: TestClient, incident: dict) -> None:  # noqa: F811
    url, base = _reconstructed(api, incident), f"/api/incidents/{incident['id']}"
    line = api.get(f"{base}/offside").json()["result"]["line"]["world_x_m"]
    api.put(f"{base}/selection/confirmed", json={"what": "pitch"})
    api.put(f"{base}/offside/boundary", json={"x_m": round(line + 1, 2)})
    was, pitch = api.get(f"{base}/offside").json(), api.get(f"{base}/calibration").json()
    points = [{**p, "u": p["u"] + 4} for p in _points()]
    assert _ended(api, api.post(f"{url}/calibration", json={"points": points}))["state"] == "done"
    # Not rebuilt yet: no answer of its own, and still nothing of it is lost.
    moved = api.get(f"{base}/calibration").json()
    assert api.get(f"{base}/selection").json()["confirmed"] == {}
    number = next(a["number"] for a in _history(api, base) if a["line_set_by"] == "user")
    assert api.post(f"{base}/offside/history/{number}/return").json()["changed"] == ["pitch"]
    back = api.get(f"{base}/calibration").json()
    assert back["homography_pitch_to_image"] == pitch["homography_pitch_to_image"] and back["points"] == pitch["points"]
    assert api.get(f"{base}/selection").json()["confirmed"] == {"pitch": "said"}
    # The line stays where it was put on that pitch. The bodies are made for it again.
    assert api.get(f"{base}/offside").json()["choices"] == was["choices"]
    assert api.get(f"{base}/bodies?approach=hybrid").json()["state"] == "stale"
    assert _ended(api, api.post(f"{url}/reconstruction"))["state"] == "done"
    assert api.get(f"{base}/offside").json()["result"] == was["result"]
    now, left, *_ = _history(api, base)
    assert now["back_to"] and left["approach"] is None
    assert api.post(f"{base}/offside/history/{left['number']}/return").json()["changed"] == ["pitch"]
    assert api.get(f"{base}/calibration").json()["homography_pitch_to_image"] == moved["homography_pitch_to_image"]


def test_what_cannot_be_put_back_changes_nothing(api: TestClient, incident: dict, monkeypatch) -> None:  # noqa: F811
    from backend.api import corrections

    _reconstructed(api, incident)
    base = f"/api/incidents/{incident['id']}"
    line = api.get(f"{base}/offside").json()["result"]["line"]["world_x_m"]
    key = api.get(f"{base}/selection").json()["selection"]["people"][0]["key"]
    assert api.put(f"{base}/offside/boundary", json={"x_m": round(line + 1, 2)}).status_code == 200
    api.put(f"{base}/detection/detections/{key}/role", json={"class_name": "referee"})
    first = _history(api, base)[-1]["number"]
    database = api.app.state.answer_history.database

    folder = api.app.state.incident_store.root / incident["id"]
    before = {p.name: p.read_bytes() for p in folder.iterdir()}
    with monkeypatch.context() as m:
        m.setattr(corrections, "_put_selection", lambda *a: (_ for _ in ()).throw(RuntimeError("the disk is full")))
        with pytest.raises(RuntimeError):
            api.post(f"{base}/offside/history/{first}/return")
    assert {p.name: p.read_bytes() for p in folder.iterdir()} == before
    assert api.post(f"{base}/offside/history/999999/return").status_code == 404
    assert api.post(f"/api/incidents/{UNKNOWN}/offside/history/{first}/return").status_code == 404
    # An answer from before corrections were kept with it.
    with database.changing() as db:
        db.execute("UPDATE answer_history SET corrections = NULL WHERE number = ?", (first,))
    assert _history(api, base)[-1]["corrected"] == "unknown"
    assert api.post(f"{base}/offside/history/{first}/return").status_code == 409


# --- deciding -------------------------------------------------------------------------


def test_a_decision_is_kept_beside_the_answer(api: TestClient, incident: dict) -> None:  # noqa: F811
    url, base = _reconstructed(api, incident), f"/api/incidents/{incident['id']}"
    answer = api.get(f"{base}/offside").json()
    a, line = answer["result"]["attackers"][0], answer["result"]["line"]
    assert api.get(f"{base}/verdict").json() == {"verdict": None, "now": None, "changed": False}
    assert api.put(f"{base}/verdict", json={"decision": "offside", "about": "det_999"}).status_code == 409
    assert api.put(f"{base}/verdict", json={"decision": "goal", "about": a["key"]}).status_code == 422
    made = api.put(f"{base}/verdict", json={"decision": "offside", "note": " Clear. ", "about": a["key"]}).json()
    assert made["verdict"]["note"] == "Clear." and made["verdict"]["answer"]["margin_m"] == a["margin_m"]
    assert not made["changed"] and api.get(f"{base}/verdict").json() == made
    assert api.get("/api/incidents").json()[0]["decision"] == "offside"
    # Deciding changes no answer, and another answer leaves the decision as it was.
    assert api.get(f"{base}/offside").json() == answer
    api.put(f"{base}/offside/boundary", json={"x_m": round(line["world_x_m"] + 1, 2)})
    later = api.get(f"{base}/verdict").json()
    assert later["changed"] and later["verdict"] == made["verdict"]
    assert abs(later["now"]["margin_m"] - a["margin_m"]) == pytest.approx(1, abs=0.02)
    # It goes with the project, and with whoever it is about.
    copied = _import(api, _export(api, url)).json()
    assert api.get(f"/api/incidents/{copied['incident_id']}/verdict").json()["verdict"]["note"] == "Clear."
    api.detector.shift, api.detector.prefix = 3.0, "new"
    api.post(f"{base}/detection")
    assert api.get(f"{base}/verdict").json()["verdict"]["answer"]["key"] == a["key"].replace("det", "new")
    assert api.delete(f"{base}/verdict").json()["verdict"] is None
    assert api.get(f"{base}/verdict").json()["verdict"] is None and api.delete(f"{base}/verdict").status_code == 200
    assert api.get(f"/api/incidents/{UNKNOWN}/verdict").status_code == 404


def _png(size=(640, 360)) -> bytes:
    out = io.BytesIO()
    Image.new("RGB", size, "green").save(out, "PNG")
    return out.getvalue()


def test_the_report_says_what_was_decided(api: TestClient, incident: dict, monkeypatch) -> None:  # noqa: F811
    url, base = _reconstructed(api, incident), f"/api/incidents/{incident['id']}"
    answer = api.get(f"{base}/offside").json()
    a, line = answer["result"]["attackers"][0], answer["result"]["line"]
    pictures = {"footage": ("f.png", _png()), "scene": ("s.png", _png((500, 400)))}
    assert api.post(f"{base}/report", files=pictures).status_code == 409  # nothing is decided
    api.put(f"{base}/offside/boundary", json={"x_m": round(line["world_x_m"] + 1, 2)})
    api.put(f"{base}/verdict", json={"decision": "unclear", "note": "Too close for $me$.", "about": a["key"]})
    api.patch(url, json={"name": "Cup final"})
    seen, draw = [], report.draw
    monkeypatch.setattr(report, "draw", lambda page, *pictures: seen.append((page, pictures)) or draw(page, *pictures))
    made = api.post(f"{base}/report", files=pictures, data={"names": json.dumps({a["key"]: "Müller 李"})})
    assert made.status_code == 200, made.text
    assert made.headers["content-type"] == "application/pdf" and made.content.startswith(b"%PDF")
    assert made.content.count(b"/Type /Page\n") + made.content.count(b"/Type /Page ") == 1
    page, (footage, scene) = seen[0]
    assert (page.title, page.who, page.decision, page.note) == ("Cup final", "Müller 李", "unclear", "Too close for $me$.")
    assert page.corrections == ["The line was moved."] and dict(page.facts)["The line is set by"] == "placed by hand"
    assert dict(page.facts)["Without corrections"].startswith(report.signed(a["margin_m"]))
    assert footage.size == (640, 360) and scene.size == (500, 400)
    # Without the 3D it is a report too. What is not a picture is refused.
    assert api.post(f"{base}/report", files={"footage": pictures["footage"]}).status_code == 200
    assert api.post(f"{base}/report", files={"footage": ("f.png", b"nope")}).status_code == 422
    assert api.post(f"{base}/report", files=pictures, data={"names": "[]"}).status_code == 422
    # Once the answer is another, it has to be decided again.
    api.put(f"{base}/offside/boundary", json={"x_m": round(line["world_x_m"] + 2, 2)})
    assert api.post(f"{base}/report", files=pictures).status_code == 409


def test_a_page_has_room_for_whatever_is_said() -> None:
    page = report.Page(
        title="A name " * 40, where="w " * 200, decided="Decided 1 May 2026, 10:00", decision="onside", who="x" * 300,
        margin="4.2 m", range_and_side="behind the line, ±1.2 m", note="word " * 400 + "y" * 500,
        facts=[(f"Fact {i}", "value " * 30) for i in range(8)], corrections=["Undone: " * 40] * 30)
    for size in ((1920, 1080), (400, 1200), (3000, 300)):
        figure = report.draw(page, Image.new("RGB", (1280, 720)), Image.new("RGB", size))
        from matplotlib.backends.backend_agg import FigureCanvasAgg

        renderer = FigureCanvasAgg(figure).get_renderer()
        for thing in [*figure.texts, *figure.axes]:
            box = thing.get_window_extent(renderer).transformed(figure.transFigure.inverted())
            assert box.x0 >= 0.06 and box.x1 <= 0.94 and box.y0 >= 0.02 and box.y1 <= 0.97, (size, thing)
        footage, scene = (a.get_position() for a in figure.axes)
        assert footage.height > 0.1 and scene.width > 0.05 and scene.y1 < footage.y0


@pytest.mark.parametrize("m, said, signed, pm", [(0.004, "0 cm", "0 cm", "±1 cm"), (1.294, "129 cm", "+129 cm", "±130 cm"),
                                                 (-0.05, "5 cm", "−5 cm", None), (5.84, "5.8 m", "+5.8 m", "±5.9 m")])
def test_distances_are_said_as_in_the_app(m: float, said: str, signed: str, pm: str | None) -> None:
    assert report.distance(m) == said and report.signed(m) == signed and (pm is None or report.plus_minus(m) == pm)


# --- a project's name, and the trash --------------------------------------------------


def test_a_project_is_called_what_the_user_says(api: TestClient, incident: dict) -> None:  # noqa: F811
    made = api.post("/api/projects", json={"incident_id": incident["id"]}).json()
    url, plain = f"/api/projects/{made['id']}", made["name"]
    assert not is_named(plain) and is_named(f"{plain} (copy)") and plain == plain_name("clip.mkv", incident["timing"]["time_s"])
    assert api.get("/api/incidents").json()[0]["name"] is None
    assert api.patch(url, json={"name": "  Cup final "}).json()["name"] == "Cup final"
    assert api.get("/api/incidents").json()[0]["name"] == "Cup final" and api.get(url).json()["name"] == "Cup final"
    for nothing in (None, "  "):
        assert api.patch(url, json={"name": nothing}).json()["name"] == plain
    assert api.get("/api/incidents").json()[0]["name"] is None
    assert api.patch(url, json={"name": "x" * 201}).status_code == 422
    assert api.patch(f"/api/projects/prj_{'0' * 32}", json={"name": "x"}).status_code == 404


def test_what_is_deleted_comes_back_as_it_was(api: TestClient, incident: dict) -> None:  # noqa: F811
    url, base = _reconstructed(api, incident), f"/api/incidents/{incident['id']}"
    api.patch(url, json={"name": "Cup final"})
    answers, project = _history(api, base), api.get(url).json()
    gone = api.delete(url).json()
    assert gone["name"] == "Cup final" and gone["incident_id"] == incident["id"] and gone["size_bytes"] > 0
    assert api.get("/api/incidents").json() == [] and api.get(url).status_code == 404
    assert api.get("/api/projects/deleted").json() == [gone]
    assert api.post(f"/api/projects/deleted/{gone['id']}/restore").json() == []
    assert api.get("/api/projects/deleted").json() == [] and _history(api, base) == answers
    assert api.get(url).json() == project
    assert api.post(f"/api/projects/deleted/{gone['id']}/restore").status_code == 404
    # For good.
    api.patch(url, json={"name": None})
    gone = api.delete(url).json()
    assert gone["name"] == "clip, 0:00.24"
    assert api.delete(f"/api/projects/deleted/{gone['id']}").json() == []
    assert api.get("/api/projects/deleted").json() == [] and api.delete(f"/api/projects/deleted/{gone['id']}").status_code == 404
    assert not api.app.state.answer_history.list(incident["id"])
    assert (api.media_root / "clip.mkv").is_file()

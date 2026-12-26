"""Making again what a replaced model made, over the project test's stand-ins."""

from __future__ import annotations

import pytest
from fastapi.testclient import TestClient

from backend.api import model_versions
from backend.api.model_use import ModelUse
from tests.integration.test_ground_positions_api import poses  # noqa: F401  (fixture)
from tests.integration.test_project_storage_api import _reconstructed
from tests.integration.test_projects_api import _ended, api, incident  # noqa: F401
from tests.integration.test_teams_api import FFMPEG, client  # noqa: F401  (fixture)

pytestmark = pytest.mark.skipif(FFMPEG is None, reason="ffmpeg is not on PATH")


def _use_models(monkeypatch, api: TestClient, incident: dict, **replaced: str) -> None:  # noqa: F811
    """The models in use: those that made what there is, but for ``replaced``."""
    store, made = api.app.state.incident_store, {}

    def now(state) -> dict:
        nonlocal made
        made = made or model_versions.made_with(store, incident["id"])
        return {stage: [ModelUse(part=m.part, weights=replaced.get(stage, m.weights), version=m.version) for m in models]
                for stage, models in made.items()}

    monkeypatch.setattr(model_versions, "now", now)


def _states(api: TestClient, base: str) -> dict:  # noqa: F811
    return {s["id"]: s["models_state"] for s in api.get(f"{base}/pipeline").json()["stages"] if s["models_state"]}


def test_only_what_a_replaced_model_made_is_made_again(api: TestClient, incident: dict, monkeypatch) -> None:  # noqa: F811
    url, base = _reconstructed(api, incident), f"/api/incidents/{incident['id']}"
    before = api.get(f"{base}/offside").json()
    line = before["result"]["line"]["world_x_m"]
    api.put(f"{base}/offside/boundary", json={"x_m": round(line + 1, 2)})
    was = {part: api.get(f"{base}/{part}").json() for part in ("detection", "calibration", "selection")}

    _use_models(monkeypatch, api, incident)
    assert "replaced" not in _states(api, base).values() and api.get("/api/models/replaced").json() == []
    assert api.post(f"{url}/refresh").status_code == 409  # there is nothing to do

    _use_models(monkeypatch, api, incident, landmarks="a new one")
    assert _states(api, base)["landmarks"] == "replaced"
    assert api.get("/api/models/replaced").json() == [{"incident_id": incident["id"], "replaced": ["landmarks"]}]
    job = _ended(api, api.post(f"{url}/refresh"))
    assert (job["kind"], job["state"], job["error"]) == ("refresh", "done", None)
    # The others looked whether they were out of date, and were not.
    assert [s["id"] for s in job["stages"] if s["id"]] == ["landmarks", "bodies"]
    assert was == {part: api.get(f"{base}/{part}").json() for part in was}
    answer = api.get(f"{base}/offside").json()
    assert answer["choices"]["boundary_x_m"] == round(line + 1, 2)
    assert api.get(f"{base}/bodies?approach=hybrid").json()["state"] == "current"


def test_new_people_are_followed_through_everything(api: TestClient, incident: dict, monkeypatch) -> None:  # noqa: F811
    url, base = _reconstructed(api, incident), f"/api/incidents/{incident['id']}"
    api.patch(f"{base}/workspace", json={"names": {"det_001": "Müller"}})
    api.detector.shift, api.detector.prefix = 3.0, "new"
    _use_models(monkeypatch, api, incident, people="a new one")
    job = _ended(api, api.post(f"{url}/refresh"))
    assert job["state"] == "done", job["error"]
    assert [s["id"] for s in job["stages"]] == ["people", "teams", "feet", "landmarks", "bodies"]
    assert api.get(f"{base}/workspace").json()["names"] == {"new_001": "Müller"}
    assert api.get(f"{base}/bodies?approach=hybrid").json()["state"] == "current"
    history = api.get(f"{base}/offside/history").json()
    assert len(history) == 2 and history[0]["current"] and history[1]["corrected"] == "same"


def test_nothing_else_is_started_meanwhile(api: TestClient, incident: dict, monkeypatch) -> None:  # noqa: F811
    import threading

    url = _reconstructed(api, incident)
    _use_models(monkeypatch, api, incident, people="a new one")
    go, started, detect = threading.Event(), threading.Event(), api.detector.detect

    def slow(*args, **kwargs):
        started.set()
        assert go.wait(30)
        return detect(*args, **kwargs)

    monkeypatch.setattr(api.detector, "detect", slow)
    job = api.post(f"{url}/refresh")
    try:
        assert started.wait(10)
        assert api.post(f"{url}/detection").status_code == 409 == api.post(f"{url}/reconstruction").status_code
        assert api.post(f"{url}/refresh").status_code in (202, 409) and api.delete(url).status_code == 409
    finally:
        go.set()
    assert _ended(api, job)["state"] == "done"


def test_the_pitch_is_asked_for_as_before() -> None:
    from types import SimpleNamespace as N

    from backend.api.projects import _same_pitch_again
    from backend.vision.calibration import PitchDimensions

    asked = _same_pitch_again(N(
        dimensions=PitchDimensions(width=70), automatic=N(ends="swapped_by_user"),
        points=[N(landmark_id="p", u=1.0, v=2.0, x=0, z=0)], lines=[N(line_id="l", u1=1.0, v1=2.0, u2=3.0, v2=4.0, x1=0)]))
    assert asked.method == "automatic" and asked.swap_ends and asked.dimensions.width == 70
    assert asked.points[0].landmark_id == "p" and asked.lines[0].u2 == 3.0

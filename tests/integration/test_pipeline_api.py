"""Pipeline API: what an incident has, what is out of date and what would
better it. Over the selection test's synthetic frame."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient

from backend.api import pipeline
from backend.api import selection as selection_api
from backend.api.bodies import BodyService
from backend.api.incident_store import now_utc
from backend.api.main import app
from backend.api.pass_scan_models import PassScanRecord, PassScanRequest
from backend.api.video_store import VideoStore, new_scan_id
from backend.vision.passes.models import ScanChunk, TouchRecord
from tests.integration.test_bodies_api import BoxModel
from tests.integration.test_calibration_api import _automatic, _camera_points, _store_track
from tests.integration.test_calibration_api import _incident as _pitch_incident
from tests.integration.test_calibration_api import client as pitch_client  # noqa: F401  (fixture)
from tests.integration.test_ground_positions_api import _points, poses  # noqa: F401  (fixture)
from tests.integration.test_teams_api import FFMPEG, _incident, client  # noqa: F401  (fixture)

needs_ffmpeg = pytest.mark.skipif(FFMPEG is None, reason="ffmpeg is not on PATH")


@pytest.fixture(autouse=True)
def _own_videos(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("OFFSIDE_VIDEOS_DIR", str(tmp_path / "videos"))


def _stages(client: TestClient, base: str) -> dict[str, dict]:  # noqa: F811
    response = client.get(f"{base}/pipeline")
    assert response.status_code == 200, response.text
    return {s["id"]: s for s in response.json()["stages"]}


def _states(client: TestClient, base: str) -> dict[str, str]:  # noqa: F811
    return {k: s["state"] for k, s in _stages(client, base).items()}


def test_unknown_incident() -> None:
    with TestClient(app) as c:
        assert c.get("/api/incidents/inc_" + "0" * 32 + "/pipeline").status_code == 404


@needs_ffmpeg
def test_each_stage_waits_for_what_it_needs(client: TestClient, poses) -> None:  # noqa: F811
    incident, _ = _incident(client)
    base = f"/api/incidents/{incident['id']}"
    stages = _stages(client, base)
    assert list(stages) == ["moment", "pitch", "people", "teams", "feet", "camera", "tracks", "places", "ball",
                            "landmarks", "bodies"]
    assert {s["state"] for s in stages.values()} == {"missing"}
    assert stages["bodies"]["needs"] == ["people", "pitch"] and stages["places"]["needs"] == ["camera", "tracks"]
    assert stages["camera"]["needs"] == []

    for path in ("detection", "teams"):
        assert client.post(f"{base}/{path}").status_code == 200
    assert client.put(f"{base}/calibration", json={"points": _points()}).status_code == 200
    assert client.post(f"{base}/ground-positions").status_code == 200
    states = _states(client, base)
    assert [k for k, v in states.items() if v == "done"] == ["pitch", "people", "teams", "feet"]
    assert _stages(client, base)["bodies"]["needs"] == []

    # The same pitch saved again changes nothing.
    assert client.put(f"{base}/calibration", json={"points": _points()}).status_code == 200
    assert _states(client, base)["feet"] == "done"
    # The pitch changes: where people stand goes with it, who they are does not.
    assert client.put(f"{base}/calibration", json={"points": _points()[1:]}).status_code == 200
    states = _states(client, base)
    assert states["feet"] == "outdated" and states["people"] == states["teams"] == "done"
    # Someone's role changes: the teams are worked out again.
    client.put(f"{base}/detection/detections/det_008/role", json={"class_name": "player"})
    assert _states(client, base)["teams"] == "outdated"


@needs_ffmpeg
def test_a_part_the_user_can_correct_passes_on_its_warnings(client: TestClient) -> None:
    incident, _ = _incident(client)
    base = f"/api/incidents/{incident['id']}"
    assert all(s["warnings"] == [] for s in _stages(client, base).values())

    assert client.post(f"{base}/detection").status_code == 200
    store = app.state.incident_store
    record = store.get_detections(incident["id"])
    warned = record.model_copy(update={"result": record.result.model_copy(update={"warnings": ["No roles.", "No roles."]})})
    store.save_detections(warned, b"")
    assert _stages(client, base)["people"]["warnings"] == ["No roles."]


@needs_ffmpeg
def test_bodies_made_before_a_jump_was_known(client: TestClient, poses, monkeypatch) -> None:  # noqa: F811
    incident, _ = _incident(client)
    base = f"/api/incidents/{incident['id']}"
    client.post(f"{base}/detection")
    client.put(f"{base}/calibration", json={"points": _points()})
    client.post(f"{base}/teams")
    client.post(f"{base}/ground-positions")
    app.state.bodies = BodyService(factory=BoxModel)
    assert client.post(f"{base}/bodies").status_code == 200
    stage = _stages(client, base)["bodies"]
    assert stage["state"] == "improvable" and "head, hands and feet" in stage["reason"]

    # Made with landmarks: nothing left to better.
    store = app.state.incident_store
    record = store.get_bodies(incident["id"], "appearance")
    mesh = store.bodies_mesh_path(incident["id"], "appearance").read_bytes()
    store.save_bodies(record.model_copy(update={"landmarks_created_at": now_utc()}), mesh)
    assert _stages(client, base)["bodies"] | {"made_at": None} == {
        "id": "bodies", "state": "done", "reason": None, "needs": [], "people": [], "made_at": None, "warnings": [],
        "models": [{"part": "body", "weights": "none", "version": None}], "models_state": "replaced"}

    # The tracks then find det_004 half a metre up.
    ground = {p.id: p for p in store.get_ground_positions(incident["id"]).result.positions}
    up = ground["det_004"].model_copy(update={"airborne": True, "airborne_height_m": 0.5})
    monkeypatch.setattr(selection_api, "_tracked_ground", lambda ctx: {"det_004": up})
    stage = _stages(client, base)["bodies"]
    assert stage["state"] == "improvable" and stage["people"] == ["det_004"]
    assert stage["reason"] == "det_004 is in the air, which was not known when the bodies were made."
    # A jump too small to matter, and one whose height is not known, change nothing.
    for change in ({"airborne_height_m": 0.1}, {"airborne_height_m": None}):
        monkeypatch.setattr(selection_api, "_tracked_ground", lambda ctx, c=change: {
            "det_004": up.model_copy(update=c)})
        assert _states(client, base)["bodies"] == "done"


@needs_ffmpeg
def test_the_chosen_frame_is_checked_against_the_touches_found(client: TestClient) -> None:  # noqa: F811
    incident, video_id = _incident(client)
    base = f"/api/incidents/{incident['id']}"
    videos: VideoStore = app.state.video_store
    at = incident["timing"]["frame_index"]
    assert _states(client, base)["moment"] == "missing"

    def scan(*touches: tuple[int, float], first: int = 0, finished: bool = True) -> None:
        record = PassScanRecord(id=new_scan_id(), video_id=video_id, file_name="clip.mkv", created_at=now_utc(),
                                request=PassScanRequest(), first_frame_index=first, last_frame_index=11,
                                chunk_frames=750, done=[first], finished_at=now_utc() if finished else None)
        videos.save_scan(record)
        videos.save_chunk(video_id, record.id, ScanChunk(first_frame_index=first, last_frame_index=11, touches=[
            TouchRecord(id=f"t{f}", frame_index=f, contact_time=f, frame_source="trajectory", confidence=c,
                        shown=c >= 0.3, kind="pass") for f, c in touches]))

    scan((at - 3, 0.9), finished=False)
    scan((at + 4, 0.9), first=at)  # it does not reach far enough before the frame
    assert _states(client, base)["moment"] == "missing"
    scan()
    stage = _stages(client, base)["moment"]
    assert stage["state"] == "done" and "No touch" in stage["reason"]
    # An unlikely touch counts too: the user says there is a pass here.
    scan((at - 3, 0.1), (at + 5, 0.9))
    body = client.get(f"{base}/pipeline").json()
    assert body["stages"][0]["state"] == "improvable" and "3 frames earlier" in body["stages"][0]["reason"]
    assert body["suggested_moment"]["offset"] == -3 and body["suggested_moment"]["frame_index"] == at - 3
    # One frame off is as near as the detector can tell.
    scan((at + 1, 0.9))
    body = client.get(f"{base}/pipeline").json()
    assert body["stages"][0]["state"] == "done" and body["suggested_moment"] is None


@needs_ffmpeg
def test_a_weak_pitch_is_bettered_by_the_frames_around_it(pitch_client: TestClient) -> None:  # noqa: F811
    fake = _automatic(pitch_client, confidence="low")
    incident = _pitch_incident(pitch_client)
    base = f"/api/incidents/{incident['id']}"
    # The stand-in finds no camera of its own: it is given one a manual calibration recovered.
    assert pitch_client.put(f"{base}/calibration", json={"points": _camera_points()}).status_code == 200
    camera = app.state.incident_store.get_calibration(incident["id"]).camera
    assert camera is not None and camera.status == "ok" and _states(pitch_client, base)["pitch"] == "done"
    fit = fake._fit
    fake._fit = lambda *args: fit(*args).model_copy(update={"camera": camera})
    assert pitch_client.put(f"{base}/calibration", json={"method": "automatic", "points": []}).status_code == 200
    stage = _stages(pitch_client, base)["pitch"]
    assert stage["state"] == "improvable", stage

    # The camera followed from the frames around it alone: tried, and it did not win.
    saved = app.state.incident_store.get_calibration(incident["id"]).updated_at
    _store_track(pitch_client, incident, anchor="automatic", calibration_updated_at=saved)
    fake.track_wins = False
    pitch_client.put(f"{base}/calibration", json={"method": "automatic", "points": []})
    assert _states(pitch_client, base)["pitch"] == "done"
    # And when it does win.
    saved = app.state.incident_store.get_calibration(incident["id"]).updated_at
    _store_track(pitch_client, incident, anchor="automatic", calibration_updated_at=saved)
    fake.track_wins = True
    record = pitch_client.put(f"{base}/calibration", json={"method": "automatic", "points": []}).json()
    assert record["automatic"]["hypothesis"] == "track"
    assert _states(pitch_client, base)["pitch"] == "done"


def test_the_camera_is_followed_again_only_when_that_helps(monkeypatch) -> None:
    def state(problem, *, stale=False, use_saved=True, status="ok") -> str:
        record = SimpleNamespace(created_at=now_utc(), request=SimpleNamespace(use_saved=use_saved),
                                 track=SimpleNamespace(status=status, position_m=(0, 0, 0)))
        monkeypatch.setattr(selection_api, "_track_record", lambda *_: record)
        monkeypatch.setattr(pipeline, "camera_stale", lambda *_: stale)
        store = SimpleNamespace(get_camera_track=None)
        return pipeline._camera(store, "inc", SimpleNamespace(track_problem=problem, track_note="It is off.")).state

    # The pitch was saved since, but the two agree at the frame.
    assert state(None, stale=True) == "done"
    assert state("camera_off", stale=True) == "outdated"
    assert state("camera_off", use_saved=False) == "outdated"
    # Followed from this very pitch: again would give the same.
    assert state("camera_off") == "failed" and state("unreached") == "failed"
    # The pitch is what has to be fitted again.
    assert state("pitch_off") == "done" and state("no_camera") == "done"
    assert state(None, status="failed") == "failed" and state(None, status="failed", stale=True) == "outdated"

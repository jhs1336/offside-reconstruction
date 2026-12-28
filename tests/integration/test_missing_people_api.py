"""Someone the frames around the incident's show and it does not: suggested,
added, or said not to be there. Over the selection test's synthetic frame."""

from __future__ import annotations

import pytest
from fastapi.testclient import TestClient

from tests.integration.test_selection_api import _people, _ready
from tests.integration.test_teams_api import FFMPEG, client  # noqa: F401  (fixture)

pytestmark = pytest.mark.skipif(FFMPEG is None, reason="ffmpeg is not on PATH")

GONE = "det_002"


def _follow(incident_id: str, base_client: TestClient, faint: float | None = None) -> None:
    """Everyone tracked standing still for a second either side. In the
    incident's frame ``GONE`` is not detected, or with the score ``faint``."""
    from backend.api.incident_store import now_utc
    from backend.api.player_tracking_models import PlayerTrackRecord, PlayerTrackRequest
    from backend.vision.tracking.models import PlayerTracking, TrackerInfo, TrackObservation

    store, now = base_client.app.state.incident_store, now_utc()
    record = store.get_detections(incident_id)
    everyone = [*record.result.detections, *(d for d in record.result.closer if d.id == GONE)]
    here = store.get_calibration(incident_id).frame.frame_index
    weak = {"confidence": faint, "class_scores": {"player": faint}} if faint is not None else {}
    left = [d.model_copy(update=weak) if d.id == GONE else d for d in everyone if faint is not None or d.id != GONE]
    store.save_detections(record.model_copy(update={"result": record.result.model_copy(update={"detections": left})}), b"")

    store.save_player_tracks(PlayerTrackRecord(
        incident_id=incident_id, created_at=now, video_id="vid_x", request=PlayerTrackRequest(video_id="vid_x"),
        incident_frame_index=here, result=PlayerTracking(
            created_at=now, tracker=TrackerInfo(name="botsort", settings={}), detector=record.result.detector,
            width=480, height=200, frames=[], tracks=[], elapsed_s=0,
            observations=[TrackObservation(track_id=i, detection=d, frame_index=f, pts=f, time_s=f / 25)
                          for f in range(here - 3, here + 4) for i, d in enumerate(everyone)
                          if f != here or d.id != GONE or faint is not None])))


def test_someone_hidden_is_suggested_and_added_where_the_tracks_have_them(client: TestClient) -> None:  # noqa: F811
    base, before = _ready(client)
    was = _people(before)[GONE]
    assert before["missing"] == []
    _follow(base.split("/")[3], client)
    client.post(f"{base}/teams")
    body = client.get(f"{base}/selection").json()
    (m,) = body["missing"]
    assert (m["kind"], m["class_name"], m["detection_id"], m["before_frames"], m["after_frames"]) == ("hidden", "player", None, 1, 1)
    assert m["image"] == pytest.approx(was["image"]) and m["pitch_m"] == pytest.approx(was["pitch_m"])
    assert GONE not in _people(body)  # nobody is added by themselves
    after = client.post(f"{base}/selection/missing/{m['id']}").json()
    added = _people(after)["man_000"]
    assert after["missing"] == [] and added["pitch_m"] == pytest.approx(was["pitch_m"])
    assert added["uncertainty_m"] == m["uncertainty_m"] and added["method"] == "temporal"
    # Put somewhere else by hand, they stand where the user clicked.
    x, y = added["image"]
    moved = client.put(f"{base}/selection/members/man_000/placement", json={"image": [x + 5, y]}).json()
    assert _people(moved)["man_000"]["uncertainty_m"] is None and moved["missing"] == []
    # Taken out again, they are asked about again.
    assert len(client.delete(f"{base}/selection/people/man_000").json()["missing"]) == 1


def test_nobody_is_there_when_the_user_says_so(client: TestClient) -> None:  # noqa: F811
    base, _ = _ready(client)
    _follow(base.split("/")[3], client)
    (m,) = client.get(f"{base}/selection").json()["missing"]
    assert client.delete(f"{base}/selection/missing/miss_99").status_code == 404
    assert client.delete(f"{base}/selection/missing/{m['id']}").json()["missing"] == []
    assert len(client.delete(f"{base}/selection/not-there").json()["missing"]) == 1
    # So does saying that everyone has a label.
    assert client.put(f"{base}/selection/confirmed", json={"what": "everyone"}).json()["missing"] == []


def test_someone_faint_is_brought_in_as_what_they_were_taken_for(client: TestClient) -> None:  # noqa: F811
    base, _ = _ready(client)
    _follow(base.split("/")[3], client, faint=0.3)
    body = client.get(f"{base}/selection").json()
    (m,) = body["missing"]
    assert (m["kind"], m["detection_id"]) == ("faint", GONE) and GONE not in _people(body)
    assert client.post(f"{base}/selection/missing/{m['id']}").status_code == 409
    client.put(f"{base}/detection/detections/{GONE}/role", json={"class_name": "player"})
    body = client.get(f"{base}/selection").json()
    assert GONE in _people(body) and body["missing"] == []
    client.delete(f"{base}/detection/detections/{GONE}/role")
    assert GONE not in _people(client.get(f"{base}/selection").json())


def test_a_coach_beside_the_pitch_is_not_missing_from_it(client: TestClient) -> None:  # noqa: F811
    base, _ = _ready(client)
    _follow(base.split("/")[3], client)
    (m,) = client.get(f"{base}/selection").json()["missing"]
    # The same person followed on the grass this side of the near touchline.
    store = client.app.state.incident_store
    record = store.get_calibration(base.split("/")[3])
    narrow = record.dimensions.model_copy(update={"width": m["pitch_m"][1] - 3})
    store.save_calibration(record.model_copy(update={"dimensions": narrow}))
    assert client.get(f"{base}/selection").json()["missing"] == []


def test_whom_only_a_closer_look_found_is_suggested_when_they_are_a_player_on_the_pitch(client: TestClient) -> None:  # noqa: F811
    base, before = _ready(client)
    store = client.app.state.incident_store
    record = store.get_detections(base.split("/")[3])
    gone, referee, others = [], [], []
    for d in record.result.detections:
        (gone if d.id == GONE else referee if d.id == "det_008" else others).append(d)
    far = gone[0].model_copy(update={"id": "det_020", "box": gone[0].box.model_copy(update={"y_min": -90.0, "y_max": -10.0})})
    closer = [d.model_copy(update={"closer_look": True}) for d in (*gone, *referee, far)]
    store.save_detections(record.model_copy(update={"result": record.result.model_copy(update={"detections": others, "closer": closer})}), b"")
    body = client.get(f"{base}/selection").json()
    (m,) = body["missing"]  # without any tracks; not the referee, nor whoever is off the pitch
    assert (m["kind"], m["detection_id"]) == ("closer", GONE) and GONE not in _people(body)
    # The tracks ask for the same person only once, and make it surer.
    _follow(base.split("/")[3], client)
    (again,) = client.get(f"{base}/selection").json()["missing"]
    assert again["id"] == m["id"] and again["chance"] > m["chance"]
    client.put(f"{base}/detection/detections/{GONE}/role", json={"class_name": "player"})
    body = client.get(f"{base}/selection").json()
    assert GONE in _people(body) and _people(body)[GONE]["box"] is not None and body["missing"] == []

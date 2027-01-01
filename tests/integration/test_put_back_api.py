"""A player merged into whoever they stand behind comes back when the people have
been followed, with a body like anyone's, and never beside themselves. Over the
selection test's synthetic frame."""

from __future__ import annotations

import pytest
from fastapi.testclient import TestClient

from tests.integration.test_ground_positions_api import poses  # noqa: F401  (fixture)
from tests.integration.test_selection_api import _people, _ready
from tests.integration.test_teams_api import FFMPEG, client  # noqa: F401  (fixture)

pytestmark = pytest.mark.skipif(FFMPEG is None, reason="ffmpeg is not on PATH")

BEHIND, FRONT = "det_002", "det_020"


def _moved(d, dx: float, dy: float, **more):
    b = d.box
    return d.model_copy(update={"box": b.model_copy(update={
        "x_min": b.x_min + dx, "x_max": b.x_max + dx, "y_min": b.y_min + dy, "y_max": b.y_max + dy}), **more})


def _merge(incident_id: str, base_client: TestClient, score: float = 0.6, twice: bool = False):
    """``BEHIND`` merged into someone in front of them, and everyone followed for a
    second: both of them (``twice``: only the one in front) but in the frame itself.
    Returns the tracks, not saved."""
    from backend.api.incident_store import now_utc
    from backend.vision.tracking.models import PlayerTracking, TrackedFrame, TrackerInfo, TrackObservation

    store = base_client.app.state.incident_store
    record = store.get_detections(incident_id)
    here = store.get_calibration(incident_id).frame.frame_index
    gone = next(d for d in record.result.detections if d.id == BEHIND).model_copy(update={
        "confidence": score, "class_scores": {"player": score}})
    wide, tall = gone.box.x_max - gone.box.x_min, gone.box.y_max - gone.box.y_min
    front = _moved(gone, -0.35 * wide, 0.1 * tall, id=FRONT, confidence=0.9, class_scores={"player": 0.9}, mask=None, mask_source=None)
    others = [d for d in record.result.detections if d.id != BEHIND]
    store.save_detections(record.model_copy(update={"result": record.result.model_copy(update={
        "detections": [*others, front], "merged": [gone]})}), b"")
    people = [d for d in others if d.class_name != "ball"]
    observations = []
    for f in range(here - 5, here + 6):
        seen = [*enumerate(people), (50, front), *([(51, gone)] if f != here and not twice else [])]
        observations += [TrackObservation(track_id=i, detection=d, frame_index=f, pts=f, time_s=f / 25) for i, d in seen]
    return PlayerTracking(
        created_at=now_utc(), tracker=TrackerInfo(name="botsort", settings={}), detector=record.result.detector, width=480, height=200,
        tracks=[], elapsed_s=0, observations=observations,
        frames=[TrackedFrame(frame_index=f, pts=f, time_s=f / 25, detections=9, tracked=9, camera_motion=False, reset=False)
                for f in range(here - 5, here + 6)]), here


def _track(incident_id: str, base_client: TestClient, tracking, here: int) -> None:
    """As a tracking job ends."""
    from backend.api.incident_store import now_utc
    from backend.api.player_tracking_models import PlayerTrackRecord, PlayerTrackRequest
    from backend.api.put_back import after_tracking

    store = base_client.app.state.incident_store
    store.save_player_tracks(PlayerTrackRecord(
        incident_id=incident_id, created_at=now_utc(), video_id="vid_x", request=PlayerTrackRequest(video_id="vid_x"),
        incident_frame_index=here, result=after_tracking(store, incident_id, tracking, here)))


def _on_tracks(incident_id: str, base_client: TestClient, here: int) -> dict[str, int]:
    record = base_client.app.state.incident_store.get_player_tracks(incident_id)
    return {o.detection.id: o.track_id for o in record.result.at(here)}


def test_they_come_back_when_tracking_ends(client: TestClient, poses) -> None:  # noqa: F811
    base, _ = _ready(client, ground=True)
    incident = base.split("/")[3]
    tracking, here = _merge(incident, client)
    before = client.app.state.incident_store.get_detections(incident)
    _track(incident, client, tracking, here)
    after = client.app.state.incident_store.get_detections(incident)
    assert {d.id: d.put_back for d in after.result.detections if d.put_back} == {BEHIND: "tracks"} and after.result.merged == []
    # Their feet, landmarks and team are still to be found.
    assert after.created_at > before.created_at and after.corrected_at == before.corrected_at
    assert _on_tracks(incident, client, here)[BEHIND] == 51 and _on_tracks(incident, client, here)[FRONT] == 50
    body = client.get(f"{base}/selection").json()
    assert body["inputs"]["placement"] == "boxes" and body["missing"] == []
    assert {BEHIND, FRONT} <= set(_people(body))
    for part in ("teams", "ground-positions"):
        assert client.post(f"{base}/{part}").status_code == 200
    body = client.get(f"{base}/selection").json()
    assert body["inputs"]["placement"] == "ground_positions"
    # Nothing but a sliver of them is seen: their team is asked about, never taken for certain.
    assert _people(body)[BEHIND]["team"] is None or _people(body)[BEHIND]["team_uncertain"]
    # A second run finds nobody else, and they can be taken out like anyone.
    _track(incident, client, tracking, here)
    again = client.app.state.incident_store.get_detections(incident)
    assert again.created_at == after.created_at and len(again.result.detections) == len(after.result.detections)
    client.put(f"{base}/detection/detections/{BEHIND}/role", json={"class_name": "other_person"})
    body = client.get(f"{base}/selection").json()
    assert BEHIND not in _people(body) and body["missing"] == []


def test_one_person_found_twice_does_not(client: TestClient) -> None:  # noqa: F811
    base, _ = _ready(client)
    incident = base.split("/")[3]
    tracking, here = _merge(incident, client, twice=True)
    _track(incident, client, tracking, here)
    record = client.app.state.incident_store.get_detections(incident)
    assert [d.id for d in record.result.merged] == [BEHIND] and all(d.put_back is None for d in record.result.detections)
    assert client.get(f"{base}/selection").json()["missing"] == []


@pytest.mark.parametrize("said", ["everyone", "nobody", "by hand"])
def test_not_against_what_the_user_said(client: TestClient, said: str) -> None:  # noqa: F811
    base, _ = _ready(client)
    incident = base.split("/")[3]
    tracking, here = _merge(incident, client)
    store = client.app.state.incident_store
    gone = store.get_detections(incident).result.merged[0]
    if said == "everyone":
        assert client.put(f"{base}/selection/confirmed", json={"what": "everyone"}).status_code == 200
    elif said == "by hand":
        client.post(f"{base}/selection/people", json={"image": list(gone.box.bottom_centre), "team": 0})
    else:
        from backend.api.selection_models import NotThere, SelectionRecord

        store.save_selection(SelectionRecord(incident_id=incident, updated_at=store.get_detections(incident).created_at, not_there=[NotThere(box=gone.box)]))
    _track(incident, client, tracking, here)
    assert all(d.put_back is None for d in store.get_detections(incident).result.detections)
    assert client.get(f"{base}/selection").json()["missing"] == []


def test_someone_less_sure_is_suggested_with_their_own_box_and_joins_their_track(client: TestClient) -> None:  # noqa: F811
    base, _ = _ready(client)
    incident = base.split("/")[3]
    tracking, here = _merge(incident, client, score=0.2)
    _track(incident, client, tracking, here)
    client.post(f"{base}/teams")
    body = client.get(f"{base}/selection").json()
    (m,) = body["missing"]
    gone = client.app.state.incident_store.get_detections(incident).result.merged[0]
    assert (m["kind"], m["detection_id"]) == ("hidden", BEHIND) and m["box"] == gone.box.model_dump() and m["chance"] >= 0.87
    assert client.post(f"{base}/selection/missing/{m['id']}").status_code == 409  # they have an outline: by their role
    record = client.put(f"{base}/detection/detections/{BEHIND}/role", json={"class_name": "player"}).json()
    assert next(d for d in record["result"]["detections"] if d["id"] == BEHIND)["put_back"] == "user"
    assert _on_tracks(incident, client, here) .items() >= {BEHIND: 51, FRONT: 50}.items()
    body = client.get(f"{base}/selection").json()
    assert _people(body)[BEHIND]["box"] is not None and body["missing"] == []
    client.delete(f"{base}/detection/detections/{BEHIND}/role")
    assert BEHIND not in _on_tracks(incident, client, here)
    assert len(client.get(f"{base}/selection").json()["missing"]) == 1


def test_only_someone_hidden_costs_their_body_anything_more(client: TestClient) -> None:  # noqa: F811
    from backend.api import bodies, selection

    base, _ = _ready(client)
    incident = base.split("/")[3]
    store = client.app.state.incident_store

    class Untouched:
        def __getattr__(self, name: str):
            raise AssertionError(f"{name} was asked for")

    def helps(request):
        ctx = selection._ready(store, incident)
        return ctx, bodies._hidden_helps(request, store, incident, ctx, {d.id for d in ctx.people}, Untouched(), None, None, None)

    # Nobody is hidden: no model, video, cache or track is looked at.
    assert helps(Untouched())[1] == {}
    tracking, here = _merge(incident, client)
    _track(incident, client, tracking, here)
    # Someone is, and nothing more can be read of them: the frame itself has to do, and only for them.
    ctx, found = helps(Untouched())
    assert set(found) == {BEHIND} and found[BEHIND].known is None
    assert (found[BEHIND].cover is None) == all(d.mask is None for d in ctx.people if d.id == BEHIND or d.box.y_max > next(
        q for q in ctx.people if q.id == BEHIND).box.y_max)


@pytest.mark.parametrize("again", [False, True])
def test_the_detection_takes_the_place_of_whom_the_user_added(client: TestClient, again: bool) -> None:  # noqa: F811
    base, _ = _ready(client)
    incident = base.split("/")[3]
    tracking, here = _merge(incident, client, score=0.2)
    store = client.app.state.incident_store
    found = store.get_detections(incident)
    # Followed when the merged boxes were not kept yet: only a place was suggested, and added.
    store.save_detections(found.model_copy(update={"result": found.result.model_copy(update={"merged": []})}), b"")
    _track(incident, client, tracking, here)
    client.post(f"{base}/teams")
    (m,) = client.get(f"{base}/selection").json()["missing"]
    assert m["detection_id"] is None
    client.post(f"{base}/selection/missing/{m['id']}", json={"team": 1})
    client.put(f"{base}/selection/members/man_000/role", json={"role": "attacker"})
    assert client.patch(f"/api/incidents/{incident}/workspace", json={"names": {"man_000": "Alexis"}}).status_code == 200
    if again:  # the people are found again
        from backend.api import put_back

        result, instead = put_back.after_detecting(store, incident, here, found.result)
        store.save_detections(found.model_copy(update={"result": result, "created_at": put_back.now_utc()}), b"")
        assert put_back.take_over(store, incident, instead) == {"man_000": BEHIND}
        put_back.follow_on_tracks(store, incident)
    else:  # they are followed again
        store.save_detections(found, b"")
        _track(incident, client, tracking, here)
        assert store.get_workspace(incident).names == {BEHIND: "Alexis"}
    client.post(f"{base}/teams")
    body = client.get(f"{base}/selection").json()
    p = _people(body)[BEHIND]
    assert "man_000" not in _people(body) and body["missing"] == [] and p["box"] is not None
    assert (p["team"], p["team_source"], p["team_uncertain"]) == (1, "corrected", False)
    assert next(x for x in body["selection"]["members"] if x["key"] == BEHIND)["role"] == "attacker"
    assert _on_tracks(incident, client, here)[BEHIND] == 51


def test_whom_the_scan_had_it_for_when_nothing_was_followed_yet(client: TestClient) -> None:  # noqa: F811
    from backend.api.incident_models import CandidateReceiver, CandidateRecord

    base, body = _ready(client)
    store, incident = client.app.state.incident_store, base.split("/")[3]
    attack = body["selection"]["attack"]["team"]
    people = _people(body)
    passer = next(k for k, p in people.items() if p["team"] == attack)
    client.put(f"{base}/selection/members/{passer}/role", json={"role": "passer"})
    mate = next(k for k, p in people.items() if p["team"] == attack and k != passer)
    rival = next(k for k, p in people.items() if p["team"] == 1 - attack)

    def told(key: str, offset: int = 0) -> dict | None:
        b = people[key]["box"]
        record = store.get(incident)
        path = store.root / incident / "incident.json"
        path.write_text(record.model_copy(update={"candidate": CandidateRecord(
            scan_id="scan_x", touch_id="t1", suggested_frame_index=record.timing.frame_index, confidence=0.9, kind="pass",
            offset_frames=offset, receiver=CandidateReceiver(box=(b["x_min"], b["y_min"], b["x_max"], b["y_max"]), probability=0.54))}).model_dump_json(), encoding="utf-8")
        return client.get(f"{base}/selection").json()["selection"]["receiver"]

    r = told(mate)
    assert (r["key"], r["automatic_key"], r["probability"], r["sure"], r["source"]) == (mate, mate, 0.54, False, "automatic")
    assert told(rival) is None and told(mate, offset=9) is None  # an opponent; another moment
    other = next(k for k, p in people.items() if p["team"] == attack and k not in (passer, mate))
    told(mate)
    r = client.put(f"{base}/selection/receiver", json={"key": other}).json()["selection"]["receiver"]
    assert (r["key"], r["source"]) == (other, "corrected")

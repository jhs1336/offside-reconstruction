"""Offside selection API: made from the saved detections, teams, ground
positions and calibration; corrected by hand (attack, roles, ball, people,
placements); corrections kept when detecting again. Over the teams test's
synthetic frame (four red and four blue players and a referee), calibrated
onto the left penalty area as in the ground-positions test: the red team
stands at the left goal line and the blue team to its right."""

from __future__ import annotations

import numpy as np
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
    assert raised["image"] == ball["image"] and raised["world_m"][1] == pytest.approx(2.0) and raised["pitch_m"] != ball["pitch_m"]
    assert client.put(f"{url}/ball", json={"image": [9999, 10]}).status_code == 422
    r = raised["reconstruction"]
    assert r["method"] == "manual" and r["state"] == "airborne" and r["automatic_height_m"] == pytest.approx(0.11)
    # The pitch point under it, clicked: the ball where its ray passes over it.
    from backend.api.ground_positions import projector_of
    from backend.api.main import app

    calibration = app.state.incident_store.get_calibration(url.split("/")[3])
    u, v = projector_of(calibration).to_image(np.array([raised["pitch_m"]]))[0]
    over = client.put(f"{url}/ball", json={"under_image": [float(u), float(v)]}).json()["selection"]["ball"]
    assert over["reconstruction"]["method"] == "manual_point_under" and over["height_m"] == pytest.approx(2.0, abs=0.01)
    # Back to the system's height (no ball track: on the pitch); the click stays.
    back = client.delete(f"{url}/ball/height").json()["selection"]["ball"]
    assert back["image"] == ball["image"] and back["height_m"] == pytest.approx(0.11)
    # At det_004's feet: the contact reads it on the pitch.
    assert back["reconstruction"]["method"] == "ground_plane" and back["reconstruction"]["state"] == "ground"
    assert any(h["kind"] == "contact" and "det_004" in h["detail"] for h in back["reconstruction"]["hypotheses"])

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


@pytest.mark.skipif(FFMPEG is None, reason="ffmpeg is not on PATH")
def test_the_ball_track_stands_in_for_a_ball_the_detector_missed(client: TestClient) -> None:  # noqa: F811
    from backend.api.ball_tracking_models import BallTrackRecord, BallTrackRequest
    from backend.api.incident_store import now_utc
    from backend.api.main import app
    from backend.vision.ball.models import BallDetectorInfo, BallTrack, BallTrackPoint

    base, body = _ready(client)
    assert body["selection"]["ball"] is None
    store = app.state.incident_store
    incident_id = base.split("/")[3]
    frame_index = store.get_calibration(incident_id).frame.frame_index
    point = BallTrackPoint(frame_index=frame_index, x=236.0, y=139.0, source="flow", uncertainty_px=3.0,
                           reliability=0.6, size=6.0)
    track = BallTrack(created_at=now_utc(), detector=BallDetectorInfo(name="x", keep_threshold=0.1), tracker={},
                      first_frame_index=frame_index, last_frame_index=frame_index, fps=25.0, points=[point],
                      segments=[], frames=[])
    store.save_ball_track(BallTrackRecord(incident_id=incident_id, created_at=now_utc(), video_id="vid_x",
                                          request=BallTrackRequest(video_id="vid_x"),
                                          incident_frame_index=frame_index, result=track))
    ball = client.get(f"{base}/selection").json()["selection"]["ball"]
    assert ball["origin"] == "track" and ball["image"] == [236.0, 139.0] and ball["size_px"] == 6.0
    # No camera track: its path cannot be read, but the player it is on is.
    r = ball["reconstruction"]
    assert r["trajectory"] is None and any("camera track" in n.lower() for n in r["notes"])
    assert any(h["kind"] == "contact" for h in r["hypotheses"])
    # A height set by the user keeps the track's ball.
    raised = client.put(f"{base}/selection/ball", json={"height_m": 1.5}).json()["selection"]["ball"]
    assert raised["origin"] == "track" and raised["source"] == "corrected" and raised["height_m"] == 1.5


@pytest.mark.skipif(FFMPEG is None, reason="ffmpeg is not on PATH")
def test_the_scans_ball_is_the_last_to_be_asked(client: TestClient) -> None:  # noqa: F811
    from backend.api.ball_tracking_models import BallTrackRecord, BallTrackRequest
    from backend.api.incident_models import CandidateRecord
    from backend.api.incident_store import now_utc
    from backend.api.main import app
    from backend.vision.ball.models import BallDetection, BallDetectorInfo, BallFrameDetections, BallTrack, BallTrackPoint

    base, body = _ready(client)
    store = app.state.incident_store
    incident_id = base.split("/")[3]
    frame_index = store.get_calibration(incident_id).frame.frame_index
    record = store.get(incident_id)

    def ball(source: str, score: float | None = None, point: str | None = None):
        candidate = CandidateRecord(scan_id="scan_x", touch_id="t1", suggested_frame_index=frame_index, confidence=0.9,
                                    kind="pass", ball=(236.0, 139.0), ball_source=source)
        path = store._folder(incident_id) / "incident.json"
        path.write_text(record.model_copy(update={"candidate": candidate}).model_dump_json(), encoding="utf-8")
        if score is not None:
            seen = BallDetection(x=237, y=139, width=6, height=6, confidence=score, frame_index=frame_index)
            points = [BallTrackPoint(frame_index=frame_index, x=200, y=120, source=point, uncertainty_px=150,
                                     reliability=0.5)] if point else []
            track = BallTrack(created_at=now_utc(), detector=BallDetectorInfo(name="x", keep_threshold=0.05), tracker={},
                              first_frame_index=frame_index, last_frame_index=frame_index, fps=25.0, points=points,
                              segments=[], frames=[BallFrameDetections(frame_index=frame_index, image_size=(320, 180),
                                                                       detections=[seen])])
            store.save_ball_track(BallTrackRecord(incident_id=incident_id, created_at=now_utc(), video_id="vid_x",
                                                  request=BallTrackRequest(video_id="vid_x"),
                                                  incident_frame_index=frame_index, result=track))
        return client.get(f"{base}/selection").json()["selection"]["ball"]

    assert ball("weak") is None  # nothing to check it against yet
    clear = ball("detected")
    assert clear["origin"] == "scan" and clear["image"] == [236.0, 139.0] and not clear["faint"]
    assert ball("weak", 0.1) is None  # too faint to go by
    barely = ball("weak", 0.28, "predicted")
    assert barely["origin"] == "scan" and barely["faint"] and barely["size_px"] == 6.0
    assert ball("weak", 0.28, "flow")["origin"] == "track"
    # The user says it is right.
    ball("weak", 0.28, "predicted")
    kept = client.put(f"{base}/selection/ball", json={"image": [236.0, 139.0]}).json()["selection"]["ball"]
    assert kept["origin"] == "scan" and kept["source"] == "corrected"


@pytest.mark.skipif(FFMPEG is None, reason="ffmpeg is not on PATH")
def test_whom_the_pass_was_for(client: TestClient) -> None:  # noqa: F811
    """The ball rolls from one blue player to another in the frames after the
    incident's; everyone stands still."""
    from backend.api.ball_tracking_models import BallTrackRecord, BallTrackRequest
    from backend.api.incident_store import now_utc
    from backend.api.main import app
    from backend.api.player_tracking_models import PlayerTrackRecord, PlayerTrackRequest
    from backend.vision.ball.models import BallDetection, BallDetectorInfo, BallFrameDetections, BallTrack, BallTrackPoint
    from backend.vision.tracking.models import PlayerTracking, TrackerInfo, TrackObservation

    base, body = _ready(client)
    people = _people(body)
    blue = people["det_004"]["team"]
    mates = sorted((k for k, p in people.items() if p["team"] == blue), key=lambda k: people[k]["box"]["x_min"])
    passer, meant = mates[0], mates[-1]
    client.put(f"{base}/selection/members/{passer}/role", json={"role": "passer"})
    assert client.get(f"{base}/selection").json()["selection"]["receiver"] is None  # nothing was followed yet

    store, now = app.state.incident_store, now_utc()
    incident_id = base.split("/")[3]
    found = store.get_detections(incident_id).result
    detections = found.detections
    first = store.get_calibration(incident_id).frame.frame_index
    frames = range(first, first + 21)
    at = {f: {"frame_index": f, "pts": f, "time_s": f / 25} for f in frames}
    feet = lambda k: ((people[k]["box"]["x_min"] + people[k]["box"]["x_max"]) / 2, people[k]["box"]["y_max"])  # noqa: E731
    (x0, y0), (x1, y1) = feet(passer), feet(meant)

    def ball(f: int) -> BallDetection:
        share = (f - first) / 20
        return BallDetection(x=x0 + share * (x1 - x0), y=y0 + share * (y1 - y0), width=5, height=5, confidence=0.9, **at[f])

    store.save_player_tracks(PlayerTrackRecord(
        incident_id=incident_id, created_at=now, video_id="vid_x", request=PlayerTrackRequest(video_id="vid_x"),
        incident_frame_index=first, result=PlayerTracking(
            created_at=now, tracker=TrackerInfo(name="botsort", settings={}), detector=found.detector,
            width=320, height=240, frames=[], tracks=[], elapsed_s=0,
            observations=[TrackObservation(track_id=i, detection=d, **at[f]) for f in frames for i, d in enumerate(detections)])))
    store.save_ball_track(BallTrackRecord(
        incident_id=incident_id, created_at=now, video_id="vid_x", request=BallTrackRequest(video_id="vid_x"),
        incident_frame_index=first, result=BallTrack(
            created_at=now, detector=BallDetectorInfo(name="x", keep_threshold=0.1), tracker={}, fps=25.0, segments=[],
            first_frame_index=first, last_frame_index=frames[-1],
            points=[BallTrackPoint(x=ball(f).x, y=ball(f).y, source="detected", uncertainty_px=1, reliability=1,
                                   detection=ball(f), **at[f]) for f in frames],
            frames=[BallFrameDetections(image_size=(320, 240), detections=[ball(f)], **at[f]) for f in frames])))
    r = client.get(f"{base}/selection").json()["selection"]["receiver"]
    assert (r["key"], r["source"], r["automatic_key"]) == (meant, "automatic", meant), r
    assert r["chances"][0]["key"] == meant and r["probability"] == r["chances"][0]["probability"] and r["watched_s"] == 0.8

    # The user's own word replaces it, and what the system says is kept beside it.
    other = next(k for k in mates if k not in (passer, meant))
    r = client.put(f"{base}/selection/receiver", json={"key": other}).json()["selection"]["receiver"]
    assert (r["key"], r["source"], r["automatic_key"]) == (other, "corrected", meant)
    # Kept for the same person when everyone is detected again.
    client.post(f"{base}/detection")
    assert client.get(f"{base}/selection").json()["selection"]["receiver"]["key"] == other
    for wrong, code in ((passer, 409), ("det_000", 409), ("det_099", 404)):
        assert client.put(f"{base}/selection/receiver", json={"key": wrong}).status_code == code
    # Someone who plays the ball themselves did not get it.
    client.put(f"{base}/selection/members/{other}/role", json={"role": "passer"})
    assert client.get(f"{base}/selection").json()["selection"]["receiver"]["source"] == "automatic"
    client.put(f"{base}/selection/members/{passer}/role", json={"role": "passer"})
    assert client.delete(f"{base}/selection/receiver").json()["selection"]["receiver"]["key"] == meant

"""World scene API: the selection's people and ball, the camera and a
reconstruction's bodies in the one world frame, built live and stored.
Over the selection test's synthetic frame and calibration, with the
bodies test's stand-in body model."""

from __future__ import annotations

import numpy as np
import pytest
from fastapi.testclient import TestClient

from backend.api.bodies import BodyService
from backend.vision.reconstruction.glb import read_glb
from tests.integration.test_bodies_api import BoxModel
from tests.integration.test_ground_positions_api import _points, poses  # noqa: F401  (fixture)
from tests.integration.test_selection_api import _ready
from tests.integration.test_teams_api import FFMPEG, _incident, client  # noqa: F401  (fixture)


def test_unknown_incident() -> None:
    from backend.api.main import app

    with TestClient(app) as c:
        assert c.get("/api/incidents/inc_" + "0" * 32 + "/world").status_code == 404
        assert c.get("/api/incidents/inc_" + "0" * 32 + "/world/stored").status_code == 404


@pytest.mark.skipif(FFMPEG is None, reason="ffmpeg is not on PATH")
def test_unavailable_without_detections(client: TestClient) -> None:  # noqa: F811
    incident, _ = _incident(client)
    body = client.get(f"/api/incidents/{incident['id']}/world").json()
    assert body["state"] == "unavailable" and "Detect" in body["reason"]
    assert client.post(f"/api/incidents/{incident['id']}/world").status_code == 409


@pytest.mark.skipif(FFMPEG is None, reason="ffmpeg is not on PATH")
def test_world_scene(client: TestClient) -> None:  # noqa: F811
    from backend.api.main import app

    base, selection = _ready(client)
    client.put(f"{base}/selection/ball", json={"image": [236, 139]})
    people = {p["key"]: p for p in client.get(f"{base}/selection").json()["selection"]["people"]}

    # No bodies: every person on their pitch position, the ball at its height.
    body = client.get(f"{base}/world").json()
    assert body["state"] == "ready" and body["stored_at"] is None
    scene = body["scene"]
    assert scene["projection"] == "camera" and scene["approach"] is None and scene["camera"]["target_m"] is not None
    # Both goals, from the pitch's dimensions, and the camera's frustum.
    goals = scene["goals"]
    assert [g["side"] for g in goals] == ["left", "right"]
    assert goals[1]["goal_line_x_m"] == scene["dimensions"]["length"] and goals[0]["net"]["lines"]
    camera = scene["camera"]
    assert camera["principal_point_px"] == [camera["image_width"] / 2, camera["image_height"] / 2]
    assert len(camera["frustum"]["corner_rays"]) == 4 and len(camera["frustum"]["footprint_m"]) >= 3
    objects = {o["key"]: o for o in scene["objects"]}
    assert set(objects) == set(people) | {"ball"}
    for key, p in people.items():
        o = objects[key]
        assert o["pitch_m"] == pytest.approx(p["pitch_m"], abs=1e-3) and o["position_m"][1] == 0.0
        assert o["alignment"]["mode"] == "exact" and o["source_frame"] == "image" and o["body"] is None
    ball = objects["ball"]
    # No ball track: at det_004's feet, the contact reads it on the pitch.
    assert ball["height_m"] == pytest.approx(0.11) and ball["method"] == "ground_plane"
    assert ball["ball"]["state"] == "ground" and ball["ball"]["trajectory"] is None
    assert any("No ball track" in n for n in ball["notes"])
    for key in people:
        g = objects[key]["ground"]
        assert g["pitch_m"] == pytest.approx(people[key]["pitch_m"], abs=1e-3) and g["airborne"] is None
        assert objects[key]["root"] is None and objects[key]["pose"] == []
    # Drawn back into the frame: each person's ground point against their feet, the ball against its detection.
    check = body["reprojection"]
    assert {p["key"] for p in check["people"]} == set(people) and all(p["source"] == "ground" for p in check["people"])
    assert check["thresholds"]["agree_fraction"] == 0.05 and sum(check["verdicts"].values()) == len(people)
    assert check["ball"]["observed_px"] == [236, 139] and check["ball"]["error_px"] == pytest.approx(0.0, abs=0.05)

    # Bodies asked for before any exist: said, and left out.
    body = client.get(f"{base}/world?approach=appearance").json()
    assert body["scene"]["approach"] is None and any("No appearance bodies" in w for w in body["scene"]["warnings"])

    # With approach A's bodies: their transforms, feet and offsets.
    app.state.bodies = BodyService(factory=BoxModel)
    assert client.post(f"{base}/bodies?placement=contact").status_code == 200
    record = client.get(f"{base}/bodies").json()["record"]
    _, meshes, _ = read_glb(client.get(f"{base}/bodies/appearance.glb").content)
    scene = client.get(f"{base}/world?approach=appearance").json()["scene"]
    assert scene["approach"] == "appearance"
    objects = {o["key"]: o for o in scene["objects"]}
    for person in record["result"]["people"]:
        o = objects[person["key"]]
        assert o["method"] == "body" and o["source_frame"] == "camera" and o["to_world"] is not None
        assert o["body"]["mesh"] == person["mesh"] and o["alignment"]["mode"] == "kept"
        assert o["pitch_m"] == pytest.approx(person["placement"]["support_pitch_m"], abs=1e-3)
        offset = np.hypot(*(np.array(o["pitch_m"]) - people[o["key"]]["pitch_m"]))
        assert o["alignment"]["offset_m"] == pytest.approx(offset, abs=2e-3)
        # The stored mesh is the transform's image of the model's mesh, on the pitch.
        assert meshes[person["mesh"]][:, 1].min() == pytest.approx(0.0, abs=1e-4)
        # Its ground projection kept apart; its joints, root and feet in the world.
        assert o["ground"]["pitch_m"] == pytest.approx(people[o["key"]]["pitch_m"], abs=1e-3)
        assert len(o["pose"]) == sum(k is not None for k in person["keypoints_world"])
        assert o["root"] is not None and {f["side"] for f in o["feet"]} == {"left", "right"}
    # The bodies drawn back into the frame: joints, mesh against box and mask, fit-time scores.
    status = client.get(f"{base}/world?approach=appearance").json()
    checked = {p["key"]: p for p in status["reprojection"]["people"]}
    for person in record["result"]["people"]:
        c = checked[person["key"]]
        assert c["source"] == "body" and c["scene_shift_m"] == 0.0 and c["box"]["source"] == "mesh"
        assert c["fit_median_px"] == person["reprojection"]["median_px"]
        assert len(c["points"]) == len(objects[person["key"]]["pose"])
        if c["count"]:
            # Kept where the fit put it: the same distance from the same landmarks.
            assert c["median_px"] == pytest.approx(person["reprojection"]["median_px"], abs=0.05)

    # Aligned to the ground positions: the feet move onto them.
    scene = client.get(f"{base}/world?approach=appearance&align=ground").json()["scene"]
    for o in scene["objects"]:
        if o["body"] is not None:
            assert o["alignment"]["mode"] == "moved"
            assert o["pitch_m"] == pytest.approx(people[o["key"]]["pitch_m"], abs=2e-3)
            shift = np.array(o["body"]["scene_offset_m"])
            assert shift[1] == 0.0 and np.linalg.norm(shift) == pytest.approx(o["alignment"]["offset_m"], abs=2e-3)
    # The check sees each body where the alignment moved it.
    offsets = {o["key"]: np.linalg.norm(o["body"]["scene_offset_m"]) for o in scene["objects"] if o["body"]}
    moved = client.get(f"{base}/world?approach=appearance&align=ground").json()["reprojection"]
    for c in moved["people"]:
        if c["source"] == "body":
            assert c["scene_shift_m"] == pytest.approx(offsets[c["key"]], abs=2e-3)

    # Stored; a change of the inputs makes the stored scene not current.
    stored = client.post(f"{base}/world?approach=appearance").json()
    assert stored["inputs"]["approach"] == "appearance" and stored["inputs"]["bodies_created_at"] is not None
    assert client.get(f"{base}/world/stored").json() == stored
    assert stored["reprojection"] is not None and len(stored["reprojection"]["people"]) == len(people)
    body = client.get(f"{base}/world?approach=appearance").json()
    assert body["stored_at"] == stored["created_at"] and body["stored_current"] is True
    assert client.get(f"{base}/world?approach=appearance&align=ground").json()["stored_current"] is False
    client.put(f"{base}/selection/ball", json={"image": [240, 139]})
    assert client.get(f"{base}/world?approach=appearance").json()["stored_current"] is False

    # Other people found leave the bodies out, with the reason.
    client.detector.shift = 1.0  # type: ignore[attr-defined]
    assert client.post(f"{base}/detection").status_code == 200
    scene = client.get(f"{base}/world?approach=appearance").json()["scene"]
    assert scene["approach"] is None and any("left out" in w for w in scene["warnings"])

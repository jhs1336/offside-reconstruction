"""Ground-positions API: the incident frame's people put on the pitch from
their keypoints, staleness when the detections change, and the tracking
job saving every tracked person's keypoints. A fake pose network puts the
feet at the bottom of each box, over the teams test's synthetic video."""

from __future__ import annotations

import time

import numpy as np
import pytest
from fastapi.testclient import TestClient

from backend.api.ground_positions import PoseService
from backend.api.player_tracking import PlayerTrackingService
from backend.vision.calibration import homography as hg
from backend.vision.calibration import landmark_map
from backend.vision.ground_positions.models import PoseModelInfo
from backend.vision.ground_positions.skeleton import FOOT_POINTS, INDEX, KEYPOINTS

from tests.integration.test_teams_api import FFMPEG, PEOPLE, _incident, client  # noqa: F401  (fixture)

# The left penalty area across the 480x200 test frame.
H_TRUE = np.diag([3.0, 200 / 120, 1.0]) @ np.array([[2.0, 0.5, 10.0], [0.0, 1.5, 5.0], [0.0, 0.002, 1.0]])
IDS = ["left_penalty_area_goal_line_top", "left_penalty_area_corner_top", "left_penalty_area_corner_bottom",
       "left_penalty_area_goal_line_bottom", "left_goal_area_corner_top", "left_penalty_spot"]


def _points() -> list[dict]:
    lms = landmark_map()
    uv = hg.apply(H_TRUE, [(lms[i].x, lms[i].z) for i in IDS])
    return [{"landmark_id": i, "u": float(u), "v": float(v)} for i, (u, v) in zip(IDS, uv)]


class FeetAtBottom:
    """Both feet 3 px either side of the box's bottom centre, hips higher."""

    def load(self) -> None:
        pass

    @property
    def info(self) -> PoseModelInfo:
        return PoseModelInfo(architecture="fake", weights="none", trained_on="test", input_size=(256, 192),
                             device="cpu", half_precision=False, flip_test=False, keypoints=list(KEYPOINTS))

    def estimate(self, image_rgb, boxes) -> np.ndarray:
        out = np.zeros((len(boxes), len(KEYPOINTS), 3))
        for k, (x0, y0, x1, y1) in enumerate(np.asarray(boxes).reshape(-1, 4)):
            cx = (x0 + x1) / 2
            for side, dx in (("left", -3.0), ("right", 3.0)):
                for name in FOOT_POINTS[side]:
                    out[k, INDEX[name]] = (cx + dx, y1 - 1, 0.9)
            for name in ("L_Hip", "R_Hip"):
                out[k, INDEX[name]] = (cx, (y0 + y1) / 2, 0.9)
        return out


@pytest.fixture
def poses(client: TestClient):  # noqa: F811
    service = PoseService(factory=FeetAtBottom)
    client.app.state.poses = service
    client.app.state.player_tracking = PlayerTrackingService(detector=lambda: client.detector, poses=service)
    return service


def test_unknown_incident() -> None:
    from backend.api.main import app

    with TestClient(app) as c:
        assert c.post("/api/incidents/inc_" + "0" * 32 + "/ground-positions").status_code == 404
        assert c.get("/api/incidents/inc_" + "0" * 32 + "/player-tracks/ground-positions").status_code == 404


@pytest.mark.skipif(FFMPEG is None, reason="ffmpeg is not on PATH")
def test_frame_positions_need_detections_and_calibration_and_go_stale(client: TestClient, poses) -> None:  # noqa: F811
    incident, _ = _incident(client)
    base = f"/api/incidents/{incident['id']}"
    url = f"{base}/ground-positions"
    assert client.get(url).json() == {"state": "none", "record": None}
    assert client.post(url).status_code == 409  # no detections
    assert client.post(f"{base}/detection").status_code == 200
    assert client.post(url).status_code == 409  # no calibration
    assert client.put(f"{base}/calibration", json={"points": _points()}).status_code == 200
    response = client.post(url)
    assert response.status_code == 200, response.text
    result = response.json()["result"]
    assert result["projection"]["kind"] in ("camera", "homography")
    assert len(result["poses"]) == len(PEOPLE) and len(result["positions"]) == len(PEOPLE)
    first = result["positions"][0]
    assert first["method"] == "feet" and first["feet_count"] == 2 and first["confidence"] == "high"
    assert first["airborne"] is None
    # The ground point is where the feet are, drawn back into the image.
    assert first["image"][1] == pytest.approx(139.0, abs=2.0)
    assert client.get(url).json()["state"] == "current"
    # Someone's role moves nobody.
    assert client.put(f"{base}/detection/detections/det_000/role", json={"class_name": "referee"}).status_code == 200
    assert client.get(url).json()["state"] == "current"
    # Detecting again and finding the same leaves everything made from it as it is.
    assert client.post(f"{base}/detection").status_code == 200
    assert client.get(url).json()["state"] == "current"
    client.detector.shift = 1.0  # type: ignore[attr-defined]
    assert client.post(f"{base}/detection").status_code == 200
    assert client.get(url).json()["state"] == "stale"


@pytest.mark.skipif(FFMPEG is None, reason="ffmpeg is not on PATH")
def test_tracking_saves_keypoints_and_asks_for_the_camera(client: TestClient, poses) -> None:  # noqa: F811
    incident, video_id = _incident(client)
    base = f"/api/incidents/{incident['id']}"
    url = f"{base}/player-tracks/ground-positions"
    assert client.get(url).json()["state"] == "unavailable"
    assert client.post(f"{base}/player-tracks", json={"video_id": video_id, "before_s": 0.2,
                                                      "after_s": 0.2}).status_code == 202
    deadline = time.monotonic() + 60
    while (body := client.get(f"{base}/player-tracks").json())["state"] == "running":
        assert time.monotonic() < deadline
        time.sleep(0.1)
    assert body["state"] == "done", body
    status = client.get(url).json()
    assert status["state"] == "unavailable" and "camera" in status["reason"]
    response = client.post(url)
    assert response.status_code == 409 and "camera" in response.json()["detail"]


@pytest.mark.parametrize("network", ["synthpose-b", "rtmpose-l-halpe26"])
def test_pass_detection_keeps_the_network_its_model_was_fitted_on(monkeypatch, network) -> None:
    from backend.api.main import app
    from backend.vision.ground_positions.networks import SWITCH

    monkeypatch.setenv(SWITCH, network)
    with TestClient(app) as c:
        state = c.app.state
        assert state.poses.network.name == network
        assert state.contact_poses.network.name == "synthpose-b"
        # One loaded copy when they are the same.
        assert (state.contact_poses is state.poses) == (network == "synthpose-b")

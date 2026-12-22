"""Camera tracking API: start a track for an incident, follow it, read it back.

The video is synthetic broadcast footage (``tests.unit.synthetic_broadcast``)
from a camera that holds still, encoded with ffmpeg; keyframes come from a
stand-in calibrator that reports that camera, so the test checks the API's
plumbing (background job, storage, overlay, errors), not accuracy.
"""

from __future__ import annotations

import shutil
import subprocess
import time
from pathlib import Path

import cv2
import numpy as np
import pytest
from fastapi.testclient import TestClient

from backend.api.camera_tracking import CameraTrackingService
from backend.api.main import app
from backend.vision.calibration.camera_model import landmark_world
from backend.vision.calibration.camera_tracking import KeyframeCalibration
from backend.vision.calibration.pitch_model import DEFAULT_PITCH
from tests.unit.synthetic_broadcast import CENTRE, broadcast_camera, make_world, players_at, render

FFMPEG = shutil.which("ffmpeg")
W, H = 320, 180
#: Looking at the left penalty area.
CAMERA = broadcast_camera(CENTRE, -25, 14, 700, W, H)

pytestmark = pytest.mark.skipif(FFMPEG is None, reason="ffmpeg is not on PATH")


class StillCalibrator:
    """Reports the test camera for every frame."""

    def __init__(self) -> None:
        self.calls = 0

    def __call__(self, images, dims, fixed, position):
        self.calls += len(images)
        return [KeyframeCalibration(CAMERA.ground_homography(), 0.0, W, H, DEFAULT_PITCH, "automatic", "high",
                                    camera=CAMERA, camera_rating="good", sigma_px=1.5) for _ in images]


@pytest.fixture
def client(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    root = tmp_path / "media"
    root.mkdir()
    monkeypatch.setenv("OFFSIDE_MEDIA_ROOTS", str(root))
    monkeypatch.setenv("OFFSIDE_INCIDENTS_DIR", str(tmp_path / "incidents"))
    with TestClient(app) as test_client:
        test_client.media_root = root  # type: ignore[attr-defined]
        yield test_client


def _video(folder: Path, frames: int = 30) -> Path:
    world = make_world()
    for i in range(frames):
        rgb = render(world, CAMERA, players_at(i, width=W, height=H))
        cv2.imwrite(str(folder / f"f{i:03d}.png"), cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))
    clip = folder / "clip.mkv"
    subprocess.run([FFMPEG, "-hide_banner", "-nostdin", "-loglevel", "error", "-y", "-framerate", "25",
                    "-i", str(folder / "f%03d.png"), "-c:v", "libx264", "-crf", "12", "-pix_fmt", "yuv420p",
                    str(clip)], check=True)
    return clip


def _incident(client: TestClient) -> tuple[dict, str]:
    clip = _video(client.media_root)  # type: ignore[attr-defined]
    video_id = client.post("/api/videos", json={"source": {"kind": "local_path", "path": str(clip)}}).json()["id"]
    deadline = time.monotonic() + 30
    while client.get(f"/api/videos/{video_id}").json()["status"] == "probing":
        assert time.monotonic() < deadline
        time.sleep(0.05)
    pts = client.get(f"/api/videos/{video_id}/frames").json()["pts"][15]
    response = client.post("/api/incidents", json={"video_id": video_id, "pts": pts})
    assert response.status_code == 201, response.text
    return response.json(), video_id


def _wait(client: TestClient, url: str) -> dict:
    deadline = time.monotonic() + 60
    while True:
        body = client.get(url).json()
        if body["state"] != "running":
            return body
        assert time.monotonic() < deadline
        time.sleep(0.1)


def test_track_an_incident_and_draw_a_frame(client: TestClient) -> None:
    fake = StillCalibrator()
    client.app.state.camera_tracking = CameraTrackingService(calibrator=lambda: fake)  # type: ignore[attr-defined]
    incident, video_id = _incident(client)
    url = f"/api/incidents/{incident['id']}/camera-track"
    assert client.get(url).json() == {"state": "none", "progress": None, "error": None, "record": None,
                                      "stale": False}

    started = client.post(url, json={"video_id": video_id, "before_s": 0.4, "after_s": 0.4})
    assert started.status_code == 202, started.text
    assert started.json()["state"] in ("running", "failed")
    body = _wait(client, url)
    assert body["state"] == "done", body
    record = body["record"]
    track = record["track"]
    assert record["incident_id"] == incident["id"] and record["video_id"] == video_id
    assert record["request"]["before_s"] == 0.4 and record["calibration_updated_at"] is None
    assert track["status"] == "ok" and track["movement"]["label"] == "static"
    assert track["incident_frame"] == 15 and track["window"] == [5, 25]
    assert len(track["frames"]) == 21 and fake.calls >= 1
    assert np.allclose(track["position_m"], CENTRE, atol=1.0)

    frame = track["frames"][10]
    view = client.get(f"{url}/frames/{frame['pts']}")
    assert view.status_code == 200, view.text
    assert view.json()["frame"]["index"] == frame["index"] and view.json()["markings"]
    assert client.get(f"{url}/frames/999999").status_code == 404

    # Saving the incident's calibration afterwards makes the track stale.
    points = []
    for i in ("left_penalty_area_goal_line_top", "left_penalty_area_corner_top", "left_penalty_area_corner_bottom",
              "left_goal_area_corner_top", "left_goal_area_corner_bottom", "left_penalty_spot"):
        (u, v), = CAMERA.project(landmark_world(i, DEFAULT_PITCH)[None])[0]
        points.append({"landmark_id": i, "u": float(u), "v": float(v)})
    saved = client.put(f"/api/incidents/{incident['id']}/calibration", json={"points": points})
    assert saved.status_code == 200, saved.text
    assert client.get(url).json()["stale"] is True

    # Followed again, it starts from the saved calibration; or, asked to, from the frames alone, which makes it
    # evidence of its own for calibrating the frame again.
    from backend.api.camera_tracking import incident_track_start

    store = client.app.state.incident_store  # type: ignore[attr-defined]
    for use_saved, source in ((True, "saved"), (False, "automatic")):
        client.post(url, json={"video_id": video_id, "before_s": 0.4, "after_s": 0.4, "use_saved": use_saved})
        body = _wait(client, url)
        assert body["state"] == "done" and body["stale"] is False
        anchor = next(k for k in body["record"]["track"]["keyframes"] if k["index"] == 15)
        assert anchor["source"] == source
        start = incident_track_start(store, store.get(incident["id"]), DEFAULT_PITCH)
        assert (start is None) is use_saved


def test_tracking_needs_the_incident_video_open_and_the_model(client: TestClient) -> None:
    client.app.state.camera_tracking = CameraTrackingService(calibrator=lambda: StillCalibrator())  # type: ignore[attr-defined]
    incident, video_id = _incident(client)
    url = f"/api/incidents/{incident['id']}/camera-track"
    assert client.post(url, json={"video_id": "nope"}).status_code == 409
    assert client.post("/api/incidents/inc_" + "0" * 32 + "/camera-track", json={"video_id": video_id}).status_code == 404
    assert client.post(url, json={"video_id": video_id, "before_s": 99}).status_code == 422
    assert client.get(f"{url}/frames/0").status_code == 404

    class Unavailable:
        def status(self):
            from backend.api.calibration_models import AutomaticCalibrationStatus

            return AutomaticCalibrationStatus(available=False, model="x.pt", message="No model here.")

    client.app.state.camera_tracking = CameraTrackingService()  # type: ignore[attr-defined]
    client.app.state.automatic_calibration = Unavailable()  # type: ignore[attr-defined]
    response = client.post(url, json={"video_id": video_id})
    assert response.status_code == 503 and response.json()["detail"] == "No model here."

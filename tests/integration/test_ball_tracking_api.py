"""Ball tracking API: track the ball around an incident, store every frame's
candidates and the track, read a frame back. A scripted ball detector
stands in for the network, so the test checks the plumbing (background
job, window, storage, frame lookup, errors), not accuracy."""

from __future__ import annotations

import shutil
import subprocess
import time
from pathlib import Path

import cv2
import numpy as np
import pytest
from fastapi.testclient import TestClient

from backend.api.ball_tracking import BallTrackingService
from backend.api.main import app

FFMPEG = shutil.which("ffmpeg")
W, H = 320, 180


class RollingBall:
    """A ball rolling right, 4 px per frame, missed in every 5th call."""

    temporal = False

    def __init__(self) -> None:
        self.calls = 0

    def detect(self, image, previous=None, following=None) -> np.ndarray:
        k = self.calls
        self.calls += 1
        if k % 5 == 4:
            return np.zeros((0, 5))
        return np.array([[40 + 4 * k, 90, 6, 6, 0.8]])

    def info(self) -> dict:
        return {"name": "rolling", "keep_threshold": 0.05}


@pytest.fixture
def client(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    root = tmp_path / "media"
    root.mkdir()
    monkeypatch.setenv("OFFSIDE_MEDIA_ROOTS", str(root))
    monkeypatch.setenv("OFFSIDE_INCIDENTS_DIR", str(tmp_path / "incidents"))
    with TestClient(app) as test_client:
        test_client.media_root = root  # type: ignore[attr-defined]
        yield test_client


def _incident(client: TestClient) -> tuple[dict, str]:
    folder = client.media_root  # type: ignore[attr-defined]
    rng = np.random.default_rng(0)
    for i in range(30):
        image = cv2.GaussianBlur(rng.integers(0, 255, (H, W, 3), dtype=np.uint8), (3, 3), 0)
        cv2.imwrite(str(folder / f"f{i:03d}.png"), image)
    clip = folder / "clip.mkv"
    subprocess.run([FFMPEG, "-hide_banner", "-nostdin", "-loglevel", "error", "-y", "-framerate", "25",
                    "-i", str(folder / "f%03d.png"), "-c:v", "libx264", "-crf", "12", "-pix_fmt", "yuv420p",
                    str(clip)], check=True)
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


@pytest.mark.skipif(FFMPEG is None, reason="ffmpeg is not on PATH")
def test_track_the_ball_around_an_incident(client: TestClient) -> None:
    detector = RollingBall()
    client.app.state.ball_tracking = BallTrackingService(detector=lambda: (detector, 0.5, None))  # type: ignore[attr-defined]
    incident, video_id = _incident(client)
    url = f"/api/incidents/{incident['id']}/ball-track"
    assert client.get(url).json()["state"] == "none"
    assert client.get(f"{url}/record").status_code == 404

    started = client.post(url, json={"video_id": video_id, "before_s": 0.4, "after_s": 0.4})
    assert started.status_code == 202, started.text
    body = _wait(client, url)
    assert body["state"] == "done", body
    record = body["record"]
    result = record["result"]
    assert record["incident_frame_index"] == 15 and record["cuts"] is None and not record["people_masked"]
    assert [f["frame_index"] for f in result["frames"]] == list(range(5, 26))
    assert result["detector"]["threshold"] == 0.5
    sources = [p["source"] for p in result["points"]]
    assert sources.count("detected") == 17 and sources.count("interpolated") == 4
    first = result["frames"][0]["detections"][0]
    assert set(first) >= {"x", "y", "width", "height", "confidence", "frame_index", "time_s"}
    assert first["frame_index"] == 5 and first["time_s"] == pytest.approx(0.2, abs=0.01)

    frame = client.get(f"{url}/frames/9").json()
    assert frame["point"]["source"] == "interpolated" and frame["point"]["detection"] is None
    assert frame["candidates"]["detections"] == []
    frame = client.get(f"{url}/frames/10").json()
    assert frame["point"]["source"] == "detected" and frame["point"]["detection"]["confidence"] == 0.8
    assert client.get(f"{url}/frames/99").status_code == 404
    assert client.get(f"{url}/record").json()["incident_id"] == incident["id"]


@pytest.mark.skipif(FFMPEG is None, reason="ffmpeg is not on PATH")
def test_ball_tracking_needs_the_incident_video_open(client: TestClient) -> None:
    client.app.state.ball_tracking = BallTrackingService(detector=lambda: (RollingBall(), None, None))  # type: ignore[attr-defined]
    incident, video_id = _incident(client)
    url = f"/api/incidents/{incident['id']}/ball-track"
    assert client.post(url, json={"video_id": "nope"}).status_code == 409
    assert client.post("/api/incidents/inc_" + "0" * 32 + "/ball-track", json={"video_id": video_id}).status_code == 404
    assert client.post(url, json={"video_id": video_id, "after_s": 99}).status_code == 422

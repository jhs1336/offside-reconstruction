"""Player tracking API: track the people around an incident, store every
observation, read it back. A scripted detector stands in for RF-DETR, so
the test checks the plumbing (background job, window, storage, frame
lookup, cuts, errors), not accuracy."""

from __future__ import annotations

import shutil
import subprocess
import time
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np
import pytest
from fastapi.testclient import TestClient

from backend.api.incident_store import IncidentNotFoundError
from backend.api.main import app
from backend.api.player_tracking import PlayerTrackingService, _cuts
from backend.vision.detection import BoundingBox, Detection, DetectorInfo, FrameDetections, ImageInfo, ModelInfo

FFMPEG = shutil.which("ffmpeg")
W, H = 320, 180


class WalkingDetector:
    """Two players walking right, 3 px per frame, one per call."""

    def __init__(self) -> None:
        self.calls = 0
        self.loaded = False

    def load(self) -> None:
        self.loaded = True

    def detect(self, image_rgb: np.ndarray, pitch=None) -> FrameDetections:
        x = 20 + 3 * self.calls
        self.calls += 1
        detections = [
            Detection(id=f"det_{k:03d}", class_name="player", confidence=0.9, model_label="player",
                      box=BoundingBox(x_min=x + 60 * k, y_min=60 + 20 * k, x_max=x + 60 * k + 15,
                                      y_max=100 + 20 * k), class_scores={"player": 0.9, "referee": 0.05})
            for k in range(2)]
        info = DetectorInfo(name="fake", package="none", package_version=None, device="cpu",
                            models=[ModelInfo(role="detection", architecture="Fake", weights="none",
                                              trained_on="test", input_size=(H, W), labels=["player"])],
                            keep_threshold=0.15, classes=["player"])
        return FrameDetections(created_at=datetime.now(timezone.utc),
                               image=ImageInfo(width=W, height=H, pixel_sha256="0" * 64), detector=info,
                               detections=detections, elapsed_s=0.0)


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
def test_track_the_people_around_an_incident(client: TestClient) -> None:
    detector = WalkingDetector()
    client.app.state.player_tracking = PlayerTrackingService(detector=lambda: detector)  # type: ignore[attr-defined]
    incident, video_id = _incident(client)
    url = f"/api/incidents/{incident['id']}/player-tracks"
    assert client.get(url).json()["state"] == "none"
    assert client.get(f"{url}/record").status_code == 404

    started = client.post(url, json={"video_id": video_id, "before_s": 0.4, "after_s": 0.4, "tracker": "bytetrack"})
    assert started.status_code == 202, started.text
    body = _wait(client, url)
    assert body["state"] == "done", body
    record = body["record"]
    result = record["result"]
    assert record["incident_frame_index"] == 15 and record["cuts"] is None and detector.loaded
    assert record["request"]["tracker"] == "bytetrack" and result["tracker"]["name"] == "bytetrack"
    assert [f["frame_index"] for f in result["frames"]] == list(range(5, 26))
    assert len(result["tracks"]) == 2 and len(result["observations"]) == 42
    first = result["observations"][0]
    assert set(first) == {"track_id", "frame_index", "pts", "time_s", "detection"}
    assert first["frame_index"] == 5 and first["time_s"] == pytest.approx(0.2, abs=0.01)
    assert first["detection"]["box"]["x_min"] == 20
    assert all(t["observations"] == 21 and t["class_name"] == "player" for t in result["tracks"])

    frame = client.get(f"{url}/frames/15")
    assert frame.status_code == 200, frame.text
    view = frame.json()
    assert len(view["observations"]) == 2 and {t["track_id"] for t in view["tracks"]} == \
        {o["track_id"] for o in view["observations"]}
    assert client.get(f"{url}/frames/99").status_code == 404
    assert client.get(f"{url}/record").json()["incident_id"] == incident["id"]


@pytest.mark.skipif(FFMPEG is None, reason="ffmpeg is not on PATH")
def test_tracking_needs_the_incident_video_open(client: TestClient) -> None:
    client.app.state.player_tracking = PlayerTrackingService(detector=WalkingDetector)  # type: ignore[attr-defined]
    incident, video_id = _incident(client)
    url = f"/api/incidents/{incident['id']}/player-tracks"
    assert client.post(url, json={"video_id": "nope"}).status_code == 409
    assert client.post("/api/incidents/inc_" + "0" * 32 + "/player-tracks", json={"video_id": video_id}).status_code == 404
    assert client.post(url, json={"video_id": video_id, "after_s": 99}).status_code == 422
    assert client.post(url, json={"video_id": video_id, "tracker": "sort"}).status_code == 422


def test_cuts_come_from_the_camera_tracks_shot_boundaries() -> None:
    boundaries = [SimpleNamespace(last_frame=40, first_frame=41), SimpleNamespace(last_frame=60, first_frame=66),
                  SimpleNamespace(last_frame=200, first_frame=201)]

    class Store:
        def get_camera_track(self, incident_id):
            return SimpleNamespace(track=SimpleNamespace(boundaries=boundaries))

    class Empty:
        def get_camera_track(self, incident_id):
            raise IncidentNotFoundError(incident_id)

    assert _cuts(Store(), "x", 0, 100) == [41, 61, 66]
    assert _cuts(Empty(), "x", 0, 100) is None

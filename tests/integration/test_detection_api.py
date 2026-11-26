"""Detection API: run on a stored incident frame, store, reload. A fake
detector stands in for RF-DETR so no network is loaded."""

from __future__ import annotations

import shutil
import subprocess
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pytest
from fastapi.testclient import TestClient

from backend.api.detection_service import DetectionService
from backend.api.main import app
from backend.vision.detection import (
    BoundingBox,
    Detection,
    DetectorInfo,
    FrameDetections,
    ImageInfo,
    ModelInfo,
    encode_mask,
)
from backend.vision.video import pixel_sha256

FFMPEG = shutil.which("ffmpeg")


class FakeDetector:
    """Finds one goalkeeper with a mask and a ball, at fixed source pixels."""

    def __init__(self) -> None:
        self.calls = 0
        self.loaded = False

    def load(self) -> None:
        self.loaded = True

    def detect(self, image_rgb: np.ndarray) -> FrameDetections:
        self.calls += 1
        height, width = image_rgb.shape[:2]
        mask = np.zeros((height, width), bool)
        mask[20:60, 30:50] = True
        detections = [
            Detection(id="det_000", class_name="goalkeeper", confidence=0.9, model_label="goalkeeper",
                      box=BoundingBox(x_min=30, y_min=20, x_max=50, y_max=60), mask=encode_mask(mask),
                      mask_source="same_model"),
            Detection(id="det_001", class_name="ball", confidence=0.4, model_label="ball",
                      box=BoundingBox(x_min=100.5, y_min=90.25, x_max=104.5, y_max=94.25)),
        ]
        info = DetectorInfo(
            name="fake", package="none", package_version=None, device="cpu",
            models=[ModelInfo(role="detection", architecture="Fake", weights="none", trained_on="test",
                              input_size=(height, width), labels=["goalkeeper", "ball"])],
            keep_threshold=0.15, thresholds={"goalkeeper": 0.5, "ball": 0.3}, classes=["goalkeeper", "ball"])
        return FrameDetections(created_at=datetime.now(timezone.utc),
                               image=ImageInfo(width=width, height=height, pixel_sha256=pixel_sha256(image_rgb)),
                               detector=info, detections=detections, elapsed_s=0.01)


@pytest.fixture
def client(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    root = tmp_path / "media"
    root.mkdir()
    monkeypatch.setenv("OFFSIDE_MEDIA_ROOTS", str(root))
    monkeypatch.setenv("OFFSIDE_INCIDENTS_DIR", str(tmp_path / "incidents"))
    with TestClient(app) as test_client:
        test_client.media_root = root  # type: ignore[attr-defined]
        fake = FakeDetector()
        test_client.fake = fake  # type: ignore[attr-defined]
        test_client.app.state.detection = DetectionService(lambda: fake, roles=lambda: True)  # type: ignore[attr-defined]
        yield test_client


def _incident(client: TestClient) -> dict:
    clip = client.media_root / "clip.mkv"  # type: ignore[attr-defined]
    subprocess.run(
        [FFMPEG, "-hide_banner", "-nostdin", "-loglevel", "error", "-y", "-f", "lavfi",
         "-i", "testsrc=size=160x120:rate=25", "-frames:v", "5", "-c:v", "libx264",
         "-pix_fmt", "yuv420p", str(clip)],
        check=True,
    )
    video_id = client.post("/api/videos", json={"source": {"kind": "local_path", "path": str(clip)}}).json()["id"]
    deadline = time.monotonic() + 20
    while client.get(f"/api/videos/{video_id}").json()["status"] == "probing":
        assert time.monotonic() < deadline
        time.sleep(0.05)
    response = client.post("/api/incidents", json={"video_id": video_id, "pts": 0})
    assert response.status_code == 201, response.text
    return response.json()


def test_status_reports_the_model(client: TestClient) -> None:
    body = client.get("/api/detection").json()
    assert body == {"available": True, "model": "roles", "roles": True, "loaded": False, "message": None}
    assert DetectionService(lambda: FakeDetector(), roles=lambda: False).status().message


def test_unknown_incident(client: TestClient) -> None:
    assert client.post("/api/incidents/inc_" + "0" * 32 + "/detection").status_code == 404
    assert client.get("/api/incidents/inc_" + "0" * 32 + "/detection").status_code == 404
    assert client.get("/api/incidents/nope/detection/debug.png").status_code == 404


@pytest.mark.skipif(FFMPEG is None, reason="ffmpeg is not on PATH")
def test_detect_saves_and_reloads_in_source_pixels(client: TestClient) -> None:
    incident = _incident(client)
    url = f"/api/incidents/{incident['id']}/detection"
    assert client.get(url).status_code == 404
    response = client.post(url)
    assert response.status_code == 200, response.text
    record = response.json()
    assert record["frame"]["pts"] == incident["timing"]["pts"]
    assert record["frame"]["pixel_sha256"] == incident["frame_image"]["pixel_sha256"]
    result = record["result"]
    assert result["image"] == {"width": 160, "height": 120, "pixel_sha256": incident["frame_image"]["pixel_sha256"],
                               "coordinate_frame": "source_pixels_top_left"}
    ball = result["detections"][1]
    assert ball["box"] == {"x_min": 100.5, "y_min": 90.25, "x_max": 104.5, "y_max": 94.25}
    assert result["detections"][0]["mask"]["size"] == [120, 160]
    assert client.get(url).json() == record
    debug = client.get(f"{url}/debug.png")
    assert debug.status_code == 200 and debug.headers["content-type"] == "image/png"
    assert client.app.state.detection.status().loaded  # type: ignore[attr-defined]
    # Running again replaces the stored result.
    second = client.post(url).json()
    assert second["created_at"] != record["created_at"] and client.get(url).json() == second
    assert client.fake.calls == 2  # type: ignore[attr-defined]


@pytest.mark.skipif(FFMPEG is None, reason="ffmpeg is not on PATH")
def test_unavailable_detector_is_a_503(client: TestClient) -> None:
    incident = _incident(client)

    def broken():
        raise OSError("no weights")

    client.app.state.detection = DetectionService(broken, roles=lambda: False)  # type: ignore[attr-defined]
    response = client.post(f"/api/incidents/{incident['id']}/detection")
    assert response.status_code == 503 and "no weights" in response.json()["detail"]

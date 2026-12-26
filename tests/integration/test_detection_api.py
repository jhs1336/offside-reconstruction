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

from backend.api.calibration_models import CalibrationFrame, CalibrationRecord
from backend.api.detection_service import DetectionService
from backend.api.main import app
from backend.vision.calibration.models import PitchDimensions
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
        self.pitch = None

    def load(self) -> None:
        self.loaded = True

    def detect(self, image_rgb: np.ndarray, pitch=None) -> FrameDetections:
        self.calls += 1
        self.pitch = pitch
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
    # Running again and finding the same keeps its time: what was made from it is still of it.
    second = client.post(url).json()
    assert second["created_at"] == record["created_at"] and client.get(url).json() == second
    assert client.fake.calls == 2  # type: ignore[attr-defined]
    # Anything else replaces the stored result.
    detect = client.fake.detect  # type: ignore[attr-defined]
    client.fake.detect = lambda *a, **k: (r := detect(*a, **k)).model_copy(  # type: ignore[attr-defined]
        update={"detections": r.detections[:1]})
    third = client.post(url).json()
    assert third["created_at"] != record["created_at"] and client.get(url).json() == third
    assert len(third["result"]["detections"]) == 1


@pytest.mark.skipif(FFMPEG is None, reason="ffmpeg is not on PATH")
def test_unavailable_detector_is_a_503(client: TestClient) -> None:
    incident = _incident(client)

    def broken():
        raise OSError("no weights")

    client.app.state.detection = DetectionService(broken, roles=lambda: False)  # type: ignore[attr-defined]
    response = client.post(f"/api/incidents/{incident['id']}/detection")
    assert response.status_code == 503 and "no weights" in response.json()["detail"]


@pytest.mark.skipif(FFMPEG is None, reason="ffmpeg is not on PATH")
def test_a_role_set_by_hand_is_saved_undone_and_kept_when_detecting_again(client: TestClient) -> None:
    incident = _incident(client)
    base = f"/api/incidents/{incident['id']}/detection"
    assert client.put(f"{base}/detections/det_000/role", json={"class_name": "referee"}).status_code == 404
    client.post(base)
    response = client.put(f"{base}/detections/det_000/role", json={"class_name": "referee"})
    assert response.status_code == 200, response.text
    record = response.json()
    keeper = record["result"]["detections"][0]
    assert (keeper["class_name"], keeper["source"], keeper["automatic_class"]) == ("referee", "corrected", "goalkeeper")
    assert record["corrected_at"] is not None and client.get(base).json() == record
    assert client.put(f"{base}/detections/det_001/role", json={"class_name": "player"}).status_code == 422  # the ball
    assert client.put(f"{base}/detections/det_000/role", json={"class_name": "coach"}).status_code == 422
    assert client.put(f"{base}/detections/det_999/role", json={"class_name": "player"}).status_code == 404

    # Detecting again keeps the correction on the same person.
    again = client.post(base).json()
    assert again["result"]["detections"][0]["class_name"] == "referee"
    assert again["result"]["detections"][0]["source"] == "corrected" and again["corrected_at"] is not None

    undone = client.delete(f"{base}/detections/det_000/role").json()
    assert undone["result"]["detections"][0]["class_name"] == "goalkeeper"
    assert undone["result"]["detections"][0]["source"] == "automatic" and undone["corrected_at"] is None


def _calibration(incident: dict, pts: int) -> CalibrationRecord:
    """1 px per metre, pitch origin (left goal line, top touchline) at pixel (10, 20), no lens."""
    width, height = incident["frame_image"]["width"], incident["frame_image"]["height"]
    return CalibrationRecord(
        incident_id=incident["id"], updated_at=datetime(2026, 11, 26, tzinfo=timezone.utc),
        frame=CalibrationFrame(video_id=incident["video"]["video_id"], pts=pts, time_exact="0", frame_index=0,
                               width=width, height=height),
        dimensions=PitchDimensions(), points=[],
        homography_pitch_to_image=[[1.0, 0.0, 10.0], [0.0, 1.0, 20.0], [0.0, 0.0, 1.0]],
        homography_image_to_pitch=[[1.0, 0.0, -10.0], [0.0, 1.0, -20.0], [0.0, 0.0, 1.0]])


@pytest.mark.skipif(FFMPEG is None, reason="ffmpeg is not on PATH")
def test_the_frame_calibration_places_people_on_the_pitch(client: TestClient) -> None:
    incident = _incident(client)
    url = f"/api/incidents/{incident['id']}/detection"
    store = client.app.state.incident_store  # type: ignore[attr-defined]
    fake = client.fake  # type: ignore[attr-defined]
    client.post(url)
    assert fake.pitch is None
    store.save_calibration(_calibration(incident, incident["timing"]["pts"] + 1))  # another frame: not used
    assert client.post(url).json()["calibration_updated_at"] is None and fake.pitch is None
    store.save_calibration(_calibration(incident, incident["timing"]["pts"]))
    assert client.post(url).json()["calibration_updated_at"] is not None
    centred = fake.pitch.to_pitch(np.array([[62.5, 54.0], [10.0, 20.0]]))
    assert np.allclose(centred, [[0.0, 0.0], [-52.5, -34.0]]) and fake.pitch.geometry.length == 105.0

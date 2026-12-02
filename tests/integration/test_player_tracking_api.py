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


class StrayDetector(WalkingDetector):
    """The two walking players, and in one frame (the 11th) a third person
    seen too briefly to be tracked."""

    def detect(self, image_rgb: np.ndarray, pitch=None) -> FrameDetections:
        stray = self.calls == 10
        result = super().detect(image_rgb, pitch)
        if not stray:
            return result
        extra = Detection(id="det_002", class_name="player", confidence=0.5, model_label="player",
                          box=BoundingBox(x_min=250, y_min=20, x_max=265, y_max=60))
        return result.model_copy(update={"detections": [*result.detections, extra]})


@pytest.mark.skipif(FFMPEG is None, reason="ffmpeg is not on PATH")
def test_detections_are_put_on_tracks_by_hand_undone_and_carried_over(client: TestClient) -> None:
    client.app.state.player_tracking = PlayerTrackingService(detector=StrayDetector)  # type: ignore[attr-defined]
    incident, video_id = _incident(client)
    url = f"/api/incidents/{incident['id']}/player-tracks"
    body = {"video_id": video_id, "before_s": 0.4, "after_s": 0.4}
    assert client.post(url, json=body).status_code == 202
    record = _wait(client, url)["record"]
    result = record["result"]
    assert [(u["frame_index"], u["detection"]["id"]) for u in result["untracked"]] == [(15, "det_002")]
    assert record["corrections"] == [] and record["tracker_assignment"] is None

    def track_of(result: dict, frame: int, detection_id: str) -> int | None:
        return next((o["track_id"] for o in result["observations"]
                     if o["frame_index"] == frame and o["detection"]["id"] == detection_id), None)

    a, b = track_of(result, 5, "det_000"), track_of(result, 5, "det_001")
    corrections = f"{url}/corrections"
    # Swap the two tracks from frame 12 on.
    swapped = client.post(corrections, json={"frame_index": 12, "detection_id": "det_000", "action": "assign",
                                             "track_id": b, "scope": "forward"})
    assert swapped.status_code == 200, swapped.text
    record = swapped.json()
    assert [track_of(record["result"], f, "det_000") for f in (11, 12, 25)] == [a, b, b]
    assert [track_of(record["result"], f, "det_001") for f in (11, 12, 25)] == [b, a, a]
    assert len(record["corrections"]) == 1 and record["corrections"][0]["from_track_id"] == a
    assert record["tracker_assignment"] is not None and record["corrected_at"] is not None
    assert client.get(f"{url}/record").json()["corrections"] == record["corrections"]
    teams = client.get(f"{url}/teams")
    if teams.status_code == 200:  # teams follow the tracks' IDs
        assert {m["key"] for m in teams.json()["result"]["members"]} == {str(a), str(b)}
    # The stray person becomes a track of their own.
    made = client.post(corrections, json={"frame_index": 15, "detection_id": "det_002", "action": "new",
                                          "scope": "frame"})
    assert made.status_code == 200, made.text
    new_id = made.json()["corrections"][-1]["track_id"]
    assert new_id not in (a, b) and len(made.json()["result"]["tracks"]) == 3
    assert made.json()["result"]["untracked"] == []
    # Nothing to change, unknown detection, unknown track.
    assert client.post(corrections, json={"frame_index": 15, "detection_id": "det_002", "action": "assign",
                                          "track_id": new_id}).status_code == 409
    assert client.post(corrections, json={"frame_index": 15, "detection_id": "det_009",
                                          "action": "remove"}).status_code == 404
    assert client.post(corrections, json={"frame_index": 15, "detection_id": "det_000", "action": "assign",
                                          "track_id": 999}).status_code == 409
    # Undo the last, then tracking again makes the swap again.
    undone = client.delete(f"{corrections}/last")
    assert undone.status_code == 200 and len(undone.json()["corrections"]) == 1
    assert len(undone.json()["result"]["tracks"]) == 2
    client.app.state.player_tracking._detector.calls = 0  # type: ignore[attr-defined]  # the same boxes again
    assert client.post(url, json=body).status_code == 202
    again = _wait(client, url)["record"]
    assert len(again["corrections"]) == 1 and not any("dropped" in w for w in again["result"]["warnings"])
    a2, b2 = track_of(again["result"], 5, "det_000"), track_of(again["result"], 5, "det_001")
    assert track_of(again["result"], 20, "det_000") == b2 and track_of(again["result"], 20, "det_001") == a2
    # Undo all: the tracker's own tracks.
    cleared = client.delete(corrections)
    assert cleared.status_code == 200 and cleared.json()["corrections"] == []
    assert cleared.json()["tracker_assignment"] is None
    assert track_of(cleared.json()["result"], 20, "det_000") == a2
    assert client.delete(corrections).status_code == 409

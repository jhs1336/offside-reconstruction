"""Teams API: classify the incident frame's detections, correct teams by
hand, keep corrections when detecting again, and the tracks' teams from
the tracking job. A fake detector stands in for RF-DETR over a synthetic
video of four red and four blue players."""

from __future__ import annotations

import shutil
import subprocess
import time
from datetime import datetime, timezone
from pathlib import Path

import cv2
import numpy as np
import pytest
from fastapi.testclient import TestClient

from backend.api.detection_service import DetectionService
from backend.api.main import app
from backend.api.player_tracking import PlayerTrackingService
from backend.vision.detection import BoundingBox, Detection, DetectorInfo, FrameDetections, ImageInfo, ModelInfo
from backend.vision.teams import TrackColours
from backend.vision.video import pixel_sha256

FFMPEG = shutil.which("ffmpeg")
W, H = 480, 200
GRASS = (40, 150, 45)  # RGB
RED, BLUE, BLACK = (220, 30, 30), (30, 50, 210), (15, 15, 15)
PEOPLE = [("player", RED, 20 + 50 * k) for k in range(4)] + [("player", BLUE, 230 + 50 * k) for k in range(4)] + [
    ("referee", BLACK, 440)]


def boxes(shift: float = 0.0) -> list[BoundingBox]:
    return [BoundingBox(x_min=x + shift, y_min=60, x_max=x + shift + 24, y_max=140) for _, _, x in PEOPLE]


def frame_image() -> np.ndarray:
    image = np.zeros((H, W, 3), np.uint8)
    image[:] = GRASS
    for (_, kit, _), b in zip(PEOPLE, boxes()):
        image[int(b.y_min):int(b.y_min) + 50, int(b.x_min):int(b.x_max)] = kit
    return image


class KitDetector:
    """The nine painted people, in order; ``shift`` moves the boxes a little
    and ``prefix`` renames them, as a new detector run would."""

    def __init__(self) -> None:
        self.shift = 0.0
        self.prefix = "det"

    def load(self) -> None:
        pass

    def detect(self, image_rgb: np.ndarray, pitch=None) -> FrameDetections:
        detections = [Detection(id=f"{self.prefix}_{k:03d}", class_name=cls, confidence=0.9, model_label=cls, box=b,
                                class_scores={cls: 0.9})
                      for k, ((cls, _, _), b) in enumerate(zip(PEOPLE, boxes(self.shift)))]
        info = DetectorInfo(name="fake", package="none", package_version=None, device="cpu",
                            models=[ModelInfo(role="detection", architecture="Fake", weights="none", trained_on="test",
                                              input_size=(H, W), labels=["player", "referee"])],
                            keep_threshold=0.15, thresholds={"player": 0.5, "referee": 0.5},
                            classes=["player", "referee"])
        return FrameDetections(created_at=datetime.now(timezone.utc),
                               image=ImageInfo(width=W, height=H, pixel_sha256=pixel_sha256(image_rgb)),
                               detector=info, detections=detections, elapsed_s=0.0)


@pytest.fixture
def client(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    root = tmp_path / "media"
    root.mkdir()
    monkeypatch.setenv("OFFSIDE_MEDIA_ROOTS", str(root))
    monkeypatch.setenv("OFFSIDE_INCIDENTS_DIR", str(tmp_path / "incidents"))
    with TestClient(app) as test_client:
        test_client.media_root = root  # type: ignore[attr-defined]
        detector = KitDetector()
        test_client.detector = detector  # type: ignore[attr-defined]
        test_client.app.state.detection = DetectionService(lambda: detector, roles=lambda: True)  # type: ignore[attr-defined]
        test_client.app.state.player_tracking = PlayerTrackingService(detector=lambda: detector)  # type: ignore[attr-defined]
        yield test_client


def _incident(client: TestClient) -> tuple[dict, str]:
    folder = client.media_root  # type: ignore[attr-defined]
    bgr = cv2.cvtColor(frame_image(), cv2.COLOR_RGB2BGR)
    for i in range(12):
        cv2.imwrite(str(folder / f"f{i:03d}.png"), bgr)
    clip = folder / "clip.mkv"
    subprocess.run([FFMPEG, "-hide_banner", "-nostdin", "-loglevel", "error", "-y", "-framerate", "25",
                    "-i", str(folder / "f%03d.png"), "-c:v", "libx264", "-crf", "10", "-pix_fmt", "yuv444p",
                    str(clip)], check=True)
    video_id = client.post("/api/videos", json={"source": {"kind": "local_path", "path": str(clip)}}).json()["id"]
    deadline = time.monotonic() + 30
    while client.get(f"/api/videos/{video_id}").json()["status"] == "probing":
        assert time.monotonic() < deadline
        time.sleep(0.05)
    pts = client.get(f"/api/videos/{video_id}/frames").json()["pts"][6]
    response = client.post("/api/incidents", json={"video_id": video_id, "pts": pts})
    assert response.status_code == 201, response.text
    return response.json(), video_id


def _teams(record: dict) -> dict[str, int | None]:
    return {m["key"]: m["team"] for m in record["result"]["members"]}


def test_unknown_incident_and_no_detections() -> None:
    with TestClient(app) as client:
        assert client.post("/api/incidents/inc_" + "0" * 32 + "/teams").status_code == 404
        assert client.get("/api/incidents/inc_" + "0" * 32 + "/teams").status_code == 404


@pytest.mark.skipif(FFMPEG is None, reason="ffmpeg is not on PATH")
def test_frame_teams_are_classified_corrected_and_kept_when_detecting_again(client: TestClient) -> None:
    incident, _ = _incident(client)
    url = f"/api/incidents/{incident['id']}/teams"
    assert client.get(url).json() == {"state": "none", "record": None}
    assert client.post(url).status_code == 409  # nothing detected yet
    assert client.post(f"/api/incidents/{incident['id']}/detection").status_code == 200

    response = client.post(url)
    assert response.status_code == 200, response.text
    record = response.json()
    teams = _teams(record)
    red, blue = teams["det_000"], teams["det_004"]
    assert red != blue and None not in (red, blue)
    assert all(teams[f"det_{k:03d}"] == red for k in range(4))
    assert all(teams[f"det_{k:03d}"] == blue for k in range(4, 8))
    assert teams["det_008"] is None
    assert [k["members"] for k in record["result"]["teams"]] == [4, 4]
    assert client.get(url).json()["state"] == "current"

    # One red player put in blue's team by hand, the referee in red's.
    moved = client.put(f"{url}/members/det_001", json={"team": blue})
    assert moved.status_code == 200, moved.text
    client.put(f"{url}/members/det_008", json={"team": red})
    record = client.get(url).json()["record"]
    teams = _teams(record)
    assert teams["det_001"] == blue and teams["det_008"] == red and teams["det_000"] == red
    member = next(m for m in record["result"]["members"] if m["key"] == "det_001")
    assert member["source"] == "corrected" and member["automatic_team"] == red and record["corrected_at"]
    assert client.put(f"{url}/members/nope", json={"team": 0}).status_code == 404
    assert client.put(f"{url}/members/det_001", json={"team": 2}).status_code == 422

    # Detecting again renames and moves the boxes: the teams are stale, and
    # classifying again keeps both corrections and team numbers.
    client.detector.prefix, client.detector.shift = "new", 1.0  # type: ignore[attr-defined]
    assert client.post(f"/api/incidents/{incident['id']}/detection").status_code == 200
    assert client.get(url).json()["state"] == "stale"
    teams = _teams(client.post(url).json())
    assert teams["new_001"] == blue and teams["new_008"] == red and teams["new_000"] == red and teams["new_004"] == blue

    # Back to automatic.
    reset = client.delete(f"{url}/members/new_001").json()
    assert _teams(reset)["new_001"] == red


@pytest.mark.skipif(FFMPEG is None, reason="ffmpeg is not on PATH")
def test_tracking_puts_the_tracks_in_teams(client: TestClient) -> None:
    incident, video_id = _incident(client)
    url = f"/api/incidents/{incident['id']}/player-tracks"
    assert client.get(f"{url}/teams").status_code == 404
    assert client.post(url, json={"video_id": video_id, "before_s": 0.2, "after_s": 0.2}).status_code == 202
    deadline = time.monotonic() + 60
    while (body := client.get(url).json())["state"] == "running":
        assert time.monotonic() < deadline
        time.sleep(0.1)
    assert body["state"] == "done", body
    tracks = body["record"]["result"]
    response = client.get(f"{url}/teams")
    assert response.status_code == 200, response.text
    record = response.json()
    assert record["tracks_created_at"] == body["record"]["created_at"]
    by_box = {o["track_id"]: o["detection"]["box"]["x_min"] for o in tracks["observations"]}
    teams = {int(k): v for k, v in _teams(record).items()}
    red = {teams[t] for t, x in by_box.items() if x < 200}
    blue = {teams[t] for t, x in by_box.items() if 200 <= x < 420}
    assert len(red) == 1 and len(blue) == 1 and red != blue
    assert [m["observations"] for m in record["result"]["members"]][0] >= 2

    first = min(t for t, x in by_box.items() if x < 200)
    (other,) = blue
    changed = client.put(f"{url}/teams/tracks/{first}", json={"team": other})
    assert changed.status_code == 200 and {int(k): v for k, v in _teams(changed.json()).items()}[first] == other
    assert client.put(f"{url}/teams/tracks/999", json={"team": 0}).status_code == 404

    # Tracking again carries the correction to the new track of the same person.
    assert client.post(url, json={"video_id": video_id, "before_s": 0.2, "after_s": 0.2}).status_code == 202
    while client.get(url).json()["state"] == "running":
        time.sleep(0.1)
    again = client.get(f"{url}/teams").json()
    corrected = [m for m in again["result"]["members"] if m["source"] == "corrected"]
    assert len(corrected) == 1 and corrected[0]["team"] == other


@pytest.mark.skipif(FFMPEG is None, reason="ffmpeg is not on PATH")
def test_a_team_set_by_hand_outlives_a_run_with_no_readable_clothing(client: TestClient,
                                                                     monkeypatch: pytest.MonkeyPatch) -> None:
    incident, video_id = _incident(client)
    url = f"/api/incidents/{incident['id']}/player-tracks"

    def track() -> dict:
        assert client.post(url, json={"video_id": video_id, "before_s": 0.2, "after_s": 0.2}).status_code == 202
        deadline = time.monotonic() + 60
        while (body := client.get(url).json())["state"] == "running":
            assert time.monotonic() < deadline
            time.sleep(0.1)
        assert body["state"] == "done", body
        teams = client.get(f"{url}/teams").json()
        assert teams["tracks_created_at"] == body["record"]["created_at"]
        return teams["result"]

    def by_hand(result: dict) -> list:
        return [m["team"] for m in result["members"] if m["source"] == "corrected"]

    member = next(m for m in track()["members"] if m["class_name"] == "player")
    other = 1 - member["team"]
    assert client.put(f"{url}/teams/tracks/{member['key']}", json={"team": other}).status_code == 200
    with monkeypatch.context() as unreadable:
        unreadable.setattr(TrackColours, "observe", lambda self, *args: None)
        result = track()
    assert by_hand(result) == [other]
    others = [m for m in result["members"] if m["class_name"] == "player" and m["source"] != "corrected"]
    assert len(others) == 7 and {(m["team"], m["reason"]) for m in others} == {(None, "no_colour")}
    assert by_hand(track()) == [other]

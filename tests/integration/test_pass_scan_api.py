"""Pass-scan API: scan a stretch of a video chunk by chunk for touches,
list and read scans, stop and resume, delete, and create an incident from
a suggested touch. A scripted ball detector (a ball rolling right, then
kicked down and to the left at frame 30) stands in for the network, so
the test checks the plumbing, not accuracy. Each frame's index is written
into its top-left corner, so the detector knows the frame whichever chunk
reads it."""

from __future__ import annotations

import json
import shutil
import subprocess
import time
from pathlib import Path

import cv2
import numpy as np
import pytest
from fastapi.testclient import TestClient

from backend.api.main import app
from backend.api.pass_scan import PassScanService
from backend.vision.passes.pipeline import ScanSettings

FFMPEG = shutil.which("ffmpeg")
W, H = 320, 180
FRAMES = 60
KICK = 30


def ball_at(frame: int) -> tuple[float, float]:
    if frame < KICK:
        return 40 + 3 * frame, 90
    return 40 + 3 * KICK - 6 * (frame - KICK), 90 + 2 * (frame - KICK)


class KickedBall:
    temporal = False

    def detect(self, image, previous=None, following=None) -> np.ndarray:
        frame = int(round(float(image[2:14, 2:14].mean()) / 4))
        x, y = ball_at(frame)
        return np.array([[x, y, 6, 6, 0.8]])

    def info(self) -> dict:
        return {"name": "kicked", "keep_threshold": 0.05}


@pytest.fixture
def client(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    root = tmp_path / "media"
    root.mkdir()
    monkeypatch.setenv("OFFSIDE_MEDIA_ROOTS", str(root))
    monkeypatch.setenv("OFFSIDE_INCIDENTS_DIR", str(tmp_path / "incidents"))
    monkeypatch.setenv("OFFSIDE_VIDEOS_DIR", str(tmp_path / "videos"))
    with TestClient(app) as test_client:
        detector = KickedBall()
        test_client.app.state.pass_scans = PassScanService(  # type: ignore[attr-defined]
            ball_detector=lambda: (detector, 0.5, None), settings=ScanSettings(chunk_frames=25, overlap=10))
        test_client.media_root = root  # type: ignore[attr-defined]
        yield test_client


def _video(client: TestClient) -> tuple[str, list[int]]:
    folder = client.media_root  # type: ignore[attr-defined]
    rng = np.random.default_rng(0)
    texture = cv2.GaussianBlur(rng.integers(0, 255, (H, W, 3), dtype=np.uint8), (3, 3), 0)
    for i in range(FRAMES):
        image = texture.copy()
        image[:16, :16] = 4 * i
        cv2.imwrite(str(folder / f"f{i:03d}.png"), image)
    clip = folder / "clip.mkv"
    subprocess.run([FFMPEG, "-hide_banner", "-nostdin", "-loglevel", "error", "-y", "-framerate", "25",
                    "-i", str(folder / "f%03d.png"), "-c:v", "libx264", "-crf", "8", "-pix_fmt", "yuv444p",
                    str(clip)], check=True)
    video_id = client.post("/api/videos", json={"source": {"kind": "local_path", "path": str(clip)}}).json()["id"]
    deadline = time.monotonic() + 30
    while client.get(f"/api/videos/{video_id}").json()["status"] == "probing":
        assert time.monotonic() < deadline
        time.sleep(0.05)
    return video_id, client.get(f"/api/videos/{video_id}/frames").json()["pts"]


def _wait(client: TestClient, url: str) -> dict:
    deadline = time.monotonic() + 120
    while True:
        body = client.get(url).json()
        if body["scan"]["state"] not in ("running", "stopping"):
            return body
        assert time.monotonic() < deadline
        time.sleep(0.1)


@pytest.mark.skipif(FFMPEG is None, reason="ffmpeg is not on PATH")
def test_scan_finds_the_kick_and_makes_an_incident(client: TestClient) -> None:
    video_id, pts = _video(client)
    base = f"/api/videos/{video_id}/pass-scans"
    assert client.get(base).json() == {"scans": [], "seconds_per_frame": None}
    started = client.post(base, json={"players": False})
    assert started.status_code == 202, started.text
    scan_id = started.json()["scan"]["id"]
    assert client.post(base, json={"players": False}).status_code in (202, 409)  # one at a time
    body = _wait(client, f"{base}/{scan_id}")
    assert body["scan"]["state"] == "done", body["scan"]
    assert body["scan"]["whole_video"] and body["scan"]["progress"]["done_frames"] == FRAMES
    assert body["record"]["done"] == [0, 25, 50]
    touches = body["touches"]
    kicks = [t for t in touches if abs(t["contact_time"] - KICK) <= 1.5]
    assert len(kicks) == 1, touches
    kick = kicks[0]
    assert abs(kick["frame_index"] - KICK) <= 1 and kick["pts"] == pts[kick["frame_index"]]
    assert kick["frame_source"] == "refined" and kick["part"] is None
    # Stage 2: the window's frames ranked, the most likely made the touch's frame.
    refined = kick["refinement"]
    assert kick["stage1_frame_index"] is not None and kick["id"] == f"t{kick['stage1_frame_index']}"
    frames = [f["frame_index"] for f in refined["frames"]]
    assert frames == list(range(refined["first_frame_index"], refined["last_frame_index"] + 1))
    assert sum(f["probability"] for f in refined["frames"]) == pytest.approx(1.0, abs=1e-3)
    assert refined["candidates"][0] == kick["frame_index"] and all(f in frames for f in refined["candidates"])
    assert all(f["ball_source"] == "detected" for f in refined["frames"])
    assert body["record"]["settings"]["frame_model"]
    assert [s["id"] for s in client.get(base).json()["scans"]] == [scan_id]

    # Confirm a frame next to the suggestion: a new incident records where it came from.
    chosen = kick["frame_index"] + 1
    made = client.post("/api/incidents", json={"video_id": video_id, "pts": pts[chosen],
                                               "candidate": {"scan_id": scan_id, "touch_id": kick["id"]}})
    assert made.status_code == 201, made.text
    incident = made.json()
    assert incident["selection_method"] == "automatic_candidate_confirmed"
    assert incident["candidate"]["touch_id"] == kick["id"] and incident["candidate"]["offset_frames"] == 1
    assert incident["candidate"]["stage1_frame_index"] == kick["stage1_frame_index"]
    assert incident["candidate"]["candidate_frames"] == refined["candidates"]
    by_frame = {f["frame_index"]: f["probability"] for f in refined["frames"]}
    assert incident["candidate"]["chosen_probability"] == by_frame.get(chosen)
    where = {f["frame_index"]: f["ball"] for f in refined["frames"]}
    assert incident["candidate"]["ball"] == where.get(chosen) and incident["candidate"]["ball_source"] == "detected"
    # Nobody looked for the players here. Had they, the incident would know whom the pass was for,
    # and one from before that was kept learns it when it is opened.
    assert incident["candidate"]["receiver"] is None
    player = {"box": [10, 20, 30, 80], "last_box": [12, 20, 32, 80], "last_frame_index": KICK + 9}
    for path in client.app.state.video_store.root.glob(f"**/{scan_id}/chunks/*.json"):
        chunk = json.loads(path.read_text(encoding="utf-8"))
        if any(t["id"] == kick["id"] for t in chunk["touches"]):
            chunk["passes"] = [{"id": "p1", "touch_id": kick["id"], "frame_index": kick["frame_index"], "end_frame_index": KICK + 9,
                                "outcome": "unseen", "confidence": 0.9, "shown": True, "passer": player, "receiver": player,
                                "receiver_probability": 0.6, "options": [{"person": player, "probability": 0.6, "angle_deg": 4, "miss_m": 1.5, "now_m": 2}]}]
            path.write_text(json.dumps(chunk), encoding="utf-8")
    assert client.post(f"/api/incidents/{incident['id']}/open").status_code == 200
    told = client.get(f"/api/incidents/{incident['id']}").json()["candidate"]["receiver"]
    assert told == {"box": [10, 20, 30, 80], "probability": 0.6, "angle_deg": 4, "miss_m": 1.5}

    bad = client.post("/api/incidents", json={"video_id": video_id, "pts": pts[5],
                                              "candidate": {"scan_id": scan_id, "touch_id": "t999"}})
    assert bad.status_code == 422
    plain = client.post("/api/incidents", json={"video_id": video_id, "pts": pts[5]}).json()
    assert plain["selection_method"] == "manual_frame_selection" and plain["candidate"] is None
    methods = {item["id"]: item["selection_method"] for item in client.get("/api/incidents").json()}
    assert methods == {incident["id"]: "automatic_candidate_confirmed", plain["id"]: "manual_frame_selection"}

    assert client.delete(f"{base}/{scan_id}").json() == {"deleted": scan_id}
    assert client.get(f"{base}/{scan_id}").status_code == 404


@pytest.mark.skipif(FFMPEG is None, reason="ffmpeg is not on PATH")
def test_stop_and_resume_a_stretch(client: TestClient) -> None:
    video_id, pts = _video(client)
    base = f"/api/videos/{video_id}/pass-scans"
    assert client.post(base, json={"start_pts": pts[10], "end_pts": pts[12]}).status_code == 422
    scan_id = client.post(base, json={"start_pts": pts[5], "end_pts": pts[54], "players": False}).json()["scan"]["id"]
    client.post(f"{base}/{scan_id}/stop")
    body = _wait(client, f"{base}/{scan_id}")
    assert body["scan"]["state"] in ("stopped", "done")
    assert body["record"]["first_frame_index"] == 5 and body["record"]["last_frame_index"] == 54
    if body["scan"]["state"] == "stopped":
        assert client.post(f"{base}/{scan_id}/resume").status_code == 202
        body = _wait(client, f"{base}/{scan_id}")
    assert body["scan"]["state"] == "done" and body["record"]["done"] == [5, 30]
    assert client.post(f"{base}/{scan_id}/resume").status_code == 409
    assert all(5 <= t["frame_index"] <= 54 for t in body["touches"])
    assert client.get(f"/api/videos/{video_id}/pass-scans/scan_0000000000000000").status_code == 404


def _spotter_network(clip: np.ndarray) -> np.ndarray:
    """A pass, very likely, one frame after the kick; nothing elsewhere."""
    from backend.vision.passes.spotter import COLUMNS

    out = np.zeros((len(clip), len(COLUMNS)))
    out[:, 0] = 1.0
    for j, image in enumerate(clip):
        if int(round(float(image[:, 2:14, 2:14].mean()) / 4)) == KICK + 1:
            out[j, 0], out[j, COLUMNS.index("PASS")] = 0.1, 0.9
    return out


@pytest.mark.skipif(FFMPEG is None, reason="ffmpeg is not on PATH")
def test_the_spotter_gives_the_frame_and_the_action(client: TestClient) -> None:
    from backend.vision.passes.spotter import Spotter

    detector = KickedBall()
    spotter = Spotter(_spotter_network, {"model": "stub"}, clip=8, step=2, size=(W, H))
    client.app.state.pass_scans = PassScanService(  # type: ignore[attr-defined]
        ball_detector=lambda: (detector, 0.5, None),
        settings=ScanSettings(chunk_frames=25, overlap=10, rule="spotter", stage2=False), spotter=lambda: spotter)
    video_id, _ = _video(client)
    base = f"/api/videos/{video_id}/pass-scans"
    scan_id = client.post(base, json={"players": False}).json()["scan"]["id"]
    body = _wait(client, f"{base}/{scan_id}")
    assert body["scan"]["state"] == "done", body["scan"]
    assert body["record"]["settings"]["spotter"] == {"model": "stub"}
    kick, = [t for t in body["touches"] if abs(t["frame_index"] - KICK) <= 2]
    assert kick["frame_index"] == KICK + 1 and kick["frame_source"] == "spotter"
    assert kick["action"] == "PASS" and kick["kind"] == "pass" and kick["spotter_score"] == pytest.approx(0.9)
    chunks = client.app.state.video_store.chunks(video_id, scan_id)  # type: ignore[attr-defined]
    assert all(c.spotter is not None and len(c.spotter.probs) == c.last_frame_index - c.first_frame_index + 1
               for c in chunks)


@pytest.mark.skipif(FFMPEG is None, reason="ffmpeg is not on PATH")
def test_a_scan_without_the_spotter_says_why(client: TestClient) -> None:
    from backend.vision.passes.spotter import SpotterUnavailable

    def missing():
        raise SpotterUnavailable("No ball-action spotter checkpoint at models/x.pt.")

    detector = KickedBall()
    client.app.state.pass_scans = PassScanService(  # type: ignore[attr-defined]
        ball_detector=lambda: (detector, 0.5, None), settings=ScanSettings(chunk_frames=25, overlap=10),
        spotter=missing)
    video_id, _ = _video(client)
    base = f"/api/videos/{video_id}/pass-scans"
    scan_id = client.post(base, json={"players": False}).json()["scan"]["id"]
    body = _wait(client, f"{base}/{scan_id}")
    assert body["scan"]["state"] == "done"
    assert any("ball-action spotter was not used" in w for w in body["record"]["warnings"])
    assert any(abs(t["frame_index"] - KICK) <= 1 and t["frame_source"] != "spotter" for t in body["touches"])


@pytest.mark.skipif(FFMPEG is None, reason="ffmpeg is not on PATH")
def test_a_search_made_from_where_the_user_had_stopped_can_still_be_read(client: TestClient) -> None:
    """For two days searches could be made that way. They hold passes like any
    other, but nobody can ask for one now."""
    import json

    video_id, pts = _video(client)
    base = f"/api/videos/{video_id}/pass-scans"
    scan_id = client.post(base, json={"players": False}).json()["scan"]["id"]
    before = _wait(client, f"{base}/{scan_id}")
    folder, = client.app.state.video_store.root.glob(f"**/{scan_id}")  # type: ignore[attr-defined]
    path, chunk = folder / "scan.json", next((folder / "chunks").glob("*.json"))
    record = json.loads(path.read_text(encoding="utf-8"))
    record |= {"focus_frame_index": KICK, "request": record["request"] | {"focus_pts": pts[KICK], "instead": True}}
    path.write_text(json.dumps(record), encoding="utf-8")
    chunk.write_text(json.dumps(json.loads(chunk.read_text(encoding="utf-8")) | {"searched": None}), encoding="utf-8")
    assert client.get(f"{base}/{scan_id}").json() == before
    assert client.post(base, json={"focus_pts": pts[KICK]}).status_code == 422


def test_how_long_a_search_will_take_is_told_from_the_last_ones() -> None:
    from types import SimpleNamespace

    from backend.api.pass_scan import SEARCH, _pace

    def scan(seconds: float, frames: int = 200, now: bool = True):
        record = SimpleNamespace(settings={"search": SEARCH} if now else {})
        return record, [SimpleNamespace(first_frame_index=0, last_frame_index=frames - 1, elapsed_s=seconds)]

    assert _pace([]) is None and _pace([scan(9, 50), scan(130, now=False)]) is None
    assert _pace([scan(40), scan(60), scan(50)]) == 0.25
    assert _pace([scan(40)] * 5 + [scan(400)]) == 0.2

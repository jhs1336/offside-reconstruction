"""Video API tests: register a clip by local path, then read frames back.

Each test points OFFSIDE_MEDIA_ROOTS at its own temporary folder, so the
allowed-folder check is exercised for real.
"""

from __future__ import annotations

import io
import shutil
import subprocess
import time
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from PIL import Image

from backend.api.main import app

FFMPEG = shutil.which("ffmpeg")
pytestmark = pytest.mark.skipif(FFMPEG is None, reason="ffmpeg is not on PATH")

# 5 frames 40 ms apart, then 5 frames 80 ms apart (variable frame rate).
VFR_FILTER = "setpts='if(lt(N,5),N*0.04,0.2+(N-5)*0.08)/TB'"
VFR_TIMES = [0.0, 0.04, 0.08, 0.12, 0.16, 0.2, 0.28, 0.36, 0.44, 0.52]


@pytest.fixture
def media(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    root = tmp_path / "media"
    root.mkdir()
    subprocess.run(
        [
            FFMPEG, "-hide_banner", "-nostdin", "-loglevel", "error", "-y",
            "-f", "lavfi", "-i", "testsrc=size=160x120:rate=25", "-frames:v", "10",
            "-vf", VFR_FILTER, "-fps_mode", "passthrough",
            "-c:v", "libx264", "-pix_fmt", "yuv420p", str(root / "clip.mkv"),
        ],
        check=True,
    )
    monkeypatch.setenv("OFFSIDE_MEDIA_ROOTS", str(root))
    return root


@pytest.fixture
def client(media: Path):
    with TestClient(app) as test_client:  # runs the lifespan (registry, roots)
        yield test_client


def _register(client: TestClient, path: Path | str):
    return client.post("/api/videos", json={"source": {"kind": "local_path", "path": str(path)}})


def _wait(client: TestClient, video_id: str, timeout: float = 20.0) -> dict:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        body = client.get(f"/api/videos/{video_id}").json()
        if body["status"] != "probing":
            return body
        time.sleep(0.05)
    raise AssertionError("video never finished probing")


@pytest.fixture
def video(client: TestClient, media: Path) -> dict:
    response = _register(client, media / "clip.mkv")
    assert response.status_code == 202
    body = _wait(client, response.json()["id"])
    assert body["status"] == "ready", body
    return body


def test_registered_video_reports_measured_timing(video: dict) -> None:
    details = video["details"]
    assert video["source_kind"] == "local_path"
    assert video["file_name"] == "clip.mkv"
    assert (details["width"], details["height"]) == (160, 120)
    assert details["frame_count"] == 10
    assert details["is_variable_frame_rate"] is True
    assert details["last_time_s"] == pytest.approx(0.52)


def test_lists_the_video_files_of_the_media_folders(client: TestClient, media: Path) -> None:
    (media / "match" / ".cache").mkdir(parents=True)
    (media / "match" / "half.MP4").write_bytes(b"not probed")
    (media / "match" / "notes.txt").write_text("not a video")
    (media / "match" / ".cache" / "hidden.mkv").write_bytes(b"")
    files = {f["file_name"]: f for f in client.get("/api/videos").json()}
    assert "notes.txt" not in files and "hidden.mkv" not in files
    half = files["half.MP4"]
    assert half["folder"] == "match" and half["size_bytes"] == len(b"not probed")
    assert Path(half["path"]) == (media / "match" / "half.MP4").resolve()


def test_registering_the_same_file_twice_reuses_the_entry(
    client: TestClient, media: Path, video: dict
) -> None:
    assert _register(client, media / "clip.mkv").json()["id"] == video["id"]


def test_frame_list_uses_real_pts(client: TestClient, video: dict) -> None:
    body = client.get(f"/api/videos/{video['id']}/frames").json()
    tb = body["time_base"]
    times = [p * tb["numerator"] / tb["denominator"] for p in body["pts"]]
    assert times == pytest.approx(VFR_TIMES)


def test_frame_at_time_and_neighbours(client: TestClient, video: dict) -> None:
    vid = video["id"]
    ref = client.get(f"/api/videos/{vid}/frames/at", params={"time": "0.3"}).json()
    assert ref["time_s"] == pytest.approx(0.28)
    assert ref["position"] == 6

    nxt = client.get(f"/api/videos/{vid}/frames/{ref['next_pts']}").json()
    assert nxt["time_s"] == pytest.approx(0.36)
    assert nxt["previous_pts"] == ref["pts"]

    exact = client.get(f"/api/videos/{vid}/frames/at", params={"time": "0.36"}).json()
    assert exact["pts"] == nxt["pts"]  # an exact frame time is not rounded down

    first = client.get(f"/api/videos/{vid}/frames/at", params={"time": "-1"}).json()
    assert first["position"] == 0 and first["previous_pts"] is None


@pytest.mark.parametrize("bad", ["abc", "nan", "inf", "1e999999999"])
def test_bad_times_are_rejected(client: TestClient, video: dict, bad: str) -> None:
    response = client.get(f"/api/videos/{video['id']}/frames/at", params={"time": bad})
    assert response.status_code == 422


def test_frame_image_full_size_resized_and_thumbnail(client: TestClient, video: dict) -> None:
    vid = video["id"]
    pts = client.get(f"/api/videos/{vid}/frames/at", params={"time": "0.3"}).json()["pts"]

    full = client.get(f"/api/videos/{vid}/frames/{pts}/image", params={"format": "png"})
    assert full.status_code == 200
    assert full.headers["content-type"] == "image/png"
    assert full.headers["x-frame-pts"] == str(pts)
    assert Image.open(io.BytesIO(full.content)).size == (160, 120)

    small = client.get(f"/api/videos/{vid}/frames/{pts}/image", params={"max_width": 80})
    assert Image.open(io.BytesIO(small.content)).size == (80, 60)
    assert small.headers["x-frame-scale"] == "0.5,0.5"

    thumb = client.get(f"/api/videos/{vid}/frames/{pts}/thumbnail", params={"size": 40})
    assert thumb.headers["content-type"] == "image/jpeg"
    assert Image.open(io.BytesIO(thumb.content)).size == (40, 30)


def test_unknown_video_and_frame_are_404(client: TestClient, video: dict) -> None:
    assert client.get("/api/videos/nope").status_code == 404
    assert client.get("/api/videos/nope/frames").status_code == 404
    assert client.get(f"/api/videos/{video['id']}/frames/123456789").status_code == 404
    assert client.get(f"/api/videos/{video['id']}/frames/123456789/image").status_code == 404


def test_paths_outside_the_media_folders_are_refused(
    client: TestClient, tmp_path: Path
) -> None:
    outside = tmp_path / "outside.mkv"
    outside.write_bytes(b"x")
    assert _register(client, outside).status_code == 403


def test_relative_and_missing_paths_are_rejected(client: TestClient, media: Path) -> None:
    assert _register(client, "clip.mkv").status_code == 400
    assert _register(client, media / "missing.mkv").status_code == 400
    # Only the "local_path" source kind exists so far.
    assert client.post("/api/videos", json={"source": {"kind": "upload"}}).status_code == 422


def test_a_file_that_is_not_a_video_fails_probing(client: TestClient, media: Path) -> None:
    junk = media / "notes.mkv"
    junk.write_text("not a video")
    body = _wait(client, _register(client, junk).json()["id"])
    assert body["status"] == "failed"
    assert body["error"]
    assert client.get(f"/api/videos/{body['id']}/frames").status_code == 409

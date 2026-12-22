"""Incident storage tests: select a frame by PTS, store it, reopen and verify it.

Uses a variable-frame-rate clip, so the stored timing must come from real PTS
(frame index 6 is at 0.28 s, not 6 / 25 = 0.24 s).
"""

from __future__ import annotations

import io
import json
import shutil
import subprocess
import time
from pathlib import Path

import av
import numpy as np
import pytest
from fastapi.testclient import TestClient
from PIL import Image

from backend.api.main import app

FFMPEG = shutil.which("ffmpeg")
pytestmark = pytest.mark.skipif(FFMPEG is None, reason="ffmpeg is not on PATH")

VFR_FILTER = "setpts='if(lt(N,5),N*0.04,0.2+(N-5)*0.08)/TB'"


def _make_clip(path: Path, frames: int = 10) -> None:
    subprocess.run(
        [
            FFMPEG, "-hide_banner", "-nostdin", "-loglevel", "error", "-y",
            "-f", "lavfi", "-i", "testsrc=size=160x120:rate=25", "-frames:v", str(frames),
            "-vf", VFR_FILTER, "-fps_mode", "passthrough",
            "-c:v", "libx264", "-pix_fmt", "yuv420p", str(path),
        ],
        check=True,
    )


@pytest.fixture
def media(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    root = tmp_path / "media"
    root.mkdir()
    _make_clip(root / "clip.mkv")
    monkeypatch.setenv("OFFSIDE_MEDIA_ROOTS", str(root))
    monkeypatch.setenv("OFFSIDE_INCIDENTS_DIR", str(tmp_path / "incidents"))
    return root


@pytest.fixture
def client(media: Path):
    with TestClient(app) as test_client:
        yield test_client


def _wait(client: TestClient, video_id: str) -> dict:
    deadline = time.monotonic() + 20
    while time.monotonic() < deadline:
        body = client.get(f"/api/videos/{video_id}").json()
        if body["status"] != "probing":
            return body
        time.sleep(0.05)
    raise AssertionError("video never finished probing")


def _load(client: TestClient, path: Path) -> dict:
    body = {"source": {"kind": "local_path", "path": str(path)}}
    video = _wait(client, client.post("/api/videos", json=body).json()["id"])
    assert video["status"] == "ready", video
    return video


def _pts_at(client: TestClient, video_id: str, seconds: str) -> int:
    return client.get(f"/api/videos/{video_id}/frames/at", params={"time": seconds}).json()["pts"]


def _truth(path: Path, pts: int) -> np.ndarray:
    with av.open(str(path)) as container:
        for frame in container.decode(container.streams.video[0]):
            if frame.pts == pts:
                return frame.to_ndarray(format="rgb24")
    raise AssertionError(f"PTS {pts} not found")


@pytest.fixture
def incident(client: TestClient, media: Path) -> dict:
    video = _load(client, media / "clip.mkv")
    pts = _pts_at(client, video["id"], "0.3")
    body = {
        "video_id": video["id"],
        "pts": pts,
        "annotations": {
            "note": "Pass played by the number 9",
            "points": [{"label": "ball", "x": 80.5, "y": 60.25}],
        },
    }
    response = client.post("/api/incidents", json=body)
    assert response.status_code == 201, response.text
    return response.json()


def test_video_id_comes_from_file_content(client: TestClient, media: Path) -> None:
    first = _load(client, media / "clip.mkv")
    copy = media / "copy.mkv"
    shutil.copyfile(media / "clip.mkv", copy)
    assert first["id"].startswith("vid_")
    assert _load(client, copy)["id"] == first["id"]  # same bytes, same ID

    _make_clip(media / "other.mkv", frames=8)
    assert _load(client, media / "other.mkv")["id"] != first["id"]


def test_stored_timing_comes_from_real_pts(incident: dict) -> None:
    timing = incident["timing"]
    assert timing["pts"] == 280
    assert timing["time_base"] == {"numerator": 1, "denominator": 1000}
    assert timing["time_exact"] == "7/25"  # 280/1000 s, exact
    assert timing["time_s"] == pytest.approx(0.28)
    assert timing["frame_index"] == 6  # not round(0.28 * 25) = 7
    assert timing["frame_count"] == 10
    assert timing["first_frame_pts"] == 0
    assert timing["is_variable_frame_rate"] is True


def test_stored_video_record(incident: dict, media: Path) -> None:
    video = incident["video"]
    assert video["video_id"].startswith("vid_")
    assert Path(video["source_path"]) == (media / "clip.mkv").resolve()
    assert video["size_bytes"] == (media / "clip.mkv").stat().st_size
    assert video["fingerprint"]["method"] == "sampled-sha256-v1"
    assert (video["width"], video["height"]) == (160, 120)
    assert video["probe_tool"]["pyav_version"]
    assert incident["selection_method"] == "manual_frame_selection"


def test_stored_frame_is_the_exact_decoded_frame(
    client: TestClient, incident: dict, media: Path
) -> None:
    response = client.get(f"/api/incidents/{incident['id']}/frame")
    assert response.status_code == 200
    assert response.headers["content-type"] == "image/png"
    stored = np.asarray(Image.open(io.BytesIO(response.content)).convert("RGB"))
    assert np.array_equal(stored, _truth(media / "clip.mkv", incident["timing"]["pts"]))
    assert incident["frame_image"]["width"] == 160
    assert len(incident["frame_image"]["pixel_sha256"]) == 64


def test_thumbnail_is_a_small_jpeg_of_the_stored_frame(client: TestClient, incident: dict) -> None:
    response = client.get(f"/api/incidents/{incident['id']}/thumbnail", params={"size": 64})
    assert response.status_code == 200
    assert response.headers["content-type"] == "image/jpeg"
    small = Image.open(io.BytesIO(response.content))
    assert max(small.size) == 64
    width, height = incident["frame_image"]["width"], incident["frame_image"]["height"]
    assert small.size[0] / small.size[1] == pytest.approx(width / height, abs=0.05)
    assert client.get("/api/incidents/inc_missing/thumbnail").status_code == 404


def test_annotations_are_stored_in_source_pixels(incident: dict) -> None:
    annotations = incident["annotations"]
    assert annotations["note"] == "Pass played by the number 9"
    assert annotations["coordinate_frame"] == "source_pixels_top_left"
    (point,) = annotations["points"]
    assert (point["label"], point["x"], point["y"]) == ("ball", 80.5, 60.25)
    assert point["source"] == "manual"
    assert point["id"].startswith("pt_")


def test_updating_annotations_keeps_timing_and_image(
    client: TestClient, incident: dict
) -> None:
    body = {"note": "Edited", "points": [{"label": "attacker", "x": 10, "y": 20}]}
    response = client.put(f"/api/incidents/{incident['id']}/annotations", json=body)
    assert response.status_code == 200, response.text
    updated = response.json()
    assert updated["annotations"]["note"] == "Edited"
    assert [p["label"] for p in updated["annotations"]["points"]] == ["attacker"]
    assert updated["timing"] == incident["timing"]
    assert updated["frame_image"] == incident["frame_image"]
    assert client.get(f"/api/incidents/{incident['id']}").json() == updated


def test_points_outside_the_frame_are_rejected(client: TestClient, incident: dict) -> None:
    body = {"points": [{"label": "", "x": 161, "y": 10}]}
    response = client.put(f"/api/incidents/{incident['id']}/annotations", json=body)
    assert response.status_code == 422


def test_bad_create_requests(client: TestClient, media: Path) -> None:
    video = _load(client, media / "clip.mkv")
    assert client.post("/api/incidents", json={"video_id": video["id"], "pts": 41}).status_code == 404
    assert client.post("/api/incidents", json={"video_id": "vid_nope", "pts": 0}).status_code == 404
    nan_point = {"video_id": video["id"], "pts": 0,
                 "annotations": {"points": [{"x": "NaN", "y": 1}]}}
    assert client.post("/api/incidents", json=nan_point).status_code == 422


def test_unknown_and_malformed_incident_ids_are_404(client: TestClient) -> None:
    for incident_id in ("inc_" + "0" * 32, "..", "inc_..%2F..", "frame.png"):
        assert client.get(f"/api/incidents/{incident_id}").status_code == 404


def test_listing_newest_first(client: TestClient, incident: dict, media: Path) -> None:
    video = _load(client, media / "clip.mkv")
    later = client.post("/api/incidents", json={"video_id": video["id"], "pts": 0}).json()
    listing = client.get("/api/incidents").json()
    assert [item["id"] for item in listing] == [later["id"], incident["id"]]
    assert listing[1]["note_preview"] == "Pass played by the number 9"
    assert listing[1]["point_count"] == 1


def test_reopen_and_verify_matches(client: TestClient, incident: dict) -> None:
    opened = client.post(f"/api/incidents/{incident['id']}/open")
    assert opened.status_code == 200, opened.text
    video = _wait(client, opened.json()["id"])
    result = client.get(
        f"/api/incidents/{incident['id']}/verify", params={"video_id": video["id"]}
    ).json()
    assert result["status"] == "matches", result
    assert result["same_video"] is True and result["same_pixels"] is True
    assert result["frame_index"] == incident["timing"]["frame_index"]


def test_verify_reports_a_replaced_source_file(
    client: TestClient, incident: dict, media: Path
) -> None:
    _make_clip(media / "clip.mkv", frames=8)  # same path, different content
    video = _wait(client, client.post(f"/api/incidents/{incident['id']}/open").json()["id"])
    assert video["id"] != incident["video"]["video_id"]
    result = client.get(
        f"/api/incidents/{incident['id']}/verify", params={"video_id": video["id"]}
    ).json()
    assert result["status"] == "mismatch"
    assert result["same_video"] is False
    assert any("different content" in m for m in result["messages"])


def test_records_are_written_to_disk(incident: dict, tmp_path: Path) -> None:
    folder = tmp_path / "incidents" / incident["id"]
    assert (folder / "frame.png").is_file()
    on_disk = json.loads((folder / "incident.json").read_text(encoding="utf-8"))
    assert on_disk["timing"]["pts"] == incident["timing"]["pts"]
    assert on_disk["schema_version"] == 1
    assert not list((tmp_path / "incidents").glob(".staging-*"))

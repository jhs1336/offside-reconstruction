"""Calibration API tests: template, live solve, and saving against an incident."""

from __future__ import annotations

import json
import shutil
import subprocess
import time
from pathlib import Path

import numpy as np
import pytest
from fastapi.testclient import TestClient

from backend.api.main import app
from backend.vision.calibration import landmark_map
from backend.vision.calibration import homography as hg

FFMPEG = shutil.which("ffmpeg")

# Maps the left penalty area into a 160x120 frame.
H_TRUE = np.array([[2.0, 0.5, 10.0], [0.0, 1.5, 5.0], [0.0, 0.002, 1.0]])
IDS = [
    "left_penalty_area_goal_line_top",
    "left_penalty_area_corner_top",
    "left_penalty_area_corner_bottom",
    "left_penalty_area_goal_line_bottom",
    "left_goal_area_corner_top",
    "left_penalty_spot",
]


def _points(ids: list[str] = IDS) -> list[dict]:
    lms = landmark_map()
    uv = hg.apply(H_TRUE, [(lms[i].x, lms[i].z) for i in ids])
    return [{"landmark_id": i, "u": float(u), "v": float(v)} for i, (u, v) in zip(ids, uv)]


@pytest.fixture
def client(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    root = tmp_path / "media"
    root.mkdir()
    monkeypatch.setenv("OFFSIDE_MEDIA_ROOTS", str(root))
    monkeypatch.setenv("OFFSIDE_INCIDENTS_DIR", str(tmp_path / "incidents"))
    with TestClient(app) as test_client:
        test_client.media_root = root  # type: ignore[attr-defined]
        yield test_client


def test_template_lists_landmarks_and_markings(client: TestClient) -> None:
    body = client.get("/api/calibration/template").json()
    assert body["dimensions"]["length"] == 105
    ids = {lm["id"] for lm in body["landmarks"]}
    assert {"halfway_top", "left_penalty_area_corner_top", "centre_spot"} <= ids
    assert any(m["id"] == "penalty_area_left" for m in body["markings"])
    assert client.get("/api/calibration/template", params={"length": 50}).status_code == 422


def test_solve_uses_server_side_pitch_positions(client: TestClient) -> None:
    body = {"width": 160, "height": 120, "points": _points()}
    fit = client.post("/api/calibration/solve", json=body).json()
    assert fit["status"] == "ok" and fit["method"] == "ransac"
    h = np.array(fit["homography_image_to_pitch"])
    corner = hg.apply(h, [(body["points"][1]["u"], body["points"][1]["v"])])[0]
    assert corner == pytest.approx((16.5, 34 - 20.16), abs=1e-6)


def test_solve_rejects_bad_points(client: TestClient) -> None:
    pts = _points()
    bad = [
        pts + [{"landmark_id": "nope", "u": 1, "v": 1}],
        pts + pts[:1],
        [{**pts[0], "u": 500}] + pts[1:],
    ]
    for points in bad:
        response = client.post("/api/calibration/solve", json={"width": 160, "height": 120, "points": points})
        assert response.status_code == 422, points
    nan = client.post("/api/calibration/solve",
                      json={"width": 160, "height": 120, "points": [{**pts[0], "u": "NaN"}]})
    assert nan.status_code == 422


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


@pytest.mark.skipif(FFMPEG is None, reason="ffmpeg is not on PATH")
def test_save_and_reload_calibration(client: TestClient, tmp_path: Path) -> None:
    incident = _incident(client)
    url = f"/api/incidents/{incident['id']}/calibration"
    assert client.get(url).status_code == 404

    saved = client.put(url, json={"points": _points()})
    assert saved.status_code == 200, saved.text
    record = saved.json()
    assert record["frame"]["pts"] == incident["timing"]["pts"]
    assert record["frame"]["width"] == 160
    assert record["points"][1]["x"] == 16.5
    assert record["fit"]["quality"]["rating"] == "good"
    assert record["fit"]["projected_markings"] == []
    assert client.get(url).json() == record

    on_disk = json.loads((tmp_path / "incidents" / incident["id"] / "calibration.json").read_text("utf-8"))
    assert on_disk["schema_version"] == 1
    assert on_disk["pitch_frame"] == "pitch_metres_xz"


@pytest.mark.skipif(FFMPEG is None, reason="ffmpeg is not on PATH")
def test_save_refuses_an_unusable_calibration(client: TestClient) -> None:
    incident = _incident(client)
    url = f"/api/incidents/{incident['id']}/calibration"
    assert client.put(url, json={"points": _points()[:3]}).status_code == 422
    assert client.put("/api/incidents/inc_" + "0" * 32 + "/calibration",
                      json={"points": _points()}).status_code == 404

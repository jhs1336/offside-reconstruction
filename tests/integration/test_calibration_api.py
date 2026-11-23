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

from backend.api.automatic_calibration import AutomaticCalibrationService, AutomaticCalibrationUnavailable
from backend.api.calibration_models import AutomaticCalibrationStatus
from backend.api.main import app
from backend.vision.calibration import PitchDimensions, ProjectedMarking, landmark_map
from backend.vision.calibration import homography as hg
from backend.vision.calibration.camera_model import landmark_world, look_at
from backend.vision.calibration.hybrid_calibration.models import (
    CorrectionResidual,
    HybridCalibration,
    map_pitch_to_image,
)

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


#: A real camera (behind the bottom touchline, looking at the left penalty
#: area) for the 160x120 test frames, and clicks on what it sees.
CAMERA = look_at([40.0, 18.0, 105.0], [10.0, 0.0, 34.0], 200.0, 160, 120)
CAMERA_IDS = IDS + ["left_goal_area_corner_bottom", "left_goal_area_goal_line_top", "left_goal_area_goal_line_bottom"]


def _camera_points(ids: list[str] = CAMERA_IDS) -> list[dict]:
    out = []
    for i in ids:
        (u, v), = CAMERA.project(landmark_world(i, PitchDimensions())[None])[0]
        assert 0 <= u <= 160 and 0 <= v <= 120, i
        out.append({"landmark_id": i, "u": float(u), "v": float(v)})
    return out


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
    goal = {g["id"]: g for g in body["goal_landmarks"]}
    assert goal["left_crossbar_top"]["y"] == 2.44 and goal["right_crossbar_bottom"]["x"] == 105
    assert client.get("/api/calibration/template", params={"length": 50}).status_code == 422


def test_solve_uses_server_side_pitch_positions(client: TestClient) -> None:
    body = {"width": 160, "height": 120, "points": _points()}
    fit = client.post("/api/calibration/solve", json=body).json()
    assert fit["status"] == "ok" and fit["method"] == "ransac"
    h = np.array(fit["homography_image_to_pitch"])
    corner = hg.apply(h, [(body["points"][1]["u"], body["points"][1]["v"])])[0]
    assert corner == pytest.approx((16.5, 34 - 20.16), abs=1e-6)
    assert "camera" in fit


def test_solve_returns_the_camera_and_uses_goal_clicks_for_it_only(client: TestClient) -> None:
    ground = _camera_points()
    fit = client.post("/api/calibration/solve", json={"width": 160, "height": 120, "points": ground}).json()
    assert fit["status"] == "ok"
    camera = fit["camera"]
    assert camera["status"] == "ok"
    assert camera["intrinsics"]["focal_px"] == pytest.approx(200.0, rel=0.02)
    assert camera["pose"]["position_m"] == pytest.approx([40.0, 18.0, 105.0], abs=1.0)
    assert camera["lens"]["k"] == 0.0 and camera["projected_goal_frames"]
    # A goal-frame click changes the camera's evidence, not the homography.
    corner = _camera_points(["left_crossbar_bottom"])
    with_goal = client.post("/api/calibration/solve",
                            json={"width": 160, "height": 120, "points": ground + corner}).json()
    assert np.allclose(with_goal["homography_pitch_to_image"], fit["homography_pitch_to_image"])
    clicks = {c["landmark_id"]: c for c in with_goal["camera"]["quality"]["clicks"]}
    assert clicks["left_crossbar_bottom"]["image_error_px"] < 1.0
    assert [r["landmark_id"] for r in with_goal["residuals"]] == [p["landmark_id"] for p in ground]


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
    assert record["method"] == "manual_correspondences" and record["lens_k"] == 0.0
    assert record["homography_pitch_to_image"] == record["fit"]["homography_pitch_to_image"]
    assert record["automatic"] is None
    assert client.get(url).json() == record

    on_disk = json.loads((tmp_path / "incidents" / incident["id"] / "calibration.json").read_text("utf-8"))
    assert on_disk["schema_version"] == 3
    assert on_disk["pitch_frame"] == "pitch_metres_xz"


@pytest.mark.skipif(FFMPEG is None, reason="ffmpeg is not on PATH")
def test_a_saved_manual_calibration_keeps_its_camera(client: TestClient) -> None:
    incident = _incident(client)
    url = f"/api/incidents/{incident['id']}/calibration"
    points = _camera_points() + _camera_points(["left_crossbar_top"])
    record = client.put(url, json={"points": points}).json()
    camera = record["camera"]
    assert camera["status"] == "ok" and camera["projected_goal_frames"] == []
    assert camera["pose"]["position_m"] == pytest.approx([40.0, 18.0, 105.0], abs=1.0)
    crossbar = next(p for p in record["points"] if p["landmark_id"] == "left_crossbar_top")
    assert crossbar["y"] == 2.44 and crossbar["x"] == 0.0
    assert client.get(url).json() == record


@pytest.mark.skipif(FFMPEG is None, reason="ffmpeg is not on PATH")
def test_older_records_are_read_as_version_3(client: TestClient, tmp_path: Path) -> None:
    incident = _incident(client)
    url = f"/api/incidents/{incident['id']}/calibration"
    record = client.put(url, json={"points": _points()}).json()
    path = tmp_path / "incidents" / incident["id"] / "calibration.json"
    expected = {**record, "camera": None}
    # What the first release wrote: the matrices only inside "fit", no camera.
    old = {k: v for k, v in record.items()
           if k not in ("homography_pitch_to_image", "homography_image_to_pitch", "lens_k", "automatic", "camera")}
    old["schema_version"] = 1
    path.write_text(json.dumps(old), encoding="utf-8")
    assert client.get(url).json() == expected
    # Version 2: top-level matrices, and for automatic calibrations a camera
    # estimate inside "automatic" that is not a camera model.
    v2 = {k: v for k, v in record.items() if k != "camera"}
    v2["schema_version"] = 2
    path.write_text(json.dumps(v2), encoding="utf-8")
    assert client.get(url).json() == expected
    auto = {**v2, "method": "automatic", "fit": None, "automatic": {
        "status": "ok", "image_width": 160, "image_height": 120, "model": "x.pt",
        "camera": {"focal_px": 4000.0, "position_m": [53.0, 94.0, 12.0]}}}
    path.write_text(json.dumps(auto), encoding="utf-8")
    body = client.get(url).json()
    assert body["schema_version"] == 3 and body["automatic"]["camera"] is None and body["camera"] is None


@pytest.mark.skipif(FFMPEG is None, reason="ffmpeg is not on PATH")
def test_save_refuses_an_unusable_calibration(client: TestClient) -> None:
    incident = _incident(client)
    url = f"/api/incidents/{incident['id']}/calibration"
    assert client.put(url, json={"points": _points()[:3]}).status_code == 422
    assert client.put("/api/incidents/inc_" + "0" * 32 + "/calibration",
                      json={"points": _points()}).status_code == 404


# --- automatic calibration ----------------------------------------------------


class FakeAutomatic:
    """Stands in for the hybrid calibrator: it "finds" ``H_TRUE`` with a
    slight lens and a measured width of 66 m, and reports each correction
    against that."""

    LENS_K = 0.01

    def __init__(self, available: bool = True, fail: bool = False) -> None:
        self.available, self.fail = available, fail
        self.warmed = False
        self.calls: list[tuple[str, str, float, list[tuple[str, float, float, float, float]]]] = []
        self.options: list[dict] = []

    def status(self) -> AutomaticCalibrationStatus:
        return AutomaticCalibrationStatus(available=self.available, model="fake.pt",
                                          message=None if self.available else "No model here.")

    def warm_up(self) -> AutomaticCalibrationStatus:
        self.warmed = True
        return self.status()

    def calibrate(self, key, frame_path, dimensions, corrections=(), swap_ends=False,
                  camera_prior=None) -> HybridCalibration:
        if not self.available:
            raise AutomaticCalibrationUnavailable("No model here.")
        assert Path(frame_path).is_file()
        self.calls.append((key, Path(frame_path).name, dimensions.width,
                           [(p.landmark_id, p.u, p.v, p.x, p.z) for p in corrections]))
        self.options.append({"swap_ends": swap_ends, "camera_prior": camera_prior})
        if self.fail:
            return HybridCalibration(status="failed", image_width=160, image_height=120, model="fake.pt",
                                     warnings=["Too few pitch markings were recognised."])
        dims = dimensions.model_copy(update={"width": 66.0})
        template = landmark_map(dims)
        fitted = map_pitch_to_image(H_TRUE, self.LENS_K, 160, 120,
                                    np.array([(template[p.landmark_id].x, template[p.landmark_id].z)
                                              for p in corrections]).reshape(-1, 2))
        return HybridCalibration(
            status="ok", confidence="high", image_width=160, image_height=120,
            homography_pitch_to_image=H_TRUE.tolist(), homography_image_to_pitch=np.linalg.inv(H_TRUE).tolist(),
            lens_k=self.LENS_K, dimensions=dims, dimensions_measured=True, model="fake.pt",
            projected_markings=[ProjectedMarking(marking_id="goal_line_left", polylines=[[(10.0, 5.0), (40.0, 100.0)]])],
            corrections=[CorrectionResidual(landmark_id=p.landmark_id, u=p.u, v=p.v, fitted_u=float(u),
                                            fitted_v=float(v), image_error_px=float(np.hypot(u - p.u, v - p.v)))
                         for p, (u, v) in zip(corrections, fitted)],
        )


def _automatic(client: TestClient, **kwargs) -> FakeAutomatic:
    fake = FakeAutomatic(**kwargs)
    client.app.state.automatic_calibration = fake  # type: ignore[attr-defined]
    return fake


def test_automatic_status_reports_whether_the_model_is_installed(client: TestClient) -> None:
    fake = _automatic(client)
    assert client.get("/api/calibration/automatic").json() == {"available": True, "model": "fake.pt",
                                                               "message": None}
    assert not fake.warmed
    assert client.post("/api/calibration/automatic/warm-up").json()["available"] is True and fake.warmed
    _automatic(client, available=False)
    body = client.get("/api/calibration/automatic").json()
    assert body["available"] is False and body["message"]


def test_the_real_service_explains_a_missing_model(tmp_path: Path) -> None:
    service = AutomaticCalibrationService(tmp_path / "missing.pt")
    assert not service.status().available and "Calibrate manually" in (service.status().message or "")
    assert not service.warm_up().available
    with pytest.raises(AutomaticCalibrationUnavailable):
        service.calibrate("inc", tmp_path / "frame.png", PitchDimensions())


@pytest.mark.skipif(FFMPEG is None, reason="ffmpeg is not on PATH")
def test_automatic_calibration_runs_on_the_stored_frame_with_corrections(client: TestClient) -> None:
    fake = _automatic(client)
    incident = _incident(client)
    url = f"/api/incidents/{incident['id']}/calibration/automatic"
    plain = client.post(url, json={})
    assert plain.status_code == 200, plain.text
    assert plain.json()["confidence"] == "high" and plain.json()["corrections"] == []
    assert fake.calls[-1][:3] == (incident["id"], "frame.png", 68.0)

    click = _points(["left_penalty_area_corner_top"])
    corrected = client.post(url, json={"points": click}).json()
    (residual,) = corrected["corrections"]
    assert residual["landmark_id"] == "left_penalty_area_corner_top" and residual["image_error_px"] < 5
    # The backend supplies the pitch position of each corrected landmark.
    assert fake.calls[-1][3] == [("left_penalty_area_corner_top", click[0]["u"], click[0]["v"], 16.5, 34 - 20.16)]
    # Nothing is saved by solving.
    assert client.get(f"/api/incidents/{incident['id']}/calibration").status_code == 404

    assert client.post(url, json={"points": [{"landmark_id": "nope", "u": 1, "v": 1}]}).status_code == 422
    assert client.post(url, json={"points": [{**click[0], "u": 500}]}).status_code == 422
    assert client.post("/api/incidents/inc_" + "0" * 32 + "/calibration/automatic", json={}).status_code == 404
    _automatic(client, available=False)
    unavailable = client.post(url, json={})
    assert unavailable.status_code == 503 and unavailable.json()["detail"] == "No model here."


@pytest.mark.skipif(FFMPEG is None, reason="ffmpeg is not on PATH")
def test_save_an_automatic_calibration(client: TestClient) -> None:
    _automatic(client)
    incident = _incident(client)
    url = f"/api/incidents/{incident['id']}/calibration"
    click = _points(["left_penalty_area_corner_bottom"])
    saved = client.put(url, json={"method": "automatic", "points": click})
    assert saved.status_code == 200, saved.text
    record = saved.json()
    assert record["method"] == "automatic" and record["schema_version"] == 3
    assert record["lens_k"] == FakeAutomatic.LENS_K
    assert record["homography_pitch_to_image"] == H_TRUE.tolist()
    # The measured width, and the correction's pitch position at that width.
    assert record["dimensions"]["width"] == 66.0
    assert record["points"][0]["landmark_id"] == "left_penalty_area_corner_bottom"
    assert record["points"][0]["z"] == pytest.approx(33 + 20.16)
    assert record["fit"] is None
    assert record["automatic"]["confidence"] == "high" and record["automatic"]["projected_markings"] == []
    assert record["camera"] is None  # the fake finds no camera
    assert client.get(url).json() == record


@pytest.mark.skipif(FFMPEG is None, reason="ffmpeg is not on PATH")
def test_swap_ends_and_the_camera_of_other_frames_reach_the_calibrator(client: TestClient) -> None:
    fake = _automatic(client)
    first = _incident(client)
    second = client.post("/api/incidents", json={"video_id": first["video"]["video_id"], "pts": 0}).json()
    url = f"/api/incidents/{second['id']}/calibration/automatic"
    client.post(url, json={})
    assert fake.options[-1] == {"swap_ends": False, "camera_prior": None}
    # A manual calibration of another frame of the same video, with a camera.
    saved = client.put(f"/api/incidents/{first['id']}/calibration", json={"points": _camera_points()}).json()
    assert saved["camera"]["quality"]["rating"] in ("good", "usable")
    client.post(url, json={"swap_ends": True})
    options = fake.options[-1]
    assert options["swap_ends"] is True
    prior = options["camera_prior"]
    assert prior.sources == (first["id"],)
    assert prior.position_m == pytest.approx(saved["camera"]["pose"]["position_m"])


@pytest.mark.skipif(FFMPEG is None, reason="ffmpeg is not on PATH")
def test_save_refuses_a_failed_automatic_calibration(client: TestClient) -> None:
    _automatic(client, fail=True)
    incident = _incident(client)
    url = f"/api/incidents/{incident['id']}/calibration"
    refused = client.put(url, json={"method": "automatic", "points": []})
    assert refused.status_code == 422 and "Too few" in refused.json()["detail"]
    assert client.get(url).status_code == 404

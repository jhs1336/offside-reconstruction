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
from backend.vision.calibration.hybrid_calibration.template import primitives
from backend.vision.calibration.semantic_markings.classes import LINE_IDS
from backend.vision.calibration.semantic_markings.models import SemanticKeypoint
from backend.vision.calibration.validation import Detections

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
    monkeypatch.setenv("OFFSIDE_VIDEOS_DIR", str(tmp_path / "videos"))
    with TestClient(app) as test_client:
        test_client.media_root = root  # type: ignore[attr-defined]
        # No model: validation uses the classical detector alone, as on a
        # machine without the trained model (tests never load the network).
        test_client.app.state.automatic_calibration = AutomaticCalibrationService(  # type: ignore[attr-defined]
            tmp_path / "missing.pt")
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
    # Points and lines are fitted together, with the pitch size free.
    assert fit["status"] == "ok" and fit["method"] == "least_squares"
    h = np.array(fit["homography_image_to_pitch"])
    corner = hg.apply(h, [(body["points"][1]["u"], body["points"][1]["v"])])[0]
    assert corner == pytest.approx((16.5, 34 - 20.16), abs=1e-4)
    # One penalty area cannot say how big the pitch is.
    assert fit["size"]["length_measured"] is False and fit["size"]["width_measured"] is False
    assert fit["dimensions"]["length"] == 105 and fit["dimensions"]["width"] == 68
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
    assert on_disk["schema_version"] == 4
    assert on_disk["pitch_frame"] == "pitch_metres_xz"


@pytest.mark.skipif(FFMPEG is None, reason="ffmpeg is not on PATH")
def test_a_saved_calibration_has_its_validation_and_debug_image(client: TestClient, tmp_path: Path) -> None:
    incident = _incident(client)
    url = f"/api/incidents/{incident['id']}/calibration"
    assert client.get(f"{url}/debug.png").status_code == 404
    record = client.put(url, json={"points": _points()}).json()
    validation = record["validation"]
    # A person placed the points: the rule only advises, and the user decides.
    assert validation["method"] == "manual" and validation["acceptance"]["basis"] == "user"
    assert validation["acceptance"]["decision"] == "needs_review"
    # Checked against the classical detector's lines (no model installed).
    assert validation["evidence"] == "classical"
    assert validation["click_stats"]["count"] == len(IDS) and validation["click_stats"]["max_px"] < 0.5
    clicks = [r for r in validation["landmarks"] if r["source"] == "click"]
    assert {r["landmark_id"] for r in clicks} == set(IDS)
    # The overlay is drawn into the debug image, not stored.
    assert validation["overlay"]["world_grid"] == []
    image = client.get(f"{url}/debug.png")
    assert image.status_code == 200 and image.headers["content-type"] == "image/png"
    assert image.content.startswith(b"\x89PNG")
    assert (tmp_path / "incidents" / incident["id"] / "calibration_debug.png").is_file()


@pytest.mark.skipif(FFMPEG is None, reason="ffmpeg is not on PATH")
def test_an_incident_solve_validates_the_manual_fit_against_the_frame(client: TestClient) -> None:
    incident = _incident(client)
    url = f"/api/incidents/{incident['id']}/calibration/solve"
    body = client.post(url, json={"points": _points()})
    assert body.status_code == 200, body.text
    fit = body.json()
    assert fit["status"] == "ok" and fit["camera"] is not None
    v = fit["validation"]
    assert v["evidence"] == "classical" and v["acceptance"]["basis"] == "user"
    # The world grid is drawn through the fit: the goal line (x = 0) is in view.
    assert any(g["axis"] == "x" and g["value_m"] == 0 for g in v["overlay"]["world_grid"])
    assert v["overlay"]["grid_labels"]
    # Too few points: no fit, and the validation says what to do.
    few = client.post(url, json={"points": _points()[:3]}).json()
    assert few["validation"]["acceptance"]["decision"] == "failed"
    assert client.post(url, json={"points": []}).json()["validation"] is None
    assert client.post(url, json={"points": [{"landmark_id": "nope", "u": 1, "v": 1}]}).status_code == 422
    assert client.post("/api/incidents/inc_" + "0" * 32 + "/calibration/solve",
                       json={"points": _points()}).status_code == 404


def test_the_stateless_solve_validates_against_the_clicks(client: TestClient) -> None:
    body = client.post("/api/calibration/solve", json={"width": 160, "height": 120, "points": _points()}).json()
    v = body["validation"]
    assert v["evidence"] == "clicks_only" and v["click_stats"]["count"] == len(IDS)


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
def test_older_records_are_read_as_version_4(client: TestClient, tmp_path: Path) -> None:
    incident = _incident(client)
    url = f"/api/incidents/{incident['id']}/calibration"
    record = client.put(url, json={"points": _points()}).json()
    path = tmp_path / "incidents" / incident["id"] / "calibration.json"
    expected = {**record, "camera": None, "validation": None}
    # What the first release wrote: the matrices only inside "fit", no camera.
    old = {k: v for k, v in record.items()
           if k not in ("homography_pitch_to_image", "homography_image_to_pitch", "lens_k", "automatic", "camera",
                        "validation")}
    old["schema_version"] = 1
    path.write_text(json.dumps(old), encoding="utf-8")
    assert client.get(url).json() == expected
    # Version 2: top-level matrices, and for automatic calibrations a camera
    # estimate inside "automatic" that is not a camera model.
    v2 = {k: v for k, v in record.items() if k not in ("camera", "validation")}
    v2["schema_version"] = 2
    path.write_text(json.dumps(v2), encoding="utf-8")
    assert client.get(url).json() == expected
    auto = {**v2, "method": "automatic", "fit": None, "automatic": {
        "status": "ok", "image_width": 160, "image_height": 120, "model": "x.pt",
        "camera": {"focal_px": 4000.0, "position_m": [53.0, 94.0, 12.0]}}}
    path.write_text(json.dumps(auto), encoding="utf-8")
    body = client.get(url).json()
    assert body["schema_version"] == 4 and body["automatic"]["camera"] is None and body["camera"] is None
    # Version 3: a camera, but no validation.
    v3 = {k: v for k, v in record.items() if k != "validation"}
    v3["schema_version"] = 3
    path.write_text(json.dumps(v3), encoding="utf-8")
    assert client.get(url).json() == {**record, "validation": None}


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

    def __init__(self, available: bool = True, fail: bool = False, confidence: str = "high",
                 track_wins: bool = True) -> None:
        self.available, self.fail = available, fail
        #: The rating of a fit without the camera track's start, and whether
        #: that start wins when given (rated low, as the frame is no better).
        self.confidence, self.track_wins = confidence, track_wins
        self.warmed = False
        self.calls: list[tuple[str, str, float, list[tuple[str, float, float, float, float]]]] = []
        self.options: list[dict] = []
        self.track_starts: list[np.ndarray | None] = []
        self.detected: list[tuple[str, bool]] = []
        #: The line colour filter each call was given.
        self.filters: list[object] = []
        self.known_sizes: list[tuple[bool, bool]] = []
        self.start_names: list[str | None] = []
        #: The drawn line corrections each call was given: line ID and pitch z of its first end.
        self.lines: list[list[tuple[str, float]]] = []
        #: What the camera fitted to the shot's lines was given as, per call.
        self.views: list = []

    def calibrate_from_shot(self, key, frame_path, view, line_filter=None) -> HybridCalibration:
        self.views.append(view)
        return self._fit(PitchDimensions(), []).model_copy(update={"hypothesis": "track", "confidence": "low"})

    def status(self) -> AutomaticCalibrationStatus:
        return AutomaticCalibrationStatus(available=self.available, model="fake.pt",
                                          message=None if self.available else "No model here.")

    def warm_up(self) -> AutomaticCalibrationStatus:
        self.warmed = True
        return self.status()

    def detections(self, key, frame_path, turned=False, line_filter=None, classical_only=False) -> Detections:
        """Paint exactly where ``H_TRUE`` (with the lens, at 66 m wide) puts
        the markings, named, and two landmarks."""
        self.detected.append((key, turned))
        self.filters.append(line_filter)
        dims = PitchDimensions(width=66.0)
        points, probs = [], []
        for class_id, prim in primitives(dims).items():
            image = map_pitch_to_image(H_TRUE, self.LENS_K, 160, 120, prim.samples(0.5))
            keep = np.all(np.isfinite(image), axis=1) & (image[:, 0] >= 0) & (image[:, 0] <= 160) \
                & (image[:, 1] >= 0) & (image[:, 1] <= 120)
            for p in image[keep]:
                points.append(p)
                row = np.zeros(len(LINE_IDS), np.float32)
                row[LINE_IDS.index(class_id)] = 0.9
                probs.append(row)
        template = landmark_map(dims)
        kps = []
        for i in ("left_penalty_area_corner_top", "left_penalty_area_corner_bottom"):
            (u, v), = map_pitch_to_image(H_TRUE, self.LENS_K, 160, 120, np.array([[template[i].x, template[i].z]]))
            kps.append(SemanticKeypoint(landmark_id=i, u=float(u), v=float(v), confidence=0.9))
        return Detections(line_points=np.array(points), line_probs=np.array(probs), keypoints=tuple(kps))

    def calibrate(self, key, frame_path, dimensions, corrections=(), swap_ends=False,
                  camera_prior=None, track_start=None, line_filter=None, known_size=(False, False),
                  start_name="track", lines=()) -> HybridCalibration:
        self.filters.append(line_filter)
        self.lines.append([(ln.line_id, ln.z1) for ln in lines])
        self.known_sizes.append(known_size)
        self.start_names.append(start_name if track_start is not None else None)
        if not self.available:
            raise AutomaticCalibrationUnavailable("No model here.")
        assert Path(frame_path).is_file()
        self.calls.append((key, Path(frame_path).name, dimensions.width,
                           [(p.landmark_id, p.u, p.v, p.x, p.z) for p in corrections]))
        self.options.append({"swap_ends": swap_ends, "camera_prior": camera_prior})
        self.track_starts.append(track_start)
        if self.fail:
            return HybridCalibration(status="failed", image_width=160, image_height=120, model="fake.pt",
                                     warnings=["Too few pitch markings were recognised."])
        if track_start is not None and self.track_wins:
            return self._fit(dimensions, corrections).model_copy(update={"hypothesis": start_name, "confidence": "low",
                                                                         "warnings": ["Loose."]})
        return self._fit(dimensions, corrections).model_copy(update={"confidence": self.confidence,
                                                                     "hypothesis": "lines"})

    def _fit(self, dimensions, corrections) -> HybridCalibration:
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
    # Validated against the frame's detections; the rule decides.
    v = plain.json()["validation"]
    assert v["method"] == "automatic" and v["evidence"] == "network_and_classical"
    assert v["acceptance"]["basis"] == "rule" and v["acceptance"]["decision"] in ("accepted", "needs_review")
    assert fake.detected[-1] == (incident["id"], False)
    assert v["landmark_stats"]["count"] == 2 and v["landmark_stats"]["max_px"] < 1e-6
    assert v["line_stats"]["count"] > 0 and v["line_stats"]["max_px"] < 0.5
    assert v["explained_share"] == 1.0

    click = _points(["left_penalty_area_corner_top"])
    corrected = client.post(url, json={"points": click}).json()
    # With a correction a person is involved: the rule only advises.
    assert corrected["validation"]["acceptance"]["basis"] == "user"
    assert corrected["validation"]["click_stats"]["count"] == 1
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
    assert record["method"] == "automatic" and record["schema_version"] == 4
    assert record["validation"]["method"] == "automatic" and record["validation"]["click_stats"]["count"] == 1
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
    # The swapped calibration is checked against the names turned to match.
    assert fake.detected[-1] == (second["id"], False)  # the fake reports the ends as detected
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
    # Solving says it failed, and that a manual calibration is needed.
    failed = client.post(f"{url}/automatic", json={}).json()
    assert failed["validation"]["acceptance"]["decision"] == "failed"
    assert "Calibrate this frame by clicking" in failed["validation"]["acceptance"]["reasons"][0]


def _store_track(client: TestClient, incident: dict, anchor: str | None = None,
                 calibration_updated_at=None, lines=None, saved_apart_px=None) -> None:
    """A camera track of the incident in which ``CAMERA`` films the incident
    frame; ``anchor`` is the source of the incident frame's keyframe."""
    from datetime import datetime, timezone

    from backend.api.camera_tracking_models import CameraTrackRecord, CameraTrackRequest
    from backend.vision.calibration.camera_tracking import CameraTrack, TrackedFrame, TrackKeyframe

    frame = TrackedFrame(index=0, pts=0, time_s=0.0, source="tracked", focal_px=CAMERA.focal_px, fov_deg=(40.0, 30.0),
                         rotation_world_to_camera=CAMERA.rotation.tolist(), lens_k=0.0, pan_deg=0.0, tilt_deg=0.0,
                         roll_deg=0.0)
    keyframes = [] if anchor is None else [TrackKeyframe(index=0, pts=0, source=anchor, status="used",
                                                         reason="incident")]
    track = CameraTrack(status="ok", image_width=160, image_height=120, window=(0, 4), incident_frame=0,
                        dimensions=PitchDimensions(), position_m=tuple(CAMERA.centre), keyframes=keyframes,
                        frames=[frame], lines=lines, position_sigma_m=(0.1, 0.1, 0.1),
                        saved_apart_px=saved_apart_px)
    video_id = incident["video"]["video_id"]
    client.app.state.incident_store.save_camera_track(CameraTrackRecord(  # type: ignore[attr-defined]
        incident_id=incident["id"], created_at=datetime.now(timezone.utc), video_id=video_id,
        request=CameraTrackRequest(video_id=video_id), calibration_updated_at=calibration_updated_at, track=track))


@pytest.mark.skipif(FFMPEG is None, reason="ffmpeg is not on PATH")
def test_a_low_rated_frame_starts_again_from_a_trusted_camera_track(client: TestClient) -> None:
    from backend.api.calibration import TRACK_START_NOTE, TRACK_TRIED_NOTE
    from backend.vision.calibration.camera_tracking import ground_start

    fake = _automatic(client, confidence="low")
    incident = _incident(client)
    url = f"/api/incidents/{incident['id']}/calibration/automatic"
    # No track yet: one fit, as before.
    alone = client.post(url, json={}).json()
    assert alone["hypothesis"] == "lines" and fake.track_starts == [None]

    _store_track(client, incident)
    fake.track_starts.clear()
    started = client.post(url, json={}).json()
    first, second = fake.track_starts
    assert first is None
    assert np.allclose(second, ground_start(_track(client, incident), _track(client, incident).frames[0],
                                            PitchDimensions()))
    assert started["hypothesis"] == "track" and started["warnings"][0] == TRACK_START_NOTE
    assert started["warnings"][1:] == ["Loose."]

    # The track's start does not win: the frame's own fit is kept, unlabelled.
    fake.track_wins = False
    fake.track_starts.clear()
    kept = client.post(url, json={}).json()
    assert len(fake.track_starts) == 2 and kept["hypothesis"] == "lines" and TRACK_START_NOTE not in kept["warnings"]
    assert kept["warnings"][-1] == TRACK_TRIED_NOTE

    # Only for low or failed fits, and never against the user's swapped ends.
    fake.track_wins = True
    for confidence, body in (("high", {}), ("medium", {}), ("low", {"swap_ends": True})):
        fake.confidence = confidence
        fake.track_starts.clear()
        client.post(url, json=body)
        assert fake.track_starts == [None], (confidence, body)


@pytest.mark.skipif(FFMPEG is None, reason="ffmpeg is not on PATH")
def test_a_low_rated_frame_takes_the_camera_fitted_to_its_shots_lines(client: TestClient) -> None:
    from backend.api.calibration import SHOT_NOTE
    from backend.vision.calibration.camera_tracking.models import LineFrame, TrackLines

    fake = _automatic(client, confidence="low")
    incident = _incident(client)
    url = f"/api/incidents/{incident['id']}/calibration/automatic"
    _store_track(client, incident, lines=TrackLines(frames=[LineFrame(index=0, points=80, named=82, markings=4, rms_px=0.6)]))
    held = client.post(url, json={}).json()
    (view,), fake.views = fake.views, []
    assert np.allclose(view.homography, CAMERA.ground_homography()) and view.centre == tuple(CAMERA.centre)
    assert view.firm
    assert held["hypothesis"] == "track" and held["warnings"] == [SHOT_NOTE] and fake.track_starts == [None]
    saved = client.put(f"/api/incidents/{incident['id']}/calibration", json={"method": "automatic", "points": []})
    assert saved.status_code == 200 and saved.json()["automatic"]["hypothesis"] == "track"

    # The user's own marks are followed instead: the frame is fitted through them, from the track.
    _store_track(client, incident, calibration_updated_at=saved.json()["updated_at"], lines=TrackLines(frames=[]))
    fake.views.clear()
    fake.track_starts.clear()
    client.post(url, json={"points": _points(IDS[:1])})
    assert fake.views == [] and len(fake.track_starts) == 2
    # Nor is it asked when the frame does well alone.
    fake.confidence = "medium"
    client.post(url, json={})
    assert fake.views == []


@pytest.mark.skipif(FFMPEG is None, reason="ffmpeg is not on PATH")
def test_an_automatic_pitch_that_the_frames_around_put_elsewhere_is_asked_about(client: TestClient) -> None:
    from backend.api.selection import pitch_apart

    fake = _automatic(client, confidence="medium")
    incident = _incident(client)
    store = client.app.state.incident_store  # type: ignore[attr-defined]

    def save(**body) -> None:
        url = f"/api/incidents/{incident['id']}/calibration"
        assert client.put(url, json={"method": "automatic", "points": [], **body}).status_code == 200

    def said(px: float | None, stale: bool = False) -> float | None:
        record = store.get_calibration(incident["id"])
        _store_track(client, incident, calibration_updated_at=None if stale else record.updated_at, saved_apart_px=px)
        return pitch_apart(store, incident["id"], record)

    save()
    assert said(14.0) == 14.0
    assert said(8.0) is None and said(None) is None
    assert said(14.0, stale=True) is None  # of an earlier calibration
    quality = client.get(f"/api/incidents/{incident['id']}/quality").json()
    assert "apart" not in {f["code"] for s in quality["stages"] for f in s["factors"]}
    said(14.0)
    quality = client.get(f"/api/incidents/{incident['id']}/quality").json()
    pitch = next(s for s in quality["stages"] if s["stage"] == "pitch")
    assert pitch["factors"][0]["code"] in ("apart", "no_camera") and "apart" in {f["code"] for f in pitch["factors"]}
    # The user's own marks say where the pitch is.
    save(points=_points(IDS[:1]))
    assert said(14.0) is None
    fake.confidence = "high"


@pytest.mark.skipif(FFMPEG is None, reason="ffmpeg is not on PATH")
def test_an_untrusted_camera_track_is_not_used(client: TestClient) -> None:
    fake = _automatic(client, confidence="low")
    incident = _incident(client)
    url = f"/api/incidents/{incident['id']}/calibration/automatic"

    def starts() -> list:
        fake.track_starts.clear()
        client.post(url, json={})
        return fake.track_starts

    # The incident frame was anchored by the saved calibration: the track
    # would only repeat it.
    _store_track(client, incident, anchor="saved")
    assert starts() == [None]
    _store_track(client, incident, anchor="automatic")
    assert len(starts()) == 2
    # A calibration saved after the track makes it stale.
    client.put(f"/api/incidents/{incident['id']}/calibration", json={"points": _camera_points()})
    assert starts() == [None]


def _track(client: TestClient, incident: dict):
    return client.app.state.incident_store.get_camera_track(incident["id"]).track  # type: ignore[attr-defined]


# --- Drawn lines (manual calibration) -------------------------------------

def _line(line_id: str, t1: float = 0.15, t2: float = 0.85) -> dict:
    """``line_id`` drawn through ``H_TRUE`` between two fractions of its stretch."""
    from backend.vision.calibration import straight_line_map

    line = straight_line_map()[line_id]
    a, b = np.array(line.a), np.array(line.b)
    (u1, v1), (u2, v2) = hg.apply(H_TRUE, np.array([a + t1 * (b - a), a + t2 * (b - a)]))
    return {"line_id": line_id, "u1": float(u1), "v1": float(v1), "u2": float(u2), "v2": float(v2)}


BOX_LINES = ["goal_line_left", "penalty_area_left_front", "penalty_area_left_top", "penalty_area_left_bottom",
             "goal_area_left_front"]


def test_template_lists_the_straight_lines(client: TestClient) -> None:
    lines = client.get("/api/calibration/template").json()["lines"]
    assert {"touchline_top", "halfway_line", "penalty_area_left_front"} <= {line["id"] for line in lines}
    assert all({"id", "name", "group", "a", "b", "marking_id"} <= set(line) for line in lines)


def test_solve_with_lines_and_points(client: TestClient) -> None:
    body = {"width": 160, "height": 120, "points": _points(IDS[:1]), "lines": [_line(i) for i in BOX_LINES]}
    fit = client.post("/api/calibration/solve", json=body).json()
    assert fit["status"] == "ok", fit["warnings"]
    assert fit["quality"]["line_count"] == 5 and fit["quality"]["point_count"] == 1
    assert np.allclose(np.array(fit["homography_pitch_to_image"]) / fit["homography_pitch_to_image"][2][2],
                       H_TRUE / H_TRUE[2, 2], atol=1e-6)
    assert [r["line_id"] for r in fit["line_residuals"]] == BOX_LINES
    assert fit["camera"] is not None


def test_solve_rejects_bad_lines(client: TestClient) -> None:
    good = _line("goal_line_left")
    for lines in ([{**good, "line_id": "nope"}], [good, good], [{**good, "u2": good["u1"] + 1, "v2": good["v1"]}],
                  [{**good, "u1": -50.0}]):
        response = client.post("/api/calibration/solve", json={"width": 160, "height": 120, "points": [],
                                                               "lines": lines})
        assert response.status_code == 422, lines


@pytest.mark.skipif(FFMPEG is None, reason="ffmpeg is not on PATH")
def test_a_manual_calibration_with_lines_is_saved_and_reloaded(client: TestClient) -> None:
    incident = _incident(client)
    url = f"/api/incidents/{incident['id']}/calibration"
    lines = [_line(i) for i in BOX_LINES[:4]]
    solved = client.post(f"{url}/solve", json={"points": _points(IDS[:1]), "lines": lines}).json()
    assert solved["status"] == "ok" and solved["validation"] is not None
    saved = client.put(url, json={"points": _points(IDS[:1]), "lines": lines})
    assert saved.status_code == 200, saved.text
    record = client.get(url).json()
    assert [line["line_id"] for line in record["lines"]] == BOX_LINES[:4]
    front = record["lines"][1]
    assert front["x1"] == front["x2"] == 16.5
    assert record["fit"]["quality"]["line_count"] == 4


@pytest.mark.skipif(FFMPEG is None, reason="ffmpeg is not on PATH")
def test_drawn_lines_correct_an_automatic_calibration(client: TestClient) -> None:
    fake = _automatic(client)
    incident = _incident(client)
    url = f"/api/incidents/{incident['id']}/calibration"
    lines = [_line("penalty_area_left_top")]
    solved = client.post(f"{url}/automatic", json={"lines": lines})
    assert solved.status_code == 200, solved.text
    # The backend supplies each line's pitch position (at the size given).
    assert fake.lines[-1] == [("penalty_area_left_top", 34 - 20.16)]
    saved = client.put(url, json={"method": "automatic", "points": [], "lines": lines})
    assert saved.status_code == 200, saved.text
    record = client.get(url).json()
    assert record["method"] == "automatic" and [line["line_id"] for line in record["lines"]] == ["penalty_area_left_top"]
    # Stored at the width the fit measured (66 m).
    assert record["lines"][0]["z1"] == pytest.approx(33 - 20.16)
    bad = client.post(f"{url}/automatic", json={"lines": [{**lines[0], "line_id": "nope"}]})
    assert bad.status_code == 422


# --- Line colours (per video) ---------------------------------------------

@pytest.mark.skipif(FFMPEG is None, reason="ffmpeg is not on PATH")
def test_field_settings_are_saved_per_video_and_reach_the_detectors(client: TestClient) -> None:
    incident = _incident(client)
    video = incident["video"]["video_id"]
    url = f"/api/videos/{video}/field-settings"
    assert client.get(url).json()["line_colours"] is None
    assert client.get("/api/videos/not-a-video/field-settings").status_code == 404

    fake = _automatic(client)
    calibration = f"/api/incidents/{incident['id']}/calibration"
    client.post(f"{calibration}/automatic", json={"points": []})
    assert fake.filters and all(f is None for f in fake.filters)

    saved = client.put(url, json={"line_colours": {"colours": ["#FFEE00"], "tolerance": 20}})
    assert saved.status_code == 200, saved.text
    assert saved.json()["line_colours"] == {"colours": ["#ffee00"], "tolerance": 20.0}
    assert client.get(url).json()["updated_at"] is not None
    assert client.put(url, json={"line_colours": {"colours": ["yellow"]}}).status_code == 422

    fake.filters.clear()
    client.post(f"{calibration}/automatic", json={"points": []})
    client.post(f"{calibration}/solve", json={"points": _points()})
    assert fake.filters and all(f is not None and f.colours == ("#ffee00",) for f in fake.filters)

    client.put(url, json={"line_colours": None})
    assert client.get(url).json()["line_colours"] is None


@pytest.mark.skipif(FFMPEG is None, reason="ffmpeg is not on PATH")
def test_line_colour_sample_and_preview(client: TestClient) -> None:
    incident = _incident(client)
    base = f"/api/incidents/{incident['id']}/line-colours"
    sample = client.post(f"{base}/sample", json={"u": 80, "v": 60})
    assert sample.status_code == 200, sample.text
    assert sample.json()["colour"].startswith("#") and len(sample.json()["colour"]) == 7
    assert client.post(f"{base}/sample", json={"u": 500, "v": 60}).status_code == 422

    preview = client.get(f"{base}/preview.jpg", params={"colours": "ffffff,ffee00", "tolerance": 30})
    assert preview.status_code == 200 and preview.headers["content-type"] == "image/jpeg"
    assert preview.content[:2] == b"\xff\xd8"
    assert client.get(f"{base}/preview.jpg", params={"colours": "zz"}).status_code == 422
    assert client.get("/api/incidents/inc_missing/line-colours/preview.jpg",
                      params={"colours": "ffffff"}).status_code == 404


# --- Pitch size ----------------------------------------------------------

@pytest.mark.skipif(FFMPEG is None, reason="ffmpeg is not on PATH")
def test_a_known_pitch_size_is_saved_per_video_and_held_by_manual_fits(client: TestClient) -> None:
    incident = _incident(client)
    video = incident["video"]["video_id"]
    settings = f"/api/videos/{video}/field-settings"
    client.put(settings, json={"line_colours": {"colours": ["#ffffff"]}})
    saved = client.put(settings, json={"pitch_width": 64.0})
    assert saved.status_code == 200, saved.text
    # Only the fields sent change.
    assert saved.json()["line_colours"]["colours"] == ["#ffffff"]
    assert saved.json()["pitch_width"] == 64.0 and saved.json()["pitch_length"] is None
    assert client.put(settings, json={"pitch_width": 30.0}).status_code == 422

    url = f"/api/incidents/{incident['id']}/calibration"
    fit = client.post(f"{url}/solve", json={"points": _points()}).json()
    assert fit["size"]["width_fixed"] is True and fit["size"]["length_fixed"] is False
    assert fit["dimensions"]["width"] == 64.0
    record = client.put(url, json={"points": _points()}).json()
    assert record["dimensions"]["width"] == 64.0
    # The points are stored where they are on a 64 m wide pitch.
    corner = next(p for p in record["points"] if p["landmark_id"] == "left_penalty_area_corner_top")
    assert corner["z"] == pytest.approx(32 - 20.16)

    client.put(settings, json={"pitch_width": None})
    assert client.get(settings).json()["pitch_width"] is None
    assert client.get(settings).json()["line_colours"] is not None


# --- Pitch size changes ------------------------------------------------------

@pytest.mark.skipif(FFMPEG is None, reason="ffmpeg is not on PATH")
def test_a_new_pitch_size_refits_the_videos_manual_calibrations(client: TestClient) -> None:
    incident = _incident(client)
    video = incident["video"]["video_id"]
    url = f"/api/incidents/{incident['id']}/calibration"
    before = client.put(url, json={"points": _points()}).json()
    assert before["pitch"]["width_known"] is False and before["dimensions"]["width"] == 68
    assert before["pitch"]["anchor_end"] == "left"
    saved = client.put(f"/api/videos/{video}/field-settings", json={"pitch_width": 64.0}).json()
    assert saved["refitted"] == [incident["id"]] and saved["outdated"] == []
    after = client.get(url).json()
    assert after["dimensions"]["width"] == 64.0 and after["pitch"]["width_known"] is True
    assert after["updated_at"] != before["updated_at"]  # what was built on it is now out of date
    # The same size again changes nothing.
    assert client.put(f"/api/videos/{video}/field-settings", json={"pitch_width": 64.0}).json()["refitted"] == []


# --- Soccer on a football field --------------------------------------------

def test_the_template_has_the_football_lines_only_when_asked(client: TestClient) -> None:
    plain = client.get("/api/calibration/template").json()["lines"]
    assert not any(line["id"].startswith("football_") for line in plain)
    lines = client.get("/api/calibration/template", params={"football": "canadian"}).json()["lines"]
    football = [line for line in lines if line["id"].startswith("football_")]
    assert "football_yard_55" in {line["id"] for line in football}
    assert all(line["group"] == "American football field" for line in football)
    assert client.get("/api/calibration/template", params={"football": "rugby"}).status_code == 422


@pytest.mark.skipif(FFMPEG is None, reason="ffmpeg is not on PATH")
def test_on_a_football_field_the_network_is_not_used_and_football_lines_can_be_drawn(
        client: TestClient) -> None:
    incident = _incident(client)
    video = incident["video"]["video_id"]
    fake = _automatic(client)
    url = f"/api/incidents/{incident['id']}/calibration"
    saved = client.put(f"/api/videos/{video}/field-settings", json={"football": {"standard": "nfl"}})
    assert saved.status_code == 200 and saved.json()["football"]["standard"] == "nfl"

    result = client.post(f"{url}/automatic", json={"points": []}).json()
    assert fake.calls == [], "the network's calibration was not asked for"
    assert result["status"] == "failed" and "manually" in " ".join(result["warnings"])
    assert all(f is None for f in fake.filters)
    assert fake.detected == []  # validated (if at all) by the classical detector alone

    # A football line is accepted, and resolves where the football field starts.
    from backend.vision.calibration.gridiron.template import field, pitch_lines

    yard = next(line for line in pitch_lines(field("nfl"), PitchDimensions()) if line.id == "football_yard_left_10")
    drawn = {"line_id": "football_yard_left_10", "u1": 20.0, "v1": 30.0, "u2": 60.0, "v2": 100.0}
    body = client.post(f"{url}/solve", json={"points": _points(), "lines": [drawn]})
    assert body.status_code == 200, body.text
    assert body.json()["football"] is not None
    saved = client.put(url, json={"points": _points(), "lines": [drawn]}).json()
    line = saved["lines"][0]
    assert line["football"] is True and line["x1"] == pytest.approx(yard.a[0])

    # Off again: football lines are unknown, and the network is back.
    client.put(f"/api/videos/{video}/field-settings", json={"football": None})
    assert client.post(f"{url}/solve", json={"points": _points(), "lines": [drawn]}).status_code == 422
    client.post(f"{url}/automatic", json={"points": []})
    assert fake.calls

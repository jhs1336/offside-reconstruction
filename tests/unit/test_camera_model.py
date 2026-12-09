"""Tests for the camera model's deterministic parts.

Synthetic cameras with known parameters render the evidence (ground
markings, goal frames, clicks); each step must recover what was put in:
projection and axis conventions, the focal-length estimates, the
homography's decomposition, the fit to the evidence, its uncertainty and
the handling of what one planar view cannot determine. Accuracy on real
frames is measured by the SoccerNet benchmark, not here.
"""

from __future__ import annotations

import math

import numpy as np
import pytest

from backend.vision.calibration import homography as hg
from backend.vision.calibration.camera_model import (
    CameraPrior,
    Click,
    camera_for_hybrid,
    camera_for_points,
    camera_of,
    decompose,
    focal_from_homography,
    goal_segments,
    landmark_3d_map,
    landmark_world,
    look_at,
)
from backend.vision.calibration.camera_model.intrinsics import (
    FocalPrior,
    focal_candidates,
    focal_for_fov,
    focal_from_vertical,
    fov_for_focal,
    vanishing_point,
)
from backend.vision.calibration.camera_model.pose import nearest_camera
from backend.vision.calibration.camera_model.quality import visible_ground
from backend.vision.calibration.camera_model.refine import CameraSettings, LineClick
from backend.vision.calibration.hybrid_calibration.calibrator import PreparedFrame, fit_prepared
from backend.vision.calibration.hybrid_calibration.fit import Corrections
from backend.vision.calibration.hybrid_calibration.pipeline import fit_frame
from backend.vision.calibration.models import PitchDimensions
from backend.vision.calibration.pitch_model import DEFAULT_PITCH, landmarks, straight_line_map
from backend.vision.calibration.semantic_markings.classes import LINE_BY_ID
from backend.vision.calibration.semantic_markings.models import SemanticDetection, SemanticLine
from tests.unit.test_hybrid_calibration import synthetic_detection, synthetic_evidence

W, H = 960, 540
#: A main camera behind the bottom touchline, looking at the left penalty area.
MAIN = look_at([40.0, 18.0, 105.0], [14.0, 0.0, 26.0], 2000.0, W, H, roll_deg=0.5, lens_k=0.03)


def goal_lines(cam, dims: PitchDimensions = DEFAULT_PITCH) -> dict[str, list]:
    """The goal frames' images, as the network would report them."""
    out = {}
    for class_id, seg in goal_segments(dims).items():
        p, front = cam.project(np.array([seg.a, seg.b]))
        if front.all() and np.all((p[:, 0] > 0) & (p[:, 0] < cam.width) & (p[:, 1] > 0) & (p[:, 1] < cam.height)):
            out[class_id] = p.tolist()
    return out


def clicks_for(cam, ids, noise: float = 0.0, seed: int = 0) -> list[Click]:
    rng = np.random.default_rng(seed)
    out = []
    for i in ids:
        p, _ = cam.project(landmark_world(i, DEFAULT_PITCH)[None])
        u, v = p[0] + rng.normal(0, noise, 2)
        out.append(Click(i, float(u), float(v)))
    return out


def visible_landmarks(cam) -> list[str]:
    out = []
    for lm in landmarks(DEFAULT_PITCH):
        p, f = cam.project(np.array([[lm.x, 0.0, lm.z]]))
        if f[0] and 0 <= p[0, 0] <= cam.width and 0 <= p[0, 1] <= cam.height:
            out.append(lm.id)
    return out


# --- the camera and its conventions ----------------------------------------------


def test_ground_homography_and_projection_agree():
    cam = look_at([52.5, 15.0, 100.0], [30.0, 0.0, 30.0], 1800.0, W, H)
    pitch = np.array([[10.0, 5.0], [52.5, 34.0], [30.0, 60.0]])
    world = np.column_stack([pitch[:, 0], np.zeros(3), pitch[:, 1]])
    image, front = cam.project_undistorted(world)
    hom = np.column_stack([pitch, np.ones(3)]) @ cam.ground_homography().T
    assert front.all() and np.all(hom[:, 2] > 0)
    assert np.allclose(hom[:, :2] / hom[:, 2:3], image)
    p = np.column_stack([world, np.ones(3)]) @ cam.projection_matrix.T
    assert np.allclose(p[:, :2] / p[:, 2:3], image)
    assert np.allclose(cam.translation, -cam.rotation @ cam.centre)


def test_rays_meet_the_ground_and_planes_above_it():
    cam = look_at([52.5, 15.0, 100.0], [30.0, 0.0, 30.0], 1800.0, W, H, lens_k=0.04)
    world = np.array([[20.0, 0.0, 30.0], [40.0, 1.8, 50.0]])
    image, _ = cam.project(world)
    assert np.allclose(cam.to_plane(image[:1]), world[:1], atol=1e-6)
    assert np.allclose(cam.to_plane(image[1:], height_m=1.8), world[1:], atol=1e-6)
    # Above the horizon the ray never reaches the ground.
    assert np.isnan(cam.to_plane(np.array([[480.0, -2000.0]]))).all()


def test_axes_and_angles():
    cam = look_at([52.5, 15.0, 100.0], [52.5, 0.0, 34.0], 1800.0, W, H)
    assert cam.pan_deg == pytest.approx(0.0, abs=1e-9)
    assert cam.tilt_deg == pytest.approx(math.degrees(math.atan2(15.0, 66.0)))
    assert cam.roll_deg == pytest.approx(0.0, abs=1e-9)
    # Looking across from the bottom side: +x is to the right, the top
    # touchline is higher in the image than the bottom one.
    (left, right), _ = cam.project(np.array([[40.0, 0.0, 34.0], [65.0, 0.0, 34.0]]))
    assert right[0] > left[0]
    (far, near), _ = cam.project(np.array([[52.5, 0.0, 0.0], [52.5, 0.0, 68.0]]))
    assert far[1] < near[1]
    # Up in the world is up in the image.
    (foot, head), _ = cam.project(np.array([[52.5, 0.0, 34.0], [52.5, 1.8, 34.0]]))
    assert head[1] < foot[1]
    assert look_at([52.5, 15.0, 100.0], [80.0, 0.0, 34.0], 1800.0, W, H).pan_deg > 0
    assert cam.fov_deg[0] == pytest.approx(fov_for_focal(1800.0, W))


def test_positive_roll_raises_the_horizon_on_the_right():
    cam = look_at([52.5, 15.0, 100.0], [52.5, 0.0, 34.0], 1800.0, W, H, roll_deg=2.0)
    assert cam.roll_deg == pytest.approx(2.0, abs=0.1)
    far = np.array([[52.5 - 1e6, 0.0, 100.0 - 1e7], [52.5 + 1e6, 0.0, 100.0 - 1e7]])
    (a, b), _ = cam.project_undistorted(far)
    assert b[1] < a[1]


# --- goal frames -------------------------------------------------------------------


def test_goal_frame_geometry():
    d = DEFAULT_PITCH
    segs = goal_segments(d)
    top, bottom, bar = segs["goal_left_post_top"], segs["goal_left_post_bottom"], segs["goal_left_crossbar"]
    # Post centrelines 7.32 m + one post width apart, standing on the goal line.
    assert bottom.a[2] - top.a[2] == pytest.approx(7.32 + 0.12)
    assert top.a == (0.0, 0.0, d.width / 2 - 3.66 - 0.06)
    assert bar.a[1] == pytest.approx(2.44 + 0.06)
    assert segs["goal_right_post_top"].a[0] == d.length
    corners = landmark_3d_map(d)
    assert corners["left_crossbar_top"].world == (0.0, 2.44, d.width / 2 - 3.66)
    # Each corner sits straight above the ground template's post base.
    base = {lm.id: lm for lm in landmarks(d)}["right_goal_post_bottom"]
    c = corners["right_crossbar_bottom"]
    assert (c.x, c.z) == (base.x, base.z) and c.y == 2.44
    assert landmark_world("left_crossbar_top", d)[1] == 2.44
    assert landmark_world("corner_top_left", d).tolist() == [0.0, 0.0, 0.0]
    assert landmark_world("nonsense", d) is None


# --- step 2: intrinsics ---------------------------------------------------------------


def test_focal_from_homography_is_exact_for_a_real_camera():
    for f in (900.0, 2000.0, 5000.0):
        cam = look_at([30.0, 20.0, 100.0], [20.0, 0.0, 30.0], f, W, H)
        assert focal_from_homography(cam.ground_homography(), W, H) == pytest.approx(f, rel=1e-6)
    # Scale and sign of the homography do not matter.
    assert focal_from_homography(-3.0 * MAIN.ground_homography(), W, H) == pytest.approx(2000.0, rel=1e-6)


def test_focal_from_the_vertical_vanishing_point():
    cam = look_at([-10.0, 15.0, 34.0], [20.0, 0.0, 34.0], 900.0, W, H)
    posts = [cam.project_undistorted(np.array(s))[0] for s in
             ((goal_segments()["goal_left_post_top"].a, goal_segments()["goal_left_post_top"].b),
              (goal_segments()["goal_left_post_bottom"].a, goal_segments()["goal_left_post_bottom"].b))]
    v = vanishing_point(posts)
    f = focal_from_vertical(cam.ground_homography(), v, W, H, lines=posts)
    assert f == pytest.approx(900.0, rel=1e-3)
    # Posts too close to parallel locate the point too poorly to use.
    assert focal_from_vertical(cam.ground_homography(), v, W, H, min_angle_deg=45.0, lines=posts) is None


def test_focal_candidates_fall_back_on_the_prior():
    prior = FocalPrior(fov_deg=30.0)
    cands = focal_candidates(MAIN.ground_homography(), W, H, prior, given_px=1500.0)
    assert [c.source for c in cands] == ["given", "homography", "prior"]
    assert cands[-1].focal_px == pytest.approx(focal_for_fov(30.0, W))
    # A homography no camera makes (a mirror) gives no estimate from it.
    mirror = MAIN.ground_homography() @ np.diag([-1.0, 1.0, 1.0])
    assert [c.source for c in focal_candidates(mirror, W, H, prior)][-1] == "prior"


# --- step 3: pose -----------------------------------------------------------------------


def test_decomposition_recovers_the_camera():
    cam = look_at([40.0, 18.0, 105.0], [14.0, 0.0, 26.0], 2000.0, W, H, roll_deg=1.0)
    out = decompose(5.0 * cam.ground_homography(), 2000.0, W, H)
    assert np.allclose(out.rotation, cam.rotation, atol=1e-9)
    assert np.allclose(out.centre, cam.centre, atol=1e-6)


def test_decomposition_rejects_a_camera_under_the_pitch():
    mirror = MAIN.ground_homography() @ np.diag([1.0, -1.0, 1.0])
    assert decompose(mirror, 2000.0, W, H) is None


def test_nearest_camera_repairs_a_wrong_focal_length():
    h = MAIN.ground_homography()
    start = decompose(h, 1400.0, W, H)
    pitch = visible_ground(MAIN, DEFAULT_PITCH)
    cam = nearest_camera(start, h, pitch, FocalPrior(sigma_log=10.0))
    assert cam.focal_px == pytest.approx(2000.0, rel=1e-3)
    assert np.allclose(cam.centre, MAIN.centre, atol=0.05)


# --- steps 4 to 6: the fit ------------------------------------------------------------------


def _automatic(cam, goals: bool = True, noise: float = 0.3):
    h = cam.ground_homography()
    ev = synthetic_evidence(h, cam.lens_k, noise=noise)
    det = synthetic_detection(h, cam.lens_k, lines=goal_lines(cam) if goals else None)
    if goals:
        det = det.model_copy(update={"lines": [ln.model_copy(update={"kind": "goal_frame", "marking_id": None,
                                                                     "edge": None}) for ln in det.lines]})
    ff = fit_frame(det, ev)
    return ff.candidate.result, det, ev


def test_automatic_camera_recovers_the_camera_and_uses_the_goal_frame():
    result, det, ev = _automatic(MAIN)
    model, fit = camera_for_hybrid(result, DEFAULT_PITCH, det, ev)
    assert model.status == "ok"
    assert model.intrinsics.focal_px == pytest.approx(2000.0, rel=0.01)
    assert np.allclose(model.pose.position_m, MAIN.centre, atol=0.3)
    assert model.lens.k == pytest.approx(0.03, abs=0.003)
    assert model.pose.roll_deg == pytest.approx(MAIN.roll_deg, abs=0.1)
    assert model.focal_source == "measured"
    assert "goal frame" in model.evidence and model.quality.goal_structures
    assert model.quality.goal_rms_px < 1.0
    assert model.uncertainty.height_px < 1.0
    # The stored model rebuilds the same camera.
    cam = camera_of(model)
    world = np.array([[5.0, 2.44, 30.0], [16.5, 0.0, 13.84]])
    assert np.allclose(cam.project(world)[0], MAIN.project(world)[0], atol=1.0)
    assert len(model.uncertainty.covariance) == len(model.uncertainty.parameters)


def test_automatic_camera_without_goal_frames():
    result, det, ev = _automatic(MAIN, goals=False)
    model, _ = camera_for_hybrid(result, DEFAULT_PITCH, det, ev)
    assert model.intrinsics.focal_px == pytest.approx(2000.0, rel=0.01)
    assert "goal frame" not in model.evidence and model.quality.goal_rms_px is None


def test_reported_uncertainty_is_inflated_for_line_evidence():
    result, det, ev = _automatic(MAIN, goals=False)
    plain, _ = camera_for_hybrid(result, DEFAULT_PITCH, det, ev, settings=CameraSettings(uncertainty_inflation=1.0))
    inflated, _ = camera_for_hybrid(result, DEFAULT_PITCH, det, ev)
    assert inflated.uncertainty.focal_relative == pytest.approx(8 * plain.uncertainty.focal_relative, rel=0.05)


def test_manual_camera_from_clicks_and_goal_corners():
    clicks = clicks_for(MAIN, visible_landmarks(MAIN), noise=0.5)
    pitch = np.array([landmark_world(c.landmark_id, DEFAULT_PITCH)[[0, 2]] for c in clicks])
    h, _ = hg.fit_pitch_to_image(pitch, np.array([(c.u, c.v) for c in clicks]), robust=False, threshold_px=0)
    # The manual homography has no lens; the clicks were made with one, so
    # compare away from the edges.
    model, _ = camera_for_points(h, W, H, DEFAULT_PITCH, clicks)
    assert model.status == "ok" and model.lens.k == 0.0
    assert model.intrinsics.focal_px == pytest.approx(2000.0, rel=0.05)
    corners = clicks_for(MAIN, ["left_crossbar_top", "left_crossbar_bottom"], noise=0.5, seed=1)
    with_goal, _ = camera_for_points(h, W, H, DEFAULT_PITCH, clicks + corners)
    assert "clicks" in with_goal.evidence
    errors = {c.landmark_id: c.image_error_px for c in with_goal.quality.clicks}
    assert errors["left_crossbar_top"] < 3.0


def _manual(cam, ids, noise: float, seed: int = 0):
    clicks = clicks_for(cam, ids, noise=noise, seed=seed)
    pitch = np.array([landmark_world(c.landmark_id, DEFAULT_PITCH)[[0, 2]] for c in clicks])
    h, _ = hg.fit_pitch_to_image(pitch, np.array([(c.u, c.v) for c in clicks]), robust=False, threshold_px=0)
    return camera_for_points(h, W, H, DEFAULT_PITCH, clicks)[0]


def _vertical_error(true_cam, model) -> float:
    """Pixel error of where a 1.8 m vertical's top lands relative to its foot."""
    world = np.array([[12.0, 0.0, 30.0], [12.0, 1.8, 30.0]])
    true_v = np.diff(true_cam.project(world)[0], axis=0)
    fit_v = np.diff(camera_of(model).project(world)[0], axis=0)
    return float(np.hypot(*(true_v - fit_v)[0]))


def test_an_overhead_view_leaves_the_focal_length_to_the_prior():
    """Looking straight down, the image plane is parallel to the pitch and
    the view has no perspective: the focal length and the camera's height
    trade off exactly. The model says the prior decided the focal length and
    reports the large uncertainty that follows."""
    cam = look_at([12.0, 80.0, 34.5], [12.0, 0.0, 34.0], 2500.0, W, H)
    model = _manual(cam, visible_landmarks(cam), noise=0.5)
    assert model.status == "ok"
    assert model.focal_source == "prior"
    assert any("perspective" in a for a in model.assumptions)
    assert model.uncertainty.focal_relative == pytest.approx(FocalPrior().sigma_log, rel=0.05)
    assert model.uncertainty.position_m[1] > 10.0
    assert any("perspective" in w for w in model.warnings)


def test_a_long_lens_still_places_a_vertical_precisely():
    """A distant camera with a 2.75 degree lens sees the pitch with little
    perspective: six noisy clicks fix the focal length only to about 10%.
    The image of a player-sized vertical is still placed to a pixel."""
    cam = look_at([16.0, 60.0, 700.0], [12.0, 0.0, 34.0], 20000.0, W, H)
    ids = ["left_penalty_area_corner_top", "left_penalty_area_corner_bottom", "left_goal_area_corner_top",
           "left_goal_area_corner_bottom", "left_penalty_area_goal_line_top", "left_penalty_area_goal_line_bottom"]
    model = _manual(cam, ids, noise=2.0)
    assert model.uncertainty.focal_relative > 0.05
    assert _vertical_error(cam, model) < 1.0
    assert model.uncertainty.height_px < 1.0


def test_position_prior_used_only_when_it_agrees():
    result, det, ev = _automatic(MAIN, goals=False)
    near = CameraPrior((40.5, 18.2, 105.3), sigma_m=2.0)
    model, _ = camera_for_hybrid(result, DEFAULT_PITCH, det, ev, prior=near)
    assert "camera position from other frames" in model.evidence
    far = CameraPrior((80.0, 25.0, 140.0), sigma_m=2.0)
    model, _ = camera_for_hybrid(result, DEFAULT_PITCH, det, ev, prior=far)
    assert "camera position from other frames" not in model.evidence
    assert any("different camera" in w for w in model.warnings)


def test_clicks_on_the_goal_frame():
    """An accurate click on a crossbar corner is followed exactly; one that
    the painted lines contradict pulls the camera towards it, and the miss
    is reported."""
    result, det, ev = _automatic(MAIN, goals=False)
    click = clicks_for(MAIN, ["left_crossbar_bottom"])[0]
    model, _ = camera_for_hybrid(result, DEFAULT_PITCH, det, ev, clicks=[click])
    assert "clicks" in model.evidence
    assert model.quality.clicks[0].image_error_px < 0.3
    moved = Click(click.landmark_id, click.u + 2.0, click.v)
    model, _ = camera_for_hybrid(result, DEFAULT_PITCH, det, ev, clicks=[moved])
    assert 0.3 < model.quality.clicks[0].image_error_px < 1.9


def test_a_drawn_line_correction_moves_the_camera_where_the_lines_are_silent():
    """The pitch is 65 m wide but the top touchline is not detected, so the
    ground evidence cannot see the width: the camera keeps 68 m and puts the
    touchline off. Drawing over the touchline (a correction to the whole
    automatic calibration: the hybrid fit, then its camera) puts it on the
    line."""
    dims = PitchDimensions(width=65.0)
    h = MAIN.ground_homography()
    present = {"goal_line_left", "goal_area_left_top", "goal_area_left_front", "goal_area_left_bottom",
               "penalty_area_left_top", "penalty_area_left_front", "penalty_area_left_bottom", "penalty_arc_left"}
    ev = synthetic_evidence(h, MAIN.lens_k, dims=dims, classes=present)
    det = synthetic_detection(h, MAIN.lens_k, dims=dims)
    det = det.model_copy(update={"keypoints": [k for k in det.keypoints if k.landmark_id != "corner_top_left"]})
    # The top touchline (z = 0) does not move with the width.
    a, b = np.array([3.0, 0.0, 0.0]), np.array([25.0, 0.0, 0.0])
    ends, front = MAIN.project(np.array([a, b]))
    assert front.all() and np.all((ends >= 0) & (ends <= [W, H]))
    click = LineClick("touchline_top", *ends[0], *ends[1])

    def miss(model) -> float:
        (p, q), _ = camera_of(model).project(np.array([a, b]))
        n = np.array([q[1] - p[1], p[0] - q[0]]) / np.hypot(*(q - p))
        return max(abs((ends[0] - p) @ n), abs((ends[1] - p) @ n))

    frame = PreparedFrame(det, ev, None, {})
    plain = fit_prepared(frame).camera
    drawn = Corrections.of([], [(click.line_id, click.u1, click.v1, click.u2, click.v2)])
    fixed = fit_prepared(frame, corrections=drawn).camera
    assert miss(plain) > 3.0
    assert "clicks" in fixed.evidence and miss(fixed) < 0.5


def test_goal_lines_named_as_the_other_goal_are_still_used():
    """The network sometimes names a goal's post as the other goal's; the
    mirrored name is tried."""
    result, det, ev = _automatic(MAIN)
    swapped = []
    for ln in det.lines:
        cid = ln.class_id.replace("left", "right") if ln.kind == "goal_frame" else ln.class_id
        swapped.append(ln.model_copy(update={"class_id": cid}))
    model, _ = camera_for_hybrid(result, DEFAULT_PITCH, det.model_copy(update={"lines": swapped}), ev)
    assert model.quality.goal_structures and all("left" in g for g in model.quality.goal_structures)


def test_failed_camera_for_a_mirrored_homography():
    mirror = MAIN.ground_homography() @ np.diag([1.0, -1.0, 1.0])
    model, _ = camera_for_points(mirror, W, H, DEFAULT_PITCH, [])
    assert model.status == "failed" and model.warnings


def _goal_line(class_id: str, pts) -> SemanticLine:
    return SemanticLine(class_id=class_id, kind=LINE_BY_ID[class_id].kind, marking_id=None, edge=None,
                        points=[tuple(map(float, p)) for p in pts], confidence=0.9)


def test_detection_helper_kinds():
    det = SemanticDetection(model="x", image_width=W, image_height=H, input_width=W, input_height=H,
                            lines=[_goal_line("goal_left_crossbar", [(0, 0), (10, 0)])])
    assert det.lines[0].kind == "goal_frame"


def test_a_manual_camera_follows_the_fitted_pitch_where_nobody_clicked():
    # Clicks bunched in one corner of the view, placed by eye, and the pitch
    # fitted to them: the camera must agree with that pitch over the whole
    # frame, not only at the clicks, and still follow the goal-frame clicks.
    from backend.vision.calibration.camera_model.solve import ground_samples

    # A camera without lens distortion, as a Veo's reprojected view.
    cam = look_at([40.0, 18.0, 105.0], [14.0, 0.0, 26.0], 2000.0, W, H, roll_deg=0.5)
    near = [i for i in visible_landmarks(cam) if i.startswith("left_")][:5]
    clicks = clicks_for(cam, near, noise=1.5, seed=3)
    corners = clicks_for(cam, ["left_crossbar_top", "left_crossbar_bottom"], noise=0.5, seed=1)
    h = cam.ground_homography()
    h = h / h[2, 2]
    model, _ = camera_for_points(h, W, H, DEFAULT_PITCH, clicks + corners)
    assert model.status == "ok" and "fitted pitch" in model.evidence
    samples = ground_samples(h, W, H, DEFAULT_PITCH)
    assert samples is not None and len(samples.world) > 20
    projected = camera_of(model).project(samples.world)[0]
    assert np.median(np.linalg.norm(projected - samples.image, axis=1)) < 2.0
    errors = {c.landmark_id: c.image_error_px for c in model.quality.clicks}
    assert errors["left_crossbar_top"] < 2.0 and errors["left_crossbar_bottom"] < 2.0


def test_with_lens_distortion_the_fitted_pitch_costs_the_goal_clicks_a_little():
    # A manual homography has no lens: following it on distorted footage
    # pulls the camera a few pixels off goal-frame clicks (the price paid
    # for the camera agreeing with the pitch everywhere).
    near = [i for i in visible_landmarks(MAIN) if i.startswith("left_")][:5]
    clicks = clicks_for(MAIN, near, noise=1.5, seed=3)
    corners = clicks_for(MAIN, ["left_crossbar_top", "left_crossbar_bottom"], noise=0.5, seed=1)
    h = MAIN.ground_homography()
    model, _ = camera_for_points(h / h[2, 2], W, H, DEFAULT_PITCH, clicks + corners)
    errors = {c.landmark_id: c.image_error_px for c in model.quality.clicks}
    assert errors["left_crossbar_top"] < 6.0 and errors["left_crossbar_bottom"] < 6.0


def test_no_samples_when_the_pitch_is_out_of_view():
    from backend.vision.calibration.camera_model.solve import ground_samples

    away = np.array([[1.0, 0.0, 5000.0], [0.0, 1.0, 5000.0], [0.0, 0.0, 1.0]])
    assert ground_samples(away, W, H, DEFAULT_PITCH) is None

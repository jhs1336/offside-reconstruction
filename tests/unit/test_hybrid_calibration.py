"""Tests for the hybrid automatic calibration's deterministic parts.

Accuracy on real frames is measured by the SoccerNet benchmark, not here.
These tests build synthetic evidence by drawing the pitch template through
a known camera (homography, lens and pitch size) and check that each piece
recovers what was put in: the lens model, distances to mapped markings,
evidence sampling, the fit, the starting guesses, the self-checks and the
rating, the public result, the evaluation helpers, and that the whole
pipeline runs from an image with a (randomly initialised) network.
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import cv2
import numpy as np
import pytest

from backend.vision.calibration.hybrid_calibration import evidence as evm
from backend.vision.calibration.hybrid_calibration.calibrator import (
    TRACK_MAX_MOVE_PX,
    ConfidenceRules,
    HybridCalibrator,
    PreparedFrame,
    describe,
    fit_prepared,
    project_template,
    rate,
)
from backend.vision.calibration.hybrid_calibration.evidence import Evidence
from backend.vision.calibration.hybrid_calibration.fit import Corrections, FitSettings, cauchy, refine, spread
from backend.vision.calibration.hybrid_calibration.hypotheses import (
    ImageLine,
    circle_hypothesis,
    corrections_hypothesis,
    dlt,
    refit_lines,
)
from backend.vision.calibration.hybrid_calibration.lens import distort, undistort
from backend.vision.calibration.hybrid_calibration.models import (
    image_to_pitch,
    map_image_to_pitch,
    map_pitch_to_image,
    pitch_to_image,
)
from backend.vision.calibration.hybrid_calibration.pipeline import fit_frame, moved_px
from backend.vision.calibration.hybrid_calibration.template import basis, distances, primitives, project
from backend.vision.calibration.hybrid_calibration.verify import Assessment, CameraEstimate, camera_check
from backend.vision.calibration.marking_detection.pipeline import Stages
from backend.vision.calibration.marking_detection.ridges import Centreline
from backend.vision.calibration.models import PitchDimensions
from backend.vision.calibration.pitch_model import DEFAULT_PITCH, landmark_map, straight_line_map
from backend.vision.calibration.semantic_markings.classes import KEYPOINT_IDS, LINE_BY_ID, LINE_IDS
from backend.vision.calibration.semantic_markings.detector import build_network, save_checkpoint
from backend.vision.calibration.semantic_markings.labels import SemanticLabels
from backend.vision.calibration.semantic_markings.models import SemanticDetection, SemanticKeypoint, SemanticLine
from backend.vision.evaluation.reference_calibration import annotation_fit
from backend.vision.evaluation.semantic_metrics import CalibrationScore, rotated_half_turn

W, H = 960, 540


def camera_homography(focal: float, position: tuple[float, float, float], target: tuple[float, float],
                      width: int = W, height: int = H) -> np.ndarray:
    """Pitch-to-image homography of a pinhole camera at ``position`` (x, z,
    height in metres) looking at the pitch point ``target``."""
    centre = np.array([position[0], position[1], -position[2]])  # third axis points into the ground
    forward = np.array([target[0], target[1], 0.0]) - centre
    forward /= np.linalg.norm(forward)
    down = np.array([0.0, 0.0, 1.0])
    y = down - (down @ forward) * forward
    y /= np.linalg.norm(y)
    x = np.cross(y, forward)
    rot = np.array([x, y, forward])
    t = -rot @ centre
    k = np.array([[focal, 0, width / 2], [0, focal, height / 2], [0, 0, 1]])
    return k @ np.column_stack([rot[:, 0], rot[:, 1], t])


#: A main-camera view of the left penalty area with the top touchline in
#: frame, so the pitch width is observable: pitch (x, z) metres to pixels.
VIEW = camera_homography(2000.0, (40.0, 105.0, 18.0), (14.0, 26.0))
#: A midfield view: centre circle, halfway line and top touchline only.
MIDFIELD = camera_homography(2400.0, (52.5, 110.0, 20.0), (50.0, 24.0))


def synthetic_evidence(h: np.ndarray, k: float = 0.0, dims: PitchDimensions = DEFAULT_PITCH,
                       classes: set[str] | None = None, noise: float = 0.0, seed: int = 0) -> Evidence:
    """Points along every visible ground marking (as the classical detector
    would find them), named by one-hot heatmap values."""
    rng = np.random.default_rng(seed)
    pts, normals, probs = [], [], []
    for c, class_id in enumerate(LINE_IDS):
        prim = primitives(dims).get(class_id)
        if prim is None or (classes is not None and class_id not in classes):
            continue
        img, front = project(h, prim.samples(0.1))
        img = distort(img, k, W, H)
        tangent = np.gradient(img, axis=0)
        normal = np.column_stack([-tangent[:, 1], tangent[:, 0]])
        normal /= np.linalg.norm(normal, axis=1, keepdims=True)
        inside = front & (img[:, 0] > 0) & (img[:, 0] < W) & (img[:, 1] > 0) & (img[:, 1] < H)
        if inside.sum() < 2:
            continue
        img = img[inside] + normal[inside] * rng.normal(0, noise, (inside.sum(), 1))
        pts.append(img)
        normals.append(normal[inside])
        p = np.zeros((inside.sum(), len(LINE_IDS)), np.float32)
        p[:, c] = 0.9
        probs.append(p)
    return Evidence(np.vstack(pts), np.vstack(normals), np.vstack(probs), np.ones(sum(map(len, pts)), np.int64))


def synthetic_detection(h: np.ndarray, k: float = 0.0, dims: PitchDimensions = DEFAULT_PITCH,
                        lines: dict[str, list] | None = None) -> SemanticDetection:
    """The network's view: every landmark that lands in the frame."""
    template = landmark_map(dims)
    keypoints = []
    for kp in KEYPOINT_IDS:
        img, front = project(h, np.array([[template[kp].x, template[kp].z]]))
        u, v = distort(img, k, W, H)[0]
        if front[0] and 0 <= u <= W and 0 <= v <= H:
            keypoints.append(SemanticKeypoint(landmark_id=kp, u=float(u), v=float(v), confidence=0.9))
    sem_lines = [SemanticLine(class_id=c, kind=LINE_BY_ID[c].kind, marking_id=LINE_BY_ID[c].marking_id,
                              edge=LINE_BY_ID[c].edge, points=[tuple(map(float, p)) for p in pts], confidence=0.9)
                 for c, pts in (lines or {}).items()]
    return SemanticDetection(model="synthetic", image_width=W, image_height=H, input_width=640, input_height=360,
                             keypoints=keypoints, lines=sem_lines)


def landmark_error(h_fit: np.ndarray, k_fit: float, dims_fit: PitchDimensions, h_true: np.ndarray,
                   k_true: float = 0.0, dims_true: PitchDimensions = DEFAULT_PITCH) -> float:
    """Largest image distance between where two calibrations put the
    landmarks that are in frame."""
    fit_lm, true_lm = landmark_map(dims_fit), landmark_map(dims_true)
    ids = list(true_lm)
    truth, front = project(h_true, np.array([(true_lm[i].x, true_lm[i].z) for i in ids]))
    truth = distort(truth, k_true, W, H)
    seen = front & (truth[:, 0] >= 0) & (truth[:, 0] <= W) & (truth[:, 1] >= 0) & (truth[:, 1] <= H)
    fitted, _ = project(h_fit, np.array([(fit_lm[i].x, fit_lm[i].z) for i in ids]))
    fitted = distort(fitted, k_fit, W, H)
    return float(np.max(np.hypot(*(fitted[seen] - truth[seen]).T)))


def nudged(h: np.ndarray, du: float = 6.0, dv: float = -4.0, angle_deg: float = 0.6) -> np.ndarray:
    a = math.radians(angle_deg)
    c = np.array([W / 2, H / 2])
    rot = np.array([[math.cos(a), -math.sin(a)], [math.sin(a), math.cos(a)]])
    m = np.eye(3)
    m[:2, :2] = rot
    m[:2, 2] = c - rot @ c + (du, dv)
    return m @ h


# --- lens ---------------------------------------------------------------------


@pytest.mark.parametrize("k", [-0.1, 0.0, 0.04, 0.12])
def test_distort_inverts_undistort(k):
    rng = np.random.default_rng(1)
    pts = rng.uniform((0, 0), (W, H), (200, 2))
    assert np.abs(distort(undistort(pts, k, W, H), k, W, H) - pts).max() < 1e-9


def test_lens_leaves_the_centre_and_bends_the_corners():
    corner = np.array([[0.0, 0.0]])
    centre = np.array([[W / 2, H / 2]])
    assert np.allclose(undistort(centre, 0.05, W, H), centre)
    # Positive k pulls undistorted points towards the centre (pincushion).
    moved = undistort(corner, 0.05, W, H)[0]
    # By k / (1 + k) of the half-diagonal: 4.8%, about 23 px here.
    assert np.allclose(moved, np.array([W / 2, H / 2]) * (1 - 1 / 1.05))


# --- template geometry --------------------------------------------------------


def test_line_distance_is_the_perpendicular_pixel_distance():
    prim = primitives()["penalty_area_left_front"]
    a, b = project(VIEW, np.array([prim.a, prim.b]))[0]
    d = (b - a) / np.hypot(*(b - a))
    n = np.array([-d[1], d[0]])
    pts = np.array([a + 0.3 * (b - a) + 2.5 * n, a + 0.6 * (b - a) - 1.0 * n])
    dist, normal, inside = distances(VIEW, prim, pts)
    assert np.allclose(np.abs(dist), [2.5, 1.0], atol=1e-6)
    assert np.sign(dist[0]) != np.sign(dist[1]) and inside.all()
    assert np.allclose(np.abs(normal @ n), 1.0)


def test_circle_distance_is_accurate_near_the_curve():
    prim = primitives()["penalty_arc_left"]
    img, _ = project(VIEW, prim.samples(0.5))
    tangent = np.gradient(img, axis=0)
    normal = np.column_stack([-tangent[:, 1], tangent[:, 0]])
    normal /= np.linalg.norm(normal, axis=1, keepdims=True)
    for offset in (-2.0, 1.5):
        dist, _, inside = distances(VIEW, prim, img[2:-2] + offset * normal[2:-2])
        assert inside.all()
        # First order in the offset: a few percent of it at most.
        assert np.abs(np.abs(dist) - abs(offset)).max() < 0.05 * abs(offset)


def test_points_past_the_end_of_an_edge_are_outside_its_extent():
    prim = primitives()["goal_area_left_top"]  # x from 0 to 5.5
    pitch = np.array([[2.0, prim.a[1]], [9.0, prim.a[1]]])
    img, _ = project(VIEW, pitch)
    _, _, inside = distances(VIEW, prim, img, margin_m=1.0)
    assert inside.tolist() == [True, False]


def test_template_basis_follows_the_pitch_size():
    tb = basis()
    other = DEFAULT_PITCH.model_copy(update={"length": 100.0, "width": 64.0})
    lines = tb.lines(-5.0, -4.0)
    for i, name in enumerate(tb.line_ids):
        p = primitives(other)[name]
        expected = np.cross([*p.a, 1.0], [*p.b, 1.0])
        assert np.allclose(np.cross(lines[i], expected / np.linalg.norm(expected)), 0, atol=1e-9)
    landmarks = tb.landmarks(-5.0, -4.0)
    truth = landmark_map(other)
    assert np.allclose(landmarks, [(truth[i].x, truth[i].z) for i in tb.landmark_ids])


# --- evidence -----------------------------------------------------------------


def test_heatmap_sampling_is_bilinear_in_continuous_coordinates():
    heat = np.tile(np.arange(10, dtype=np.float32), (2, 6, 1))  # value = column index
    pts = np.array([[1.5, 1.5], [3.0, 2.0], [9.0, 3.0]]) * 2  # source px, 2 per heatmap px
    values = evm.sample(heat, (2.0, 2.0), pts)
    # Heatmap pixel j covers [j, j + 1), so source x maps to x / 2 - 0.5.
    assert np.allclose(values[:, 0], [1.0, 2.5, 8.5])


def test_merging_averages_points_and_directions_per_cell():
    pts = np.array([[0.5, 0.5], [1.5, 1.0], [10.2, 10.2]])
    angle = np.radians([10.0, 190.0, 90.0])  # opposite normals agree
    orient = np.column_stack([np.cos(2 * angle), np.sin(2 * angle)])
    pos, normals, counts = evm.merge_cells(pts, orient, 3.0)
    assert counts.tolist() == [2, 1]
    assert np.allclose(pos[0], [1.0, 0.75])
    assert abs(abs(normals[0] @ [math.cos(angle[0]), math.sin(angle[0])]) - 1) < 1e-9


def test_centreline_points_move_to_the_continuous_convention():
    mask = np.zeros((4, 5), bool)
    mask[2, 3] = True
    points = np.zeros((4, 5, 2), np.float32)
    points[2, 3] = (3.2, 1.9)
    orientation = np.zeros((4, 5, 2), np.float32)
    orientation[2, 3] = (1.0, 0.0)
    line = Centreline(mask, points, orientation)
    stages = Stages(np.zeros((4, 5, 3), np.uint8), mask, False, line, mask, np.zeros((0, 4)), np.zeros(0))
    pts, orient = evm.centreline_points(stages, 2.0)
    assert np.allclose(pts, [[(3.2 + 0.5) * 2, (1.9 + 0.5) * 2]]) and np.allclose(orient, [[1.0, 0.0]])


# --- fit ----------------------------------------------------------------------


def test_refine_recovers_homography_lens_and_pitch_width():
    true_dims = DEFAULT_PITCH.model_copy(update={"width": 65.0})
    k = 0.03
    ev = synthetic_evidence(VIEW, k, true_dims, noise=0.3, seed=2)
    # Outliers: points named as markings they are not near.
    rng = np.random.default_rng(3)
    bad = Evidence(rng.uniform((0, 0), (W, H), (300, 2)), np.tile([1.0, 0.0], (300, 1)),
                   np.eye(len(LINE_IDS), dtype=np.float32)[rng.integers(0, 20, 300)] * 0.9, np.ones(300, np.int64))
    ev = Evidence(*(np.concatenate([a, b]) for a, b in zip(
        (ev.points, ev.normals, ev.probs, ev.counts), (bad.points, bad.normals, bad.probs, bad.counts))))
    det = synthetic_detection(VIEW, k, true_dims)
    result = refine(nudged(VIEW), ev, det)
    assert result is not None
    assert abs(result.k - k) < 0.005
    assert abs(result.dimensions.width - 65.0) < 0.3
    assert landmark_error(result.homography, result.k, result.dimensions, VIEW, k, true_dims) < 0.3


def test_refine_without_lens_and_size_keeps_them_fixed():
    ev = synthetic_evidence(VIEW)
    result = refine(nudged(VIEW), ev, synthetic_detection(VIEW), FitSettings(lens=False, pitch_size=False))
    assert result.k == 0.0 and result.dimensions == DEFAULT_PITCH
    assert landmark_error(result.homography, 0.0, DEFAULT_PITCH, VIEW) < 0.05


def test_uncertainty_is_small_when_pinned_down_and_huge_when_not():
    pinned = refine(VIEW, synthetic_evidence(VIEW), synthetic_detection(VIEW))
    grid = np.array([(x, z) for x in range(0, 31, 3) for z in range(0, 61, 6)], dtype=float)
    img, front = project(VIEW, grid)
    grid = grid[front & (img[:, 0] >= 0) & (img[:, 0] <= W) & (img[:, 1] >= 0) & (img[:, 1] <= H)]
    assert len(grid) > 20 and spread(pinned, grid).max() < 1.0
    # Two parallel lines leave the homography free along them.
    loose_ev = synthetic_evidence(VIEW, classes={"goal_area_left_top", "penalty_area_left_top"})
    empty = SemanticDetection(model="synthetic", image_width=W, image_height=H, input_width=640, input_height=360)
    loose = refine(VIEW, loose_ev, empty)
    assert loose is not None and spread(loose, grid).max() > 100


# --- starting guesses ---------------------------------------------------------


def test_points_and_lines_fit_a_homography_together():
    template = landmark_map()
    ids = ["left_penalty_area_corner_top", "left_goal_area_corner_bottom"]
    pitch = np.array([(template[i].x, template[i].z) for i in ids])
    image, _ = project(VIEW, pitch)
    lines_pitch, lines_image = [], []
    for name in ("goal_line_left", "touchline_top", "penalty_area_left_front"):
        p = primitives()[name]
        line = np.cross([*p.a, 1.0], [*p.b, 1.0])
        lines_pitch.append(line)
        lines_image.append(np.linalg.inv(VIEW).T @ line)
    h = dlt(image, pitch, np.array(lines_image), np.array(lines_pitch), W, H)
    assert h is not None and landmark_error(h, 0.0, DEFAULT_PITCH, VIEW) < 1e-3
    # One point and one line are not enough.
    assert dlt(image[:1], pitch[:1], np.array(lines_image[:1]), np.array(lines_pitch[:1]), W, H) is None


def _visible_ends(h: np.ndarray, class_id: str) -> list:
    img, _ = project(h, primitives()[class_id].samples(0.1))
    inside = (img[:, 0] >= 0) & (img[:, 0] <= W) & (img[:, 1] >= 0) & (img[:, 1] <= H)
    return [tuple(img[inside][0]), tuple(img[inside][-1])]


def test_circle_hypothesis_calibrates_a_midfield_view():
    ev = synthetic_evidence(MIDFIELD, classes={"centre_circle"})
    det = synthetic_detection(MIDFIELD, lines={c: _visible_ends(MIDFIELD, c) for c in ("halfway_line", "touchline_top")})
    # Too few landmarks for a point fit.
    assert len(det.keypoints) < 4
    h = circle_hypothesis(det, ev, {})
    assert h is not None and landmark_error(h, 0.0, DEFAULT_PITCH, MIDFIELD) < 0.5


def test_refit_lines_finds_each_named_line_among_stray_points():
    ev = synthetic_evidence(VIEW, classes={"penalty_area_left_front"}, noise=0.2)
    rng = np.random.default_rng(4)
    c = LINE_IDS.index("penalty_area_left_front")
    stray = np.zeros((40, len(LINE_IDS)), np.float32)
    stray[:, c] = 0.9
    ev = Evidence(np.vstack([ev.points, rng.uniform((0, 0), (W, H), (40, 2))]),
                  np.vstack([ev.normals, np.tile([0.0, 1.0], (40, 1))]), np.vstack([ev.probs, stray]),
                  np.ones(len(ev) + 40, np.int64))
    line = refit_lines(ev, W)["penalty_area_left_front"]
    p = primitives()["penalty_area_left_front"]
    true_line = np.linalg.inv(VIEW).T @ np.cross([*p.a, 1.0], [*p.b, 1.0])
    for end in (line.centre + line.lo * line.direction, line.centre + line.hi * line.direction):
        assert abs(true_line @ [*end, 1.0]) / np.hypot(*true_line[:2]) < 0.3
    assert isinstance(line, ImageLine) and line.count >= 0.9 * (len(ev) - 40)


# --- self-checks and rating ---------------------------------------------------


def test_camera_check_recovers_a_real_camera():
    h = camera_homography(2200.0, (52.5, 105.0, 16.0), (20.0, 34.0))
    cam = camera_check(h, W, H)
    assert cam is not None
    assert abs(cam.focal_px - 2200.0) < 1e-3 and cam.axis_angle_error_deg < 1e-4 and cam.axis_scale_error < 1e-6
    assert np.allclose(cam.position_m, (52.5, 105.0, 16.0), atol=1e-4)


def _assessment(**changes) -> Assessment:
    base = dict(support=800, markings=("a", "b", "c", "d", "e", "f"), residual_rms_px=0.5, uncertainty_p90_px=0.6,
                uncertainty_max_px=1.2, keypoints_checked=8, keypoints_agreeing=8, keypoints_contradicting=0,
                lines_checked=6, lines_agreeing=6, camera=CameraEstimate(2000.0, 1.0, 0.01, (52.0, 100.0, 15.0)),
                lens_k=0.03)
    return Assessment(**{**base, **changes})


@pytest.mark.parametrize("changes, width, level", [
    ({}, 960, "high"),
    ({"uncertainty_p90_px": 2.0}, 960, "medium"),
    ({"uncertainty_p90_px": 2.5}, 1920, "high"),  # pixel thresholds scale with the frame
    ({"uncertainty_p90_px": float("inf")}, 960, "low"),
    ({"markings": ("a", "b", "c")}, 960, "medium"),
    ({"markings": ("a", "b")}, 960, "low"),
    ({"keypoints_agreeing": 6}, 960, "medium"),
    ({"keypoints_contradicting": 1}, 960, "medium"),
    ({"keypoints_contradicting": 2}, 960, "low"),
    ({"lines_agreeing": 3}, 960, "low"),
    ({"lens_k": 0.2}, 960, "low"),
    ({"camera": None}, 960, "low"),
    ({"camera": CameraEstimate(2000.0, 1.0, 0.0, (52.0, 100.0, -5.0))}, 960, "low"),
    ({"camera": CameraEstimate(2000.0, 15.0, 0.0, (52.0, 100.0, 15.0))}, 960, "medium"),
])
def test_rating_follows_the_checks(changes, width, level):
    confidence, reasons = rate(_assessment(**changes), width, ConfidenceRules())
    assert confidence == level
    assert (reasons == []) == (level == "high")


# --- pipeline and public result -----------------------------------------------


def test_fit_frame_rates_a_clean_synthetic_frame_high():
    k = 0.02
    ev = synthetic_evidence(VIEW, k, noise=0.2)
    det = synthetic_detection(VIEW, k)
    ff = fit_frame(det, ev)
    cal = describe(ff, det)
    assert cal.status == "ok" and cal.confidence == "high", cal.warnings
    assert abs(cal.lens_k - k) < 0.005
    truth = {lm.id: (lm.x, lm.z) for lm in landmark_map().values()}
    for lm in cal.projected_landmarks:
        expected = distort(project(VIEW, np.array([truth[lm.landmark_id]]))[0], k, W, H)[0]
        assert np.hypot(lm.u - expected[0], lm.v - expected[1]) < 0.3
    assert {m.class_id for m in cal.markings} >= {"goal_line_left", "penalty_area_left_front", "touchline_top"}


#: The box's lines and arc only, no landmarks: too little for the frame's
#: own starts (as on an incident frame that shows little of the pitch).
SPARSE = {"penalty_area_left_front", "penalty_area_left_top", "goal_area_left_front", "penalty_arc_left"}


def _sparse_frame(classes: set[str] = SPARSE) -> PreparedFrame:
    ev = synthetic_evidence(VIEW, classes=classes, noise=0.3)
    det = synthetic_detection(VIEW).model_copy(update={"keypoints": []})
    return PreparedFrame(det, ev, None, {})


def test_a_track_start_calibrates_a_view_too_sparse_for_its_own_starts():
    frame = _sparse_frame()
    assert fit_frame(frame.detection, frame.evidence) is None
    start = nudged(VIEW, du=12, dv=-6, angle_deg=0.8)  # the track, about 17 px off
    assert landmark_error(start, 0.0, DEFAULT_PITCH, VIEW) > 15
    cal = fit_prepared(frame, camera=False, track_start=start)
    assert cal.status == "ok" and cal.hypothesis == "track"
    h = np.array(cal.homography_pitch_to_image)
    assert landmark_error(h, cal.lens_k, cal.dimensions, VIEW) < 3
    assert moved_px(start, h, W, H, DEFAULT_PITCH, cal.dimensions) < TRACK_MAX_MOVE_PX


def test_a_track_start_that_runs_away_is_dropped():
    # The 18-yard line and the arc alone leave the fit free to wander off
    # from the track's start, far beyond any error of the track itself.
    frame = _sparse_frame({"penalty_area_left_front", "penalty_arc_left"})
    start = nudged(VIEW, du=6, dv=-3, angle_deg=0.6)
    loose = fit_prepared(frame, camera=False, track_start=start, track_max_move_px=None)
    assert loose.hypothesis == "track"
    h = np.array(loose.homography_pitch_to_image)
    assert landmark_error(start, 0.0, DEFAULT_PITCH, VIEW) < 10
    assert landmark_error(h, loose.lens_k, loose.dimensions, VIEW) > 50
    assert moved_px(start, h, W, H, DEFAULT_PITCH, loose.dimensions) > TRACK_MAX_MOVE_PX
    # With the limit, the frame falls back on its own starts (none here).
    guarded = fit_prepared(frame, camera=False, track_start=start)
    assert guarded.status == "failed"


def test_a_wrong_track_start_loses_to_a_frame_that_shows_enough():
    k = 0.02
    frame = PreparedFrame(synthetic_detection(VIEW, k), synthetic_evidence(VIEW, k, noise=0.2), None, {})
    own = fit_prepared(frame, camera=False)
    cal = fit_prepared(frame, camera=False, track_start=nudged(VIEW, du=30, dv=30, angle_deg=2.0))
    assert cal.hypothesis != "track"
    assert cal.homography_pitch_to_image == own.homography_pitch_to_image


def test_moved_px_measures_how_far_a_fit_moved_the_pitch():
    assert moved_px(VIEW, VIEW, W, H) == pytest.approx(0.0, abs=1e-6)
    assert moved_px(VIEW, nudged(VIEW, du=10, dv=0, angle_deg=0.0), W, H) == pytest.approx(10.0, abs=1e-6)
    # The same camera with a fitted, larger pitch has not moved.
    bigger = PitchDimensions(length=110.0, width=70.0)
    rescaled = VIEW @ np.diag([DEFAULT_PITCH.length / bigger.length, DEFAULT_PITCH.width / bigger.width, 1.0])
    assert moved_px(VIEW, rescaled, W, H, DEFAULT_PITCH, bigger) == pytest.approx(0.0, abs=1e-6)


def test_describe_without_a_fit_reports_failure():
    det = synthetic_detection(VIEW)
    cal = describe(None, det)
    assert cal.status == "failed" and cal.confidence is None and cal.warnings


def test_pitch_and_image_mappings_invert_each_other():
    det = synthetic_detection(VIEW, 0.04)
    ev = synthetic_evidence(VIEW, 0.04)
    cal = describe(fit_frame(det, ev), det)
    pitch = np.array([[5.0, 20.0], [16.5, 13.84], [20.0, 40.0]])
    back = image_to_pitch(cal, pitch_to_image(cal, pitch))
    assert np.abs(back - pitch).max() < 1e-6
    # A low camera has the horizon in frame; above it there is no pitch.
    low = camera_homography(1000.0, (52.5, 100.0, 5.0), (52.5, 0.0))  # horizon at v = 220
    flat = cal.model_copy(update={"homography_pitch_to_image": low.tolist(),
                                  "homography_image_to_pitch": np.linalg.inv(low).tolist(), "lens_k": 0.0})
    below, above = image_to_pitch(flat, np.array([[W / 2, 400.0], [W / 2, 100.0]]))
    assert np.isfinite(below).all() and np.isnan(above).all()


def test_projected_template_follows_the_lens():
    k = 0.05
    markings_drawn, visible = project_template(VIEW, k, W, H, DEFAULT_PITCH)
    goal_line = next(m for m in markings_drawn if m.marking_id == "goal_line_left")
    pts = np.array(goal_line.polylines[0])
    straight = undistort(pts, k, W, H)
    # Undistorted, the drawn goal line is straight (within rounding).
    centre = straight.mean(axis=0)
    _, s, _ = np.linalg.svd(straight - centre)
    assert s[1] / s[0] < 1e-4
    assert {lm.landmark_id for lm in visible} >= {"left_penalty_area_corner_top", "left_goal_area_corner_top"}


# --- evaluation helpers -------------------------------------------------------


def _annotations(h: np.ndarray, k: float = 0.0) -> SemanticLabels:
    """Annotated polylines as SoccerNet draws them: straight lines by their
    visible ends, curves by every few points."""
    lines = {}
    for class_id, prim in primitives().items():
        img, front = project(h, prim.samples(0.1))
        img = distort(img, k, W, H)
        inside = front & (img[:, 0] >= 0) & (img[:, 0] <= W) & (img[:, 1] >= 0) & (img[:, 1] <= H)
        if inside.sum() < 2:
            continue
        run = img[inside]
        lines[class_id] = run[[0, -1]] if prim.kind == "line" else run[::10]
    template = landmark_map()
    keypoints = {}
    for kp in KEYPOINT_IDS:
        p = distort(project(h, np.array([[template[kp].x, template[kp].z]]))[0], k, W, H)[0]
        if 0 <= p[0] <= W and 0 <= p[1] <= H:
            keypoints[kp] = p
    return SemanticLabels(W, H, lines, keypoints)


def test_calibration_score_handles_lens_and_end_for_end_symmetry():
    k = 0.05
    truth = _annotations(VIEW, k)
    with_lens = CalibrationScore()
    with_lens.add(VIEW, truth, distortion=lambda p: distort(p, k, W, H))
    assert with_lens.perfect_frames[5.0] == 1
    without = CalibrationScore()
    without.add(VIEW, truth)
    assert without.correct_lines[5.0] < without.lines
    turned = rotated_half_turn(VIEW)
    strict, symmetric = CalibrationScore(), CalibrationScore(symmetric=True)
    for score in (strict, symmetric):
        score.add(turned, _annotations(VIEW))
    assert strict.correct_lines[5.0] == 0 and symmetric.perfect_frames[5.0] == 1
    merged = CalibrationScore()
    merged.merge(with_lens)
    merged.merge(without)
    assert merged.frames == 2 and merged.correct_lines[5.0] == with_lens.correct_lines[5.0] + without.correct_lines[5.0]


def test_annotation_fit_reproduces_the_annotated_frame():
    k = 0.03
    truth = _annotations(VIEW, k)
    ref = annotation_fit(truth, W, H)
    assert ref is not None and ref.share == 1.0
    score = CalibrationScore()
    score.add(ref.homography, truth, ref.dimensions, distortion=ref.distortion(W, H))
    assert score.perfect_frames[5.0] == 1 and max(score.frame_worst_px) < 1.0


# --- user corrections ---------------------------------------------------------


def _clicks(ids: list[str], h: np.ndarray = VIEW, dims: PitchDimensions = DEFAULT_PITCH,
            offset: tuple[float, float] = (0.0, 0.0)) -> Corrections:
    """The user clicking each landmark where the true camera shows it."""
    template = landmark_map(dims)
    img, _ = project(h, np.array([(template[i].x, template[i].z) for i in ids]))
    return Corrections.of((i, u + offset[0], v + offset[1]) for i, (u, v) in zip(ids, img))


def _drawn(spans: dict[str, tuple[float, float]], h: np.ndarray = VIEW, dims: PitchDimensions = DEFAULT_PITCH,
           points: Corrections | None = None, offset: tuple[float, float] = (0.0, 0.0)) -> Corrections:
    """The user drawing over each straight line where the true camera shows
    it, between the given fractions of its length (with ``points`` clicked
    too)."""
    lines = straight_line_map(dims)
    drawn = []
    for line_id, (t1, t2) in spans.items():
        a, b = np.array(lines[line_id].a), np.array(lines[line_id].b)
        img, front = project(h, np.array([a + t1 * (b - a), a + t2 * (b - a)]))
        assert front.all() and np.all((img >= 0) & (img <= [W, H])), line_id
        (u1, v1), (u2, v2) = img + offset
        drawn.append((line_id, u1, v1, u2, v2))
    clicked = points or Corrections()
    return Corrections.of(zip(clicked.landmark_ids, *clicked.image.T), drawn)


def test_cauchy_residuals_give_the_solvers_cauchy_cost():
    r = np.array([-30.0, -2.0, -0.1, 0.0, 1e-8, 0.5, 4.0])
    f = 2.0
    assert np.allclose(0.5 * cauchy(r, f) ** 2, 0.5 * f**2 * np.log1p((r / f) ** 2))
    assert np.allclose(cauchy(r[2:5], f), r[2:5], atol=1e-3) and np.all(np.sign(cauchy(r, f)) == np.sign(r))


def test_corrections_reject_a_landmark_given_twice():
    with pytest.raises(ValueError):
        Corrections.of([("centre_spot", 1, 2), ("centre_spot", 3, 4)])
    with pytest.raises(ValueError):
        Corrections.of([], [("halfway_line", 1, 2, 3, 4), ("halfway_line", 5, 6, 7, 8)])


def test_a_drawn_line_fixes_what_the_painted_lines_cannot_show():
    # As with the click above: the top touchline is not detected, so the fit
    # keeps a 68 m width on a 65 m pitch. Drawing over the stretch of the
    # touchline in view (its corner need not be) fixes it.
    dims = PitchDimensions(width=65.0)
    present = {"goal_line_left", "goal_area_left_top", "goal_area_left_front", "goal_area_left_bottom",
               "penalty_area_left_top", "penalty_area_left_front", "penalty_area_left_bottom", "penalty_arc_left"}
    ev = synthetic_evidence(VIEW, dims=dims, classes=present)
    det = synthetic_detection(VIEW, dims=dims)
    det = det.model_copy(update={"keypoints": [k for k in det.keypoints if k.landmark_id != "corner_top_left"]})
    drawn = _drawn({"touchline_top": (0.05, 0.25)}, dims=dims)
    after = describe(fit_frame(det, ev, corrections=drawn), det, corrections=drawn)
    h = np.array(after.homography_pitch_to_image)
    assert landmark_error(h, after.lens_k, after.dimensions, VIEW, dims_true=dims) < 0.5
    assert abs(after.dimensions.width - 65.0) < 0.3
    (residual,) = after.line_corrections
    assert residual.line_id == "touchline_top" and residual.image_error_px < 0.5 and residual.followed
    assert after.corrections == []


def test_drawn_lines_replace_a_fit_the_network_got_wrong():
    # As with four clicks: four drawn lines (no corner clicked; two across
    # the pitch, two along it) start a fit through them that the painted
    # lines then refine.
    bad = synthetic_detection(nudged(VIEW, 70.0, 40.0, 4.0))
    ev = synthetic_evidence(VIEW)
    drawn = _drawn({"goal_line_left": (0.3, 0.55), "penalty_area_left_front": (0.1, 0.9),
                    "penalty_area_left_top": (0.2, 0.8), "goal_area_left_top": (0.1, 0.9)})
    assert corrections_hypothesis(drawn) is not None
    fixed = describe(fit_frame(bad, ev, corrections=drawn), bad, corrections=drawn)
    assert landmark_error(np.array(fixed.homography_pitch_to_image), fixed.lens_k, fixed.dimensions, VIEW) < 0.5


def test_a_line_against_clear_painted_lines_is_reported_not_followed():
    det, ev = synthetic_detection(VIEW), synthetic_evidence(VIEW)
    span = {"penalty_area_left_front": (0.2, 0.8)}
    for offset, level in ((8.0, "medium"), (25.0, "low")):
        # Moved down: the edge runs diagonally, so about 0.8 of it is across the line.
        drawn = _drawn(span, offset=(0.0, offset))
        cal = describe(fit_frame(det, ev, corrections=drawn), det, corrections=drawn)
        h = np.array(cal.homography_pitch_to_image)
        assert landmark_error(h, cal.lens_k, cal.dimensions, VIEW) < offset / 3
        assert cal.line_corrections[0].image_error_px > offset / 2 and not cal.line_corrections[0].followed
        assert cal.confidence == level
        assert "misses your line for the left penalty area front edge" in cal.warnings[-1]
    cal = describe(fit_frame(det, ev, corrections=_drawn(span)), det, corrections=_drawn(span))
    assert cal.confidence == "high" and not cal.warnings and cal.line_corrections[0].image_error_px < 0.1


def test_one_click_fixes_what_the_painted_lines_cannot_show():
    # The pitch is 65 m wide but the top touchline is not detected, so
    # nothing in the frame shows the width: the fit keeps 68 m and puts the
    # touchline corner about 10 px off. Clicking that corner fixes it.
    dims = PitchDimensions(width=65.0)
    present = {"goal_line_left", "goal_area_left_top", "goal_area_left_front", "goal_area_left_bottom",
               "penalty_area_left_top", "penalty_area_left_front", "penalty_area_left_bottom", "penalty_arc_left"}
    ev = synthetic_evidence(VIEW, dims=dims, classes=present)
    det = synthetic_detection(VIEW, dims=dims)
    det = det.model_copy(update={"keypoints": [k for k in det.keypoints if k.landmark_id != "corner_top_left"]})
    before = describe(fit_frame(det, ev), det)
    h = np.array(before.homography_pitch_to_image)
    assert landmark_error(h, before.lens_k, before.dimensions, VIEW, dims_true=dims) > 5
    clicks = _clicks(["corner_top_left"], dims=dims)
    after = describe(fit_frame(det, ev, corrections=clicks), det, corrections=clicks)
    h = np.array(after.homography_pitch_to_image)
    assert landmark_error(h, after.lens_k, after.dimensions, VIEW, dims_true=dims) < 0.5
    assert abs(after.dimensions.width - 65.0) < 0.3
    (residual,) = after.corrections
    assert residual.landmark_id == "corner_top_left" and residual.image_error_px < 0.5


def test_clicks_replace_a_fit_the_network_got_wrong():
    # Every network landmark is 70 px off, so the automatic fit is wrong;
    # four clicks start a fit through them that the painted lines then refine.
    bad = synthetic_detection(nudged(VIEW, 70.0, 40.0, 4.0))
    ev = synthetic_evidence(VIEW)
    wrong = describe(fit_frame(bad, ev), bad)
    assert wrong.status == "failed" or landmark_error(
        np.array(wrong.homography_pitch_to_image), wrong.lens_k, wrong.dimensions, VIEW) > 20
    clicks = _clicks(["left_penalty_area_corner_top", "left_penalty_area_corner_bottom",
                      "left_goal_area_corner_top", "left_penalty_spot"])
    fixed = describe(fit_frame(bad, ev, corrections=clicks), bad, corrections=clicks)
    assert landmark_error(np.array(fixed.homography_pitch_to_image), fixed.lens_k, fixed.dimensions, VIEW) < 0.5
    # The network still disagrees, and the rating says so.
    assert fixed.confidence == "low"


def test_a_click_against_clear_painted_lines_is_reported_not_followed():
    det, ev = synthetic_detection(VIEW), synthetic_evidence(VIEW)
    corner = ["left_penalty_area_corner_top"]
    for offset, level in ((8.0, "medium"), (25.0, "low")):
        clicks = _clicks(corner, offset=(offset, 0.0))
        cal = describe(fit_frame(det, ev, corrections=clicks), det, corrections=clicks)
        h = np.array(cal.homography_pitch_to_image)
        assert landmark_error(h, cal.lens_k, cal.dimensions, VIEW) < offset / 3
        assert cal.corrections[0].image_error_px > offset / 2 and not cal.corrections[0].followed
        assert cal.confidence == level
        assert "misses your point for the left penalty area corner (top)" in cal.warnings[-1]
    exact = _clicks(corner)
    cal = describe(fit_frame(det, ev, corrections=exact), det, corrections=exact)
    assert cal.confidence == "high" and not cal.warnings and cal.corrections[0].image_error_px < 0.1


def test_corrections_hypothesis_needs_four_clicks_in_general_position():
    four = ["left_penalty_area_corner_top", "left_penalty_area_corner_bottom", "left_goal_area_corner_top",
            "left_penalty_spot"]
    h = corrections_hypothesis(_clicks(four))
    assert h is not None and landmark_error(h, 0.0, DEFAULT_PITCH, VIEW) < 1e-3
    assert corrections_hypothesis(_clicks(four[:3])) is None
    # All on the goal line: no homography.
    line = ["left_penalty_area_goal_line_top", "left_goal_area_goal_line_top", "left_goal_post_top",
            "left_goal_post_bottom"]
    assert corrections_hypothesis(_clicks(line)) is None


def test_corrections_hypothesis_counts_drawn_lines_like_clicks():
    lines = {"goal_line_left": (0.3, 0.55), "penalty_area_left_front": (0.1, 0.9),
             "penalty_area_left_top": (0.2, 0.8)}
    h = corrections_hypothesis(_drawn(lines, points=_clicks(["left_penalty_spot"])))
    assert h is not None and landmark_error(h, 0.0, DEFAULT_PITCH, VIEW) < 1e-3
    h = corrections_hypothesis(_drawn({**lines, "goal_area_left_top": (0.1, 0.9)}))
    assert h is not None and landmark_error(h, 0.0, DEFAULT_PITCH, VIEW) < 1e-3
    assert corrections_hypothesis(_drawn(lines)) is None
    # Three lines across the pitch meet at one point (at infinity): not enough.
    assert corrections_hypothesis(_drawn({**lines, "goal_area_left_front": (0.1, 0.9)})) is None


def test_mapping_helpers_work_from_stored_values():
    pitch = np.array([[5.0, 20.0], [16.5, 13.84]])
    image = map_pitch_to_image(VIEW.tolist(), 0.03, W, H, pitch)
    assert np.allclose(image, distort(project(VIEW, pitch)[0], 0.03, W, H))
    assert np.allclose(map_image_to_pitch(VIEW, 0.03, W, H, image), pitch)


# --- end to end from an image -------------------------------------------------


def _synthetic_image(h: np.ndarray) -> np.ndarray:
    image = np.full((H, W, 3), (60, 140, 70), np.uint8)
    for prim in primitives().values():
        img, front = project(h, prim.samples(0.1))
        pts = np.round(img[front] * 16).astype(np.int32).reshape(-1, 1, 2)
        cv2.polylines(image, [pts], False, (235, 240, 235), 3, cv2.LINE_AA, shift=4)
    return image


@pytest.fixture
def tiny_checkpoint(tmp_path: Path) -> Path:
    config = {"backbone": "resnet18", "input_width": 128, "stride": 2, "context_layers": 1, "line_sigma": 1.0,
              "point_sigma": 1.5}
    path = tmp_path / "tiny.pt"
    save_checkpoint(path, build_network(config), config)
    return path


def test_calibrator_runs_from_an_image(tiny_checkpoint):
    calibrator = HybridCalibrator(tiny_checkpoint, device="cpu")
    cal = calibrator.calibrate(_synthetic_image(VIEW))
    # An untrained network names nothing reliably; the pipeline must still
    # return a well-formed result. The geometric matcher names the lines
    # instead, so the synthetic frame is calibrated anyway, with a camera.
    assert cal.status in ("ok", "failed") and cal.image_width == W
    expected = {"network", "classical", "fusion", "fit"} | ({"camera"} if cal.status == "ok" else set())
    assert set(cal.timings_ms) == expected
    if cal.status == "ok":
        assert cal.camera is not None and cal.camera.status in ("ok", "failed")
        assert cal.names_from in ("network", "geometry")
    json.loads(cal.model_dump_json())
    # Preparing once and refitting gives the same answer as calibrating.
    frame = calibrator.prepare(_synthetic_image(VIEW))
    again = fit_prepared(frame)
    assert again.model_copy(update={"timings_ms": {}}) == cal.model_copy(update={"timings_ms": {}})
    clicks = _clicks(["left_penalty_area_corner_top"])
    corrected = calibrator.calibrate(_synthetic_image(VIEW), corrections=clicks)
    assert corrected.status == "failed" or tuple(c.landmark_id for c in corrected.corrections) == clicks.landmark_ids


def test_command_line_writes_overlay_and_json(tiny_checkpoint, tmp_path):
    from backend.vision.calibration.hybrid_calibration.__main__ import main

    image = tmp_path / "frame.png"
    cv2.imwrite(str(image), _synthetic_image(VIEW))
    out = tmp_path / "out"
    assert main([str(image), "--checkpoint", str(tiny_checkpoint), "--out", str(out), "--json",
                 "--device", "cpu"]) == 0
    assert (out / "frame.hybrid.png").is_file()
    assert json.loads((out / "frame.hybrid.json").read_text(encoding="utf-8"))["method"] == "hybrid"


def test_benchmark_runs_on_a_tiny_dataset(tiny_checkpoint, tmp_path):
    from backend.vision.calibration.semantic_markings.detector import SemanticMarkingDetector
    from backend.vision.evaluation.hybrid_benchmark import run_hybrid_benchmark
    from backend.vision.evaluation.soccernet_calibration import SoccerNetCalibrationSet

    info = {}
    for i, h in enumerate((VIEW, nudged(VIEW))):
        name = f"{i:05d}.jpg"
        cv2.imwrite(str(tmp_path / name), _synthetic_image(h))
        labels = _annotations(h)
        data = {LINE_BY_ID[c].soccernet: [{"x": float(u) / W, "y": float(v) / H} for u, v in pts]
                for c, pts in labels.lines.items()}
        (tmp_path / name).with_suffix(".json").write_text(json.dumps(data), encoding="utf-8")
        info[name] = {"league": "synthetic", "season": "2020", "match": " a"}
    (tmp_path / "match_info.json").write_text(json.dumps(info), encoding="utf-8")
    dataset = SoccerNetCalibrationSet(tmp_path)
    detector = SemanticMarkingDetector(tiny_checkpoint, device="cpu")
    result = run_hybrid_benchmark(dataset, detector, "test", names=dataset.names(), workers=1)
    report = result.to_dict()
    assert report["frame_count"] == 2 and len(report["frames"]) == 2
    # The ceiling fits the annotations themselves, whatever the network does.
    assert report["calibration"]["ceiling"]["strict"]["completeness"] == 1.0
    assert set(report["by_confidence"]) == {"high", "medium", "low"}

"""Reprojection validation: the world scene drawn back through the recording
camera and compared with the frame's 2D landmarks, box, mask and hand
labels; the disagreement split into placement, size and pose."""

from __future__ import annotations

import json
from datetime import datetime, timezone

import numpy as np
import pytest

from backend.vision.calibration.camera_model.camera import look_at
from backend.vision.pose.landmarks import INDEX, LANDMARKS
from backend.vision.world.models import BALL_RADIUS_M, GroundProjection, RootAlignment, WorldBody, WorldJoint, WorldObject
from backend.vision.world.reprojection import (
    AGREE_FRACTION,
    FAR_FRACTION,
    MIN_CONFIDENCE,
    FitScores,
    Observed,
    ball_reprojection,
    body_reprojection,
    decompose,
    ground_reprojection,
    status_of,
)

W, H = 1280, 720
#: A standing body's joints about its feet (x along the pitch, y up, z across): metres.
STANDING = {
    "head_top": (0.0, 1.80, 0.0), "nose": (0.0, 1.65, -0.10), "left_eye": (0.04, 1.69, -0.08),
    "right_eye": (-0.04, 1.69, -0.08), "left_ear": (0.08, 1.66, 0.0), "right_ear": (-0.08, 1.66, 0.0),
    "neck": (0.0, 1.50, 0.0), "left_shoulder": (0.20, 1.45, 0.0), "right_shoulder": (-0.20, 1.45, 0.0),
    "left_elbow": (0.25, 1.15, 0.0), "right_elbow": (-0.25, 1.15, 0.0), "left_wrist": (0.27, 0.88, 0.0),
    "right_wrist": (-0.27, 0.88, 0.0), "pelvis": (0.0, 0.95, 0.0), "left_hip": (0.10, 0.93, 0.0),
    "right_hip": (-0.10, 0.93, 0.0), "left_knee": (0.11, 0.50, 0.0), "right_knee": (-0.11, 0.50, 0.0),
    "left_ankle": (0.12, 0.08, 0.0), "right_ankle": (-0.12, 0.08, 0.0), "left_heel": (0.12, 0.02, 0.05),
    "right_heel": (-0.12, 0.02, 0.05), "left_big_toe": (0.13, 0.02, -0.18), "right_big_toe": (-0.13, 0.02, -0.18),
    "left_small_toe": (0.16, 0.02, -0.15), "right_small_toe": (-0.16, 0.02, -0.15),
}
FEET = (40.0, 30.0)


def _camera():
    return look_at([52.5, 20.0, 103.0], [40.0, 0.0, 30.0], 1800.0, W, H, roll_deg=1.0, lens_k=0.03)


def _joints(feet=FEET, shift=(0.0, 0.0, 0.0)) -> np.ndarray:
    base = np.array([feet[0], 0.0, feet[1]]) + np.asarray(shift, np.float64)
    return np.array([base + STANDING[n] for n in LANDMARKS])


def _person(joints: np.ndarray, key: str = "det_000", offset=(0.0, 0.0, 0.0)) -> WorldObject:
    root = tuple(float(v) for v in joints[INDEX["pelvis"]])
    return WorldObject(
        key=key, kind="person", image=None, source_frame="camera", method="body",
        alignment=RootAlignment(root="feet", before_m=root, target_pitch_m=FEET, offset_m=0.0, mode="kept"),
        position_m=root, pitch_m=FEET, height_m=0.0,
        body=WorldBody(approach="appearance", mesh=key, source_frame="camera", to_world=None,
                       scene_offset_m=offset, stature_m=1.8),
        pose=[WorldJoint(name=n, position_m=tuple(float(v) for v in p), level="high") for n, p in zip(LANDMARKS, joints)])


def _observed(camera, joints: np.ndarray, confidence: float = 0.9, noise_px: float = 0.0, seed: int = 0):
    """The 2D landmarks a perfect 2D model would give of ``joints``, and a box round them."""
    px = camera.project(joints)[0]
    if noise_px:
        px = px + np.random.default_rng(seed).normal(0.0, noise_px, px.shape)
    landmarks = np.column_stack([px, np.full(len(px), confidence)])
    box = (*(px.min(axis=0) - 2), *(px.max(axis=0) + 2))
    return Observed(box=tuple(float(v) for v in box), landmarks=landmarks)


# --- the parts ------------------------------------------------------------------------


def test_status_thresholds():
    assert status_of(AGREE_FRACTION) == "agrees"
    assert status_of(AGREE_FRACTION + 1e-6) == "off"
    assert status_of(FAR_FRACTION) == "off"
    assert status_of(FAR_FRACTION + 1e-6) == "far"


def test_decompose_splits_shift_size_and_pose():
    rng = np.random.default_rng(1)
    observed = rng.uniform(0, 100, (12, 2))
    centre = observed.mean(axis=0)
    # Shifted 10 px right, 20% larger about the centre: nothing else.
    predicted = centre + 1.2 * (observed - centre) + [10.0, 0.0]
    fit = decompose(predicted, observed, 100.0)
    assert fit.offset_px == pytest.approx((10.0, 0.0), abs=1e-6) and fit.offset_fraction == pytest.approx(0.1)
    assert fit.scale == pytest.approx(1.2, abs=1e-4) and fit.residual_px == pytest.approx(0.0, abs=1e-6)
    # Too few points.
    assert decompose(predicted[:2], observed[:2], 100.0) is None


# --- a body ---------------------------------------------------------------------------


def test_a_body_that_draws_the_player_is_consistent():
    camera = _camera()
    joints = _joints()
    seen = _observed(camera, joints, noise_px=0.5)
    r = body_reprojection(_person(joints), camera, seen)
    assert r.source == "body" and r.verdict == "consistent" and r.count == len(LANDMARKS)
    assert r.median_px < 1.5 and r.far_share == 0.0
    assert r.fit.scale == pytest.approx(1.0, abs=0.02) and r.fit.offset_fraction < 0.01
    assert r.box.source == "joints" and abs(r.box.top_px) < 4 and abs(r.box.bottom_px) < 4
    # Every region the request names is reported.
    assert {"head", "shoulders", "hips", "knees", "ankles", "feet"} <= {g.group for g in r.groups}
    head = next(p for p in r.points if p.name == "head_top")
    assert head.predicted_px is not None and head.observed_px is not None and head.level == "high"


def test_a_misplaced_body_is_inconsistent_and_said_to_be_misplaced():
    """The body moved 0.6 m along the pitch (as an alignment might): the
    whole figure shifts, its pose and size do not."""
    camera = _camera()
    seen = _observed(camera, _joints())
    moved = _joints(shift=(0.6, 0.0, 0.0))
    r = body_reprojection(_person(moved, offset=(0.6, 0.0, 0.0)), camera, seen,
                          fit=FitScores(median_px=0.4))
    assert r.verdict == "inconsistent" and r.median_fraction > FAR_FRACTION
    assert r.fit.offset_fraction > FAR_FRACTION and r.fit.residual_fraction < 0.01
    assert r.fit.scale == pytest.approx(1.0, abs=0.03)
    assert r.scene_shift_m == pytest.approx(0.6)
    text = " ".join(r.reasons)
    assert "shifted" in text and "placement made it worse" in text
    # A shift explains every region: they are not listed one by one.
    assert "Knees:" not in text


def test_a_body_at_the_wrong_depth_is_drawn_at_the_wrong_size():
    """The same figure pushed 25% further along the camera's rays and grown
    25% projects almost the same; one at the right place but 25% smaller
    does not, and the size says so."""
    camera = _camera()
    joints = _joints()
    seen = _observed(camera, joints)
    feet = joints[INDEX["left_heel"]]
    small = feet + 0.75 * (joints - feet)
    r = body_reprojection(_person(small), camera, seen)
    assert r.fit.scale == pytest.approx(0.75, abs=0.03) and r.verdict != "consistent"
    assert any("smaller" in s for s in r.reasons)
    # Along the rays: the reprojection cannot tell (the request's caveat).
    c = camera.centre
    deeper = c + 1.25 * (joints - c)
    assert body_reprojection(_person(deeper), camera, seen).verdict == "consistent"


def test_weak_and_missing_landmarks_are_not_compared():
    camera = _camera()
    joints = _joints()
    seen = _observed(camera, joints)
    lm = seen.landmarks.copy()
    lm[:, 2] = MIN_CONFIDENCE / 2
    lm[INDEX["nose"]] = (np.nan, np.nan, 0.0)
    lm[[INDEX["left_knee"], INDEX["right_knee"], INDEX["pelvis"]], 2] = 0.9
    r = body_reprojection(_person(joints), camera, Observed(box=seen.box, landmarks=lm))
    status = {p.name: p.status for p in r.points}
    assert status["nose"] == "unobserved" and status["head_top"] == "weak" and status["left_knee"] == "agrees"
    assert r.count == 3 and r.verdict == "unchecked" and r.median_px is not None


def test_landmarks_swapped_left_and_right_are_reported_not_hidden():
    camera = _camera()
    joints = _joints()
    seen = _observed(camera, joints)
    lm = seen.landmarks.copy()
    for name in LANDMARKS:
        if name.startswith("left_"):
            a, b = INDEX[name], INDEX["right_" + name[5:]]
            lm[[a, b]] = lm[[b, a]]
    r = body_reprojection(_person(joints), camera, Observed(box=seen.box, landmarks=lm))
    assert r.swapped_median_px is not None and r.swapped_median_px < 0.5
    assert r.median_px > r.swapped_median_px and any("left and right exchanged" in s for s in r.reasons)


def test_hand_labels_are_compared_with_the_body_and_the_landmarks():
    camera = _camera()
    joints = _joints()
    seen = _observed(camera, joints, noise_px=1.0)
    labels = np.full((len(LANDMARKS), 3), np.nan)
    truth = camera.project(joints)[0]
    for n in ("head_top", "left_knee", "right_ankle", "neck"):
        labels[INDEX[n]] = (*(truth[INDEX[n]] + [3.0, 0.0]), 1.0)
    r = body_reprojection(_person(joints), camera, Observed(box=seen.box, landmarks=seen.landmarks,
                                                            labels=("p007", labels)))
    assert r.labels.task_id == "p007" and r.labels.count == 4
    assert r.labels.median_px == pytest.approx(3.0, abs=0.01)
    assert r.labels.landmarks_count == 4 and r.labels.landmarks_median_px is not None


def test_the_mesh_against_box_and_mask():
    """A box-shaped 'mesh' round the joints: its extent against the box (cut
    to the frame) and its silhouette against a mask drawn from it."""
    camera = _camera()
    joints = _joints()
    lo, hi = joints.min(axis=0), joints.max(axis=0)
    corners = np.array([[x, y, z] for x in (lo[0], hi[0]) for y in (lo[1], hi[1]) for z in (lo[2], hi[2])])
    faces = np.array([[0, 1, 3], [0, 3, 2], [4, 6, 7], [4, 7, 5], [0, 4, 5], [0, 5, 1],
                      [2, 3, 7], [2, 7, 6], [0, 2, 6], [0, 6, 4], [1, 5, 7], [1, 7, 3]])
    px = camera.project(corners)[0]
    import cv2

    mask = np.zeros((H, W), np.uint8)
    cv2.fillConvexPoly(mask, cv2.convexHull(np.round(px).astype(np.int32)), 1)
    box = (*px.min(axis=0), *px.max(axis=0))
    seen = Observed(box=tuple(float(v) for v in box), landmarks=_observed(camera, joints).landmarks,
                    mask=mask.astype(bool))
    cache: dict = {}
    r = body_reprojection(_person(joints), camera, seen, corners, faces, cache=cache, cache_key=("k",))
    assert r.box.source == "mesh" and abs(r.box.top_px) < 1 and abs(r.box.bottom_px) < 1
    assert r.silhouette_iou > 0.95 and cache[("k",)] == pytest.approx(r.silhouette_iou, abs=1e-3)
    # From the cache: no mask needed.
    again = body_reprojection(_person(joints), camera, Observed(box=seen.box, landmarks=seen.landmarks), corners,
                              faces, cache=cache, cache_key=("k",))
    assert again.silhouette_iou == r.silhouette_iou


def test_overlapping_triangles_do_not_cancel():
    """A mesh's front and back faces overlap: drawn together, each pixel
    is still covered (``cv2.fillPoly`` would fill by parity and clear it)."""
    from backend.vision.reconstruction.scoring import silhouette

    camera = _camera()
    a = np.array([[40.0, 0.0, 30.0], [40.0, 2.0, 30.0], [41.0, 0.0, 30.0]])
    faces = np.array([[0, 1, 2], [0, 2, 1]])
    once, _ = silhouette(camera, a, faces[:1], (500, 200, 700, 500), (H, W))
    twice, _ = silhouette(camera, a, faces, (500, 200, 700, 500), (H, W))
    assert once.sum() > 100 and (twice == once).all()


# --- no body, and the ball ----------------------------------------------------------------


def _standing_person(feet=FEET, airborne_m: float = 0.0) -> WorldObject:
    p = (feet[0], airborne_m, feet[1])
    return WorldObject(
        key="det_001", kind="person", image=None, source_frame="image", method="feet",
        alignment=RootAlignment(root="ground_contact", before_m=p, target_pitch_m=feet, offset_m=0.0, mode="exact"),
        position_m=p, pitch_m=feet, height_m=airborne_m,
        ground=GroundProjection(pitch_m=feet, image=None, method="feet", airborne=airborne_m > 0))


def test_a_person_without_a_body_against_their_feet():
    camera = _camera()
    joints = _joints()
    seen = _observed(camera, joints)
    r = ground_reprojection(_standing_person(), camera, seen)
    # The ground point is between the feet, a little behind the soles' centre.
    assert r.source == "ground" and r.count == 1 and r.verdict == "consistent"
    assert "midpoint of the feet" in r.reasons[0]
    # One foot seen: only the height in the frame.
    lm = seen.landmarks.copy()
    for n in ("left_heel", "left_big_toe", "left_small_toe", "left_ankle"):
        lm[INDEX[n], 2] = 0.1
    one = ground_reprojection(_standing_person(), camera, Observed(box=seen.box, landmarks=lm))
    assert one.points[0].observed_px[0] == one.points[0].predicted_px[0] and "in height only" in one.reasons[0]
    # Put 1.5 m off: far.
    assert ground_reprojection(_standing_person((41.5, 30.0)), camera, seen).verdict == "inconsistent"
    # No feet seen: unchecked.
    assert ground_reprojection(_standing_person(), camera, Observed(box=seen.box)).verdict == "unchecked"


def _ball(position) -> WorldObject:
    p = tuple(float(v) for v in position)
    return WorldObject(
        key="ball", kind="ball", image=None, source_frame="image", method="trajectory",
        alignment=RootAlignment(root="centre", before_m=p, target_pitch_m=(p[0], p[2]), offset_m=0.0, mode="exact"),
        position_m=p, pitch_m=(p[0], p[2]), height_m=p[1])


def test_the_ball_against_its_detection():
    camera = _camera()
    centre = np.array([38.0, 1.5, 31.0])
    px = camera.project(centre[None])[0][0]
    depth = float(camera.to_camera(centre[None])[0, 2])
    size = camera.focal_px * 2 * BALL_RADIUS_M / depth
    r = ball_reprojection(_ball(centre), camera, px, size)
    assert r.error_px == pytest.approx(0.0, abs=0.01) and r.size_ratio == pytest.approx(1.0, abs=0.05)
    assert r.verdict == "consistent"
    # Detected half the size: the ball is further away than the scene has it.
    far = ball_reprojection(_ball(centre), camera, px, size / 2)
    assert far.verdict == "inconsistent" and "nearer to" not in far.reasons[0] and "further from" in far.reasons[0]
    # Off its own ray: a fault.
    assert ball_reprojection(_ball(centre), camera, px + [5.0, 0.0], size).verdict == "inconsistent"
    # No size: unchecked.
    assert ball_reprojection(_ball(centre), camera, px, None).verdict == "unchecked"


# --- hand labels by box ---------------------------------------------------------------


def test_hand_labels_are_matched_by_box(tmp_path):
    from backend.api.world import hand_labels

    now = datetime(2026, 12, 7, tzinfo=timezone.utc).isoformat()
    tasks = [
        {"id": "p001", "incident_id": "inc_a", "detection_id": "det_009", "class_name": "player",
         "box": [100.0, 100.0, 140.0, 200.0], "overlap": 0.0, "crowded": False},
        {"id": "p002", "incident_id": "inc_a", "detection_id": "det_001", "class_name": "player",
         "box": [500.0, 100.0, 540.0, 200.0], "overlap": 0.0, "crowded": False},
        {"id": "p003", "incident_id": "inc_b", "detection_id": "det_000", "class_name": "player",
         "box": [100.0, 100.0, 140.0, 200.0], "overlap": 0.0, "crowded": False},
    ]
    (tmp_path / "sample.json").write_text(json.dumps(
        {"created_at": now, "seed": 8, "landmarks": ["head_top"], "frames": {}, "tasks": tasks}))
    people = tmp_path / "people"
    people.mkdir()
    for tid, status in (("p001", "done"), ("p002", "todo"), ("p003", "done")):
        (people / f"{tid}.json").write_text(json.dumps(
            {"task_id": tid, "status": status, "points": [{"name": "head_top", "u": 120.0, "v": 101.0}]}))
    # Detection ran again: the labelled box is det_003's now.
    found = hand_labels("inc_a", {"det_003": (101.0, 99.0, 141.0, 201.0), "det_004": (500.0, 100.0, 540.0, 200.0)},
                        root=tmp_path)
    assert set(found) == {"det_003"}
    task, points = found["det_003"]
    assert task == "p001" and tuple(points[INDEX["head_top"]]) == (120.0, 101.0, 1.0)
    assert np.isnan(points[INDEX["nose"]]).all()
    assert hand_labels("inc_c", {"det_000": (0, 0, 1, 1)}, root=tmp_path) == {}
    assert hand_labels("inc_a", {}, root=tmp_path / "missing") == {}

"""Landmark confidence, quality scores and mesh part colours
(``reconstruction.confidence``, ``parts``, ``summary``) on synthetic bodies
seen by a synthetic broadcast camera: a part behind another player is
low however sure the 2D model was, a part behind the own body is medium,
a part outside the frame is low, and a seen part where the 2D model put it
is high."""

from __future__ import annotations

import numpy as np
import pytest

from backend.vision.calibration.camera_model.camera import look_at
from backend.vision.pose.landmarks import INDEX, LANDMARKS
from backend.vision.reconstruction.confidence import (
    ConfidenceSettings,
    LandmarkEvidence,
    Occluder,
    hidden_by_body,
    landmark_confidences,
    level,
    mean_confidence,
    quality,
    visibility,
)
from backend.vision.reconstruction.geometric import mannequin
from backend.vision.reconstruction.geometric.skeleton import template_at
from backend.vision.reconstruction.glb import read_glb, write_glb
from backend.vision.reconstruction.parts import VertexParts, nearest_segments, vertex_confidence
from backend.vision.reconstruction.summary import orientation

W, H = 1280, 720


def _camera():
    return look_at([52.5, 20.0, 103.0], [52.5, 0.0, 34.0], 1400.0, W, H)


def _body(at=(52.5, 40.0), facing=(0.0, 1.0)):
    """A 1.8 m template standing at ``at`` and facing ``facing`` (pitch x, z)."""
    fwd = np.array([facing[0], 0.0, facing[1]], np.float64)
    fwd /= np.linalg.norm(fwd)
    up = np.array([0.0, 1.0, 0.0])
    left = np.cross(up, fwd)
    return template_at(1.8, np.array([at[0], 0.0, at[1]]), np.column_stack([left, up, fwd]))


def test_a_body_facing_the_camera_hides_nothing_of_itself_in_front():
    cam = _camera()
    world = _body(facing=(0.0, 1.0))  # facing +z: towards the camera
    hits = hidden_by_body(cam.centre, world, world)
    for name in ("nose", "left_knee", "right_ankle", "left_shoulder", "left_wrist"):
        assert hits[INDEX[name]] is None, name


def test_a_part_is_not_hidden_by_its_own_limb():
    cam = _camera()
    world = _body(facing=(0.0, -1.0))  # back to the camera
    # The left heel straight behind the left ankle, on the camera's ray.
    ankle = world[INDEX["left_ankle"]]
    ray = ankle - cam.centre
    heel = ankle + 0.12 * ray / np.linalg.norm(ray)
    points = np.array([heel])
    assert hidden_by_body(cam.centre, points, world, names=["left_heel"]) == [None]
    # The other leg's foot there would be hidden.
    assert hidden_by_body(cam.centre, points, world, names=["right_heel"]) != [None]


def test_a_wrist_behind_the_torso_is_hidden_by_it():
    cam = _camera()
    world = _body(facing=(0.0, 1.0))
    # The right wrist moved behind the back, in line with the camera's ray to the chest.
    chest = (world[INDEX["neck"]] + world[INDEX["pelvis"]]) / 2
    ray = chest - cam.centre
    world[INDEX["right_wrist"]] = chest + 0.25 * ray / np.linalg.norm(ray)
    hit = hidden_by_body(cam.centre, world, world)[INDEX["right_wrist"]]
    assert hit is not None and "torso" in hit


def test_another_players_mask_hides_only_when_they_are_nearer():
    cam = _camera()
    world = _body()
    image = cam.project(world)[0]
    u, v = image[INDEX["right_ankle"]]
    mask = np.zeros((H, W), bool)
    mask[int(v) - 3:int(v) + 4, int(u) - 3:int(u) + 4] = True
    vis, by = visibility(image, world, world, cam.centre, (H, W), [Occluder("det_004", mask)])
    assert vis[INDEX["right_ankle"]] == "occluded" and by[INDEX["right_ankle"]] == "det_004"
    assert vis[INDEX["left_knee"]] == "visible"
    # The same person farther away (no mask passed for the farther ones): nothing hidden.
    vis, _ = visibility(image, world, world, cam.centre, (H, W), [Occluder("det_004", None)])
    assert "occluded" not in vis


def test_another_reconstructed_body_in_front_hides_by_its_ray():
    cam = _camera()
    world = _body(at=(52.5, 40.0))
    # Another player half a metre nearer the camera, in the same line of sight.
    ray = world[INDEX["pelvis"]] - cam.centre
    step = -0.8 * ray / np.linalg.norm(ray)
    other = _body(at=(52.5 + step[0], 40.0 + step[2]))
    image = cam.project(world)[0]
    vis, by = visibility(image, world, world, cam.centre, (H, W), [Occluder("det_007", None, other)])
    assert vis[INDEX["pelvis"]] == "occluded" and by[INDEX["pelvis"]] == "det_007"


def test_outside_the_frame():
    cam = _camera()
    world = _body()
    image = cam.project(world)[0]
    image[INDEX["head_top"]] = (-5.0, 100.0)
    vis, _ = visibility(image, world, world, cam.centre, (H, W), [])
    assert vis[INDEX["head_top"]] == "outside"


def _evidence(**changes):
    n = len(LANDMARKS)
    base = dict(present=np.ones(n, bool), detector=np.full(n, 0.9), error_fraction=np.full(n, 0.02),
                visibility=["visible"] * n, occluder=[None] * n)
    base.update(changes)
    return LandmarkEvidence(**base)


def test_the_users_example_confident_left_ankle_hidden_right_foot():
    vis = ["visible"] * len(LANDMARKS)
    by: list = [None] * len(LANDMARKS)
    for name in ("right_ankle", "right_heel", "right_big_toe", "right_small_toe"):
        vis[INDEX[name]], by[INDEX[name]] = "occluded", "det_004"
    conf, records = landmark_confidences(_evidence(visibility=vis, occluder=by))
    by_name = {r.name: r for r in records}
    assert by_name["left_ankle"].level == "high" and by_name["left_ankle"].reason is None
    right = by_name["right_ankle"]
    # However sure the 2D model was: it may be reading the other player's leg.
    assert right.level == "low" and right.reason == "hidden behind det_004" and right.occluder == "det_004"
    assert conf[INDEX["left_ankle"]] > 0.8 > 0.2 > conf[INDEX["right_ankle"]]


def test_levels_and_reasons_of_each_factor():
    s = ConfidenceSettings()
    assert level(0.9) == "high" and level(0.4) == "medium" and level(0.1) == "low"
    det = np.full(len(LANDMARKS), 0.9)
    det[INDEX["left_wrist"]] = 0.2  # unsure
    det[INDEX["right_wrist"]] = 0.0  # not found
    err = np.full(len(LANDMARKS), 0.02)
    err[INDEX["left_knee"]] = 0.12  # far off the 2D landmark
    vis = ["visible"] * len(LANDMARKS)
    by: list = [None] * len(LANDMARKS)
    vis[INDEX["left_elbow"]], by[INDEX["left_elbow"]] = "self_occluded", "torso"
    vis[INDEX["head_top"]] = "outside"
    _, records = landmark_confidences(_evidence(detector=det, error_fraction=err, visibility=vis, occluder=by), s)
    r = {x.name: x for x in records}
    assert r["left_wrist"].level == "medium" and "unsure" in r["left_wrist"].reason
    assert r["right_wrist"].level == "low" and r["right_wrist"].reason == "not found by the 2D model"
    assert r["left_knee"].level != "high" and "off the 2D landmark" in r["left_knee"].reason
    assert r["left_elbow"].level == "medium" and r["left_elbow"].reason == "behind the own torso"
    assert r["head_top"].level == "low" and r["head_top"].reason == "outside the frame"


def test_approach_b_evidence_and_spread():
    n = len(LANDMARKS)
    evidence = ["seen"] * n
    evidence[INDEX["left_ankle"]] = "neighbours"
    evidence[INDEX["right_ankle"]] = "prior"
    det = np.full(n, 0.9)
    det[INDEX["left_ankle"]] = det[INDEX["right_ankle"]] = 0.0
    spread = np.full(n, 0.02)
    spread[INDEX["left_knee"]] = 0.4
    _, records = landmark_confidences(_evidence(detector=det, evidence=evidence, spread_m=spread))
    r = {x.name: x for x in records}
    assert r["left_ankle"].level == "medium" and r["left_ankle"].reason == "seen only in neighbouring frames"
    assert r["right_ankle"].level == "low" and "priors" in r["right_ankle"].reason
    assert r["left_knee"].level != "high" and "elsewhere" in r["left_knee"].reason


def test_missing_landmarks_are_left_out():
    present = np.ones(len(LANDMARKS), bool)
    present[INDEX["head_top"]] = False  # the body model has no head top
    conf, records = landmark_confidences(_evidence(present=present))
    assert np.isnan(conf[INDEX["head_top"]]) and "head_top" not in {r.name for r in records}
    assert mean_confidence(conf) == pytest.approx(np.nanmean(conf))


def test_quality_weights_what_there_is():
    q = quality(0.9, median_fraction=0.02, silhouette_iou=0.75, ground_offset_m=0.2, stature_m=1.8,
                stature_prior=(1.81, 0.065), lean_deg=10.0, depth_sigma_m=None)
    assert q.grade == "good" and set(q.components) == {"landmarks", "fit", "silhouette", "ground", "plausibility"}
    poor = quality(0.15, median_fraction=0.15, silhouette_iou=0.35, ground_offset_m=2.0, stature_m=2.3,
                   stature_prior=(1.81, 0.065), lean_deg=60.0, depth_sigma_m=1.5)
    assert poor.grade == "poor" and poor.weakest == "landmarks"
    assert quality(None).components == {} and quality(None).grade == "poor"


def test_orientation_facing_on_the_pitch():
    world = _body(facing=(1.0, 0.0))  # towards the right goal
    conf = np.full(len(LANDMARKS), 0.8)
    o = orientation(world, conf, 3.0)
    assert o.facing_deg == pytest.approx(0.0, abs=1.0) or o.facing_deg == pytest.approx(360.0, abs=1.0)
    assert o.trunk_lean_deg == pytest.approx(0.0, abs=1.0) and o.confidence == pytest.approx(0.8)
    o = orientation(_body(facing=(0.0, 1.0)), conf, None)
    assert o.facing_deg == pytest.approx(90.0, abs=1.0)


def test_vertex_parts_interpolate_along_the_segment():
    world = _body()
    knee, ankle = world[INDEX["left_knee"]], world[INDEX["left_ankle"]]
    shin = np.array([knee + (ankle - knee) * t + [0.03, 0, 0] for t in (0.0, 0.5, 1.0)])
    parts = nearest_segments(shin, world)
    conf = np.full(len(LANDMARKS), np.nan)
    conf[INDEX["left_knee"]], conf[INDEX["left_ankle"]] = 1.0, 0.0
    np.testing.assert_allclose(vertex_confidence(parts, conf), [1.0, 0.5, 0.0], atol=0.02)
    # An end with no confidence takes the other's.
    one = VertexParts(a=np.array([INDEX["head_top"]]), b=np.array([INDEX["nose"]]), t=np.array([0.5]))
    conf[INDEX["nose"]] = 0.7
    assert vertex_confidence(one, conf)[0] == pytest.approx(0.7)


def test_mannequin_parts_cover_every_vertex():
    world = _body()
    verts = mannequin.vertices(world, np.zeros(len(LANDMARKS), bool), 1.8)
    parts = mannequin.vertex_parts()
    assert len(parts) == len(verts)
    # Each vertex is near its part's joints.
    near = np.minimum(np.linalg.norm(verts - world[parts.a], axis=1), np.linalg.norm(verts - world[parts.b], axis=1))
    assert np.median(near) < 0.15


def test_glb_carries_the_vertex_confidence():
    verts = np.random.default_rng(0).normal(size=(8, 3))
    faces = np.array([[0, 1, 2], [2, 3, 4], [4, 5, 6], [5, 6, 7]])
    values = np.linspace(0, 1, 8).astype(np.float32)
    values[3] = np.nan
    data = write_glb([("det_000", verts), ("det_001", verts)], faces, attributes={"det_000": {"_CONFIDENCE": values}})
    _, conf, _ = read_glb(data, "_CONFIDENCE")
    assert set(conf) == {"det_000"}
    np.testing.assert_array_equal(np.isnan(conf["det_000"]), np.isnan(values))
    with pytest.raises(ValueError):
        write_glb([("a", verts)], faces, attributes={"a": {"CONFIDENCE": values}})

"""The shared world frame: the conversions between the coordinate frames,
similarity transforms, body placement through them, and the incident's
objects put in the world with each step recorded."""

from __future__ import annotations

import numpy as np
import pytest

from backend.vision.calibration.camera_model.camera import look_at
from backend.vision.calibration.models import PitchDimensions
from backend.vision.ground_positions import GroundProjector
from backend.vision.reconstruction.mhr import MHR_INDEX
from backend.vision.reconstruction.placement import CameraFrameBody, GroundAnchor, place
from backend.vision.selection import SceneBall, ScenePerson, compose
from backend.vision.world import (
    Similarity,
    camera_rotation_to_world,
    camera_to_world,
    camera_vectors_to_world,
    facing_deg,
    facing_vector,
    image_to_pitch,
    image_to_world_at_height,
    image_to_world_over,
    pitch_to_world,
    world_rotation_to_camera,
    world_to_camera,
    world_to_image,
    world_to_pitch,
)
from backend.vision.world.scene import (
    BodyInput,
    _hybrid_transform,
    ball_object,
    build_scene,
    person_object,
    world_camera,
)

W, H = 1280, 720
RNG = np.random.default_rng(7)


def _camera(lens_k: float = 0.0):
    # A main broadcast camera: 20 m up, 35 m back from the near touchline, turned a little.
    return look_at([52.5, 20.0, 103.0], [45.0, 0.0, 34.0], 1400.0, W, H, roll_deg=1.5, lens_k=lens_k)


def _rotation() -> np.ndarray:
    q, _ = np.linalg.qr(RNG.normal(size=(3, 3)))
    return q * np.sign(np.linalg.det(q))


# --- frames ---------------------------------------------------------------------


def test_pitch_and_world():
    pitch = np.array([[10.0, 20.0], [50.0, 3.0]])
    world = pitch_to_world(pitch, [0.0, 1.5])
    np.testing.assert_allclose(world, [[10.0, 0.0, 20.0], [50.0, 1.5, 3.0]])
    np.testing.assert_allclose(world_to_pitch(world), pitch)
    np.testing.assert_allclose(pitch_to_world((1.0, 2.0)), [[1.0, 0.0, 2.0]])


def test_camera_and_world_are_inverse():
    camera = _camera()
    world = RNG.uniform([0, 0, 0], [105, 3, 68], size=(20, 3))
    cam = world_to_camera(camera, world)
    np.testing.assert_allclose(camera_to_world(camera, cam), world, atol=1e-9)
    np.testing.assert_allclose(camera_vectors_to_world(camera, cam), world - camera.centre, atol=1e-9)
    # The camera looks along its +z: the scene is in front of it.
    assert (cam[:, 2] > 0).all()
    M = _rotation()
    np.testing.assert_allclose(world_rotation_to_camera(camera, camera_rotation_to_world(camera, M)), M, atol=1e-12)


@pytest.mark.parametrize("lens_k", [0.0, -0.12])
def test_image_to_world_at_heights_reprojects(lens_k):
    camera = _camera(lens_k)
    world = RNG.uniform([20, 0, 5], [80, 3, 60], size=(15, 3))
    image = world_to_image(camera, world)
    back = image_to_world_at_height(camera, image, world[:, 1])
    np.testing.assert_allclose(back, world, atol=1e-6)
    np.testing.assert_allclose(image_to_pitch(camera, image, world[:, 1]), world[:, [0, 2]], atol=1e-6)
    # Above the horizon (far outside this frame; no lens there): no ground point.
    assert np.isnan(image_to_world_at_height(_camera(), [[W / 2, -2000.0]], 0.0)).all()


def test_image_to_world_over_a_pitch_point():
    camera = _camera()
    world = np.array([[40.0, 0.6, 30.0], [60.0, 1.2, 50.0]])
    image = world_to_image(camera, world)
    over = image_to_world_over(camera, image, world[:, [0, 2]])
    np.testing.assert_allclose(over, world, atol=1e-6)


def test_facing():
    assert facing_deg([1, 0, 0]) == pytest.approx(0.0)
    assert facing_deg([0, 0.3, 1]) == pytest.approx(90.0)
    assert facing_deg([-1, 0, 0]) == pytest.approx(180.0)
    assert facing_deg([0, 1, 0]) is None
    np.testing.assert_allclose(facing_vector(facing_deg([1, 0, -1])), np.array([1, 0, -1]) / np.sqrt(2), atol=1e-12)


# --- similarities ---------------------------------------------------------------


def test_similarity_composition_and_inverse():
    a = Similarity(1.7, _rotation(), RNG.normal(size=3))
    b = Similarity(0.4, _rotation(), RNG.normal(size=3))
    p = RNG.normal(size=(6, 3))
    np.testing.assert_allclose(a.then(b).apply(p), b.apply(a.apply(p)), atol=1e-12)
    np.testing.assert_allclose(a.inverse().apply(a.apply(p)), p, atol=1e-12)
    assert a.then(a.inverse()).is_identity(1e-9)
    np.testing.assert_allclose(a.apply_vectors(p), a.apply(p) - a.apply(np.zeros(3)), atol=1e-12)
    back = Similarity.of_model(a.as_model(digits=12))
    np.testing.assert_allclose(back.apply(p), a.apply(p), atol=1e-9)


def test_camera_to_world_similarity_and_scaling_along_the_rays():
    camera = _camera(-0.1)
    world = RNG.uniform([20, 0, 5], [80, 2, 60], size=(10, 3))
    cam = world_to_camera(camera, world)
    to_world = Similarity.camera_to_world(camera)
    np.testing.assert_allclose(to_world.apply(cam), world, atol=1e-9)
    # Scaled about the camera centre, every point keeps its pixel.
    scaled = to_world.then(Similarity.scaling_about(camera.centre, 0.6)).apply(cam)
    np.testing.assert_allclose(world_to_image(camera, scaled), world_to_image(camera, world), atol=1e-6)


# --- body placement through the transforms --------------------------------------


def _standing(x=50.0, z=30.0, height=1.8):
    verts = np.array([[x + dx, y, z + dz] for y in (0.0, height) for dx in (-0.25, 0.25) for dz in (-0.25, 0.25)])
    kp = np.tile([x, height / 2, z], (70, 1)).astype(np.float64)
    for name, (dx, y) in {"left_ankle": (0.12, 0.08), "right_ankle": (-0.12, 0.08), "left_heel": (0.12, 0.02),
                          "right_heel": (-0.12, 0.02), "left_big_toe": (0.12, 0.02), "right_big_toe": (-0.12, 0.02),
                          "left_small_toe": (0.15, 0.02), "right_small_toe": (-0.15, 0.02),
                          "left_hip": (0.1, 0.9), "right_hip": (-0.1, 0.9), "neck": (0.0, 1.5)}.items():
        kp[MHR_INDEX[name]] = [x + dx, y, z]
    return verts, kp


@pytest.mark.parametrize("mode", ["contact", "anchored"])
def test_placed_body_records_its_transform(mode):
    camera = _camera()
    verts, kp = _standing()
    body = CameraFrameBody(world_to_camera(camera, verts) * 0.8, world_to_camera(camera, kp) * 0.8, 1.44)
    placed = place(camera, body, mode, GroundAnchor((51.0, 31.0)))
    np.testing.assert_allclose(placed.to_world.apply(body.vertices), placed.vertices, atol=1e-9)
    np.testing.assert_allclose(placed.to_world.apply(body.keypoints), placed.keypoints, atol=1e-9)
    if mode == "contact":
        np.testing.assert_allclose(placed.vertices, verts, atol=1e-6)
        np.testing.assert_allclose(placed.shift, 0.0)
    else:
        assert placed.support_pitch_m == pytest.approx((51.0, 31.0))
        assert np.linalg.norm(placed.shift) > 0.1


def test_hybrid_similarity_from_its_params():
    R, pivot, body_pivot, s = _rotation(), np.array([40.0, 0.9, 20.0]), np.array([0.1, -0.2, 3.0]), 1.07
    params = {"world_pivot": list(pivot), "body_pivot": list(body_pivot), "world_scale": [s],
              "world_rotation": list(R.ravel())}
    body = RNG.normal(size=(5, 3))
    np.testing.assert_allclose(_hybrid_transform(params).apply(body), pivot + s * (body - body_pivot) @ R.T, atol=1e-12)
    assert _hybrid_transform({}) is None


# --- the scene ------------------------------------------------------------------


def _person(key, x, z, team=0, image=(640.0, 400.0)):
    return ScenePerson(key=key, origin="detection", class_name="player", team=team, image=image, pitch_m=(x, z),
                       method="feet", uncertainty_m=0.3)


def _body(support=(50.4, 30.0), lowest=0.0, stature=1.8, facing=90.0):
    return BodyInput(approach="appearance", mesh="det_000", source_frame="camera",
                     to_world=Similarity.translation_of([1.0, 0.0, 0.0]), support_pitch_m=support, lowest_m=lowest,
                     stature_m=stature, scale=1.1, facing_deg=facing, quality=0.8)


def test_a_person_without_a_body_stands_on_their_ground_position():
    o = person_object(_person("det_000", 50.0, 30.0))
    assert o.source_frame == "image" and o.method == "feet" and o.body is None
    assert o.alignment.mode == "exact" and o.alignment.offset_m == 0.0
    assert o.position_m == (50.0, 0.0, 30.0) and o.pitch_m == (50.0, 30.0) and o.height_m == 0.0


def test_a_body_keeps_its_place_or_moves_onto_the_ground_position():
    p = _person("det_000", 50.0, 30.0)
    kept = person_object(p, _body(), "image")
    assert kept.source_frame == "camera" and kept.method == "body" and kept.to_world is not None
    assert kept.alignment.mode == "kept" and kept.alignment.offset_m == pytest.approx(0.4)
    assert kept.position_m == pytest.approx((50.4, 0.0, 30.0)) and kept.body.scene_offset_m == (0.0, 0.0, 0.0)
    assert kept.facing_deg == 90.0 and kept.corrections == []
    moved = person_object(p, _body(), "ground")
    assert moved.alignment.mode == "moved" and moved.alignment.applied_m == pytest.approx((-0.4, 0.0, 0.0))
    assert moved.position_m == pytest.approx((50.0, 0.0, 30.0))
    assert moved.body.scene_offset_m == pytest.approx((-0.4, 0.0, 0.0))


def test_corrections_lift_a_sunk_body_and_report_the_rest():
    o = person_object(_person("det_000", 50.0, 30.0), _body(lowest=-0.1, stature=2.4, facing=None))
    kinds = {c.kind: c for c in o.corrections}
    assert kinds["height"].applied and o.height_m == pytest.approx(0.0, abs=1e-9)
    assert o.body.scene_offset_m == pytest.approx((0.0, 0.1, 0.0))
    assert not kinds["scale"].applied and "2.40" in kinds["scale"].detail
    assert not kinds["orientation"].applied


def test_the_ball_is_on_its_ray_at_its_height():
    camera = _camera(-0.08)
    centre = np.array([[48.0, 1.4, 25.0]])
    image = tuple(float(v) for v in world_to_image(camera, centre)[0])
    ball = SceneBall(origin="clicked", image=image, height_m=1.4, pitch_m=(0.0, 0.0), world_m=(0.0, 0.0, 0.0))
    o = ball_object(ball, GroundProjector.of_camera(camera))
    assert o.kind == "ball" and o.method == "clicked" and o.alignment.root == "centre"
    assert o.position_m == pytest.approx((48.0, 1.4, 25.0), abs=1e-3)
    assert o.pitch_m == pytest.approx((48.0, 25.0), abs=1e-3)
    high = ball.model_copy(update={"image": (float(W / 2), -5000.0)})
    assert ball_object(high, GroundProjector.of_camera(_camera())) is None


def test_world_camera():
    camera = _camera()
    c = world_camera(camera)
    assert c.position_m == pytest.approx(tuple(camera.centre))
    assert c.up[1] > 0.9 and c.forward[1] < 0
    # The optical axis meets the pitch where the frame's centre shows it.
    target = np.array(c.target_m)
    assert target[1] == pytest.approx(0.0, abs=1e-6)
    np.testing.assert_allclose(world_to_image(camera, target), [[W / 2, H / 2]], atol=1e-3)


def test_build_scene():
    camera = _camera()
    people = [_person("det_000", 50.0, 30.0, team=0), _person("det_001", 60.0, 40.0, team=1)]
    ball_world = np.array([[55.0, 0.11, 35.0]])
    image = tuple(float(v) for v in world_to_image(camera, ball_world)[0])
    ball = SceneBall(origin="detection", image=image, height_m=0.11, pitch_m=(55.0, 35.0), world_m=(55.0, 0.11, 35.0))
    selection = compose(people, PitchDimensions(), ball=ball)

    class Bodies:  # a stored reconstruction's shape, for one person
        approach = "geometric"

        class _P:
            key, mesh, params, summary = "det_001", "det_001", {}, None

            class placement:
                support_pitch_m, lowest_m, stature_m, sigma_m = (60.2, 40.0), 0.01, 1.82, 0.2

        people = [_P]

    scene = build_scene(selection, GroundProjector.of_camera(camera), Bodies, "image")
    assert scene.projection == "camera" and scene.approach == "geometric" and scene.camera is not None
    assert [o.key for o in scene.objects] == ["det_000", "det_001", "ball"]
    plain, bodied, b = scene.objects
    assert plain.body is None and plain.position_m == (50.0, 0.0, 30.0)
    assert bodied.body.approach == "geometric" and bodied.source_frame == "world" and bodied.to_world.scale == 1.0
    assert bodied.pitch_m == pytest.approx((60.2, 40.0)) and bodied.uncertainty_m == 0.2
    assert b.position_m == pytest.approx((55.0, 0.11, 35.0), abs=1e-3)
    assert scene.object("ball") is b and scene.axes.units == "metres"
    # Without a camera: the ground positions only, no bodies.
    homography = GroundProjector.of_homography(camera.ground_homography(), 0.0, W, H)
    flat = build_scene(selection, homography, Bodies)
    assert flat.projection == "homography" and flat.camera is None and flat.approach is None
    assert all(o.body is None for o in flat.objects) and any("no full camera" in w for w in flat.warnings)
    assert flat.object("ball").position_m == pytest.approx((55.0, 0.11, 35.0), abs=0.05)

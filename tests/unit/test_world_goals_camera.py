"""The goals and the recording camera in the world: goal geometry anchored to
the pitch's dimensions (and to the goal frame the camera fit uses), and
the camera's pose, frustum and footprint."""

from __future__ import annotations

import numpy as np
import pytest

from backend.vision.calibration.camera_model.camera import look_at
from backend.vision.calibration.camera_model.goal_frame import GOAL_HEIGHT_M, POST_WIDTH_M, goal_segments
from backend.vision.calibration.models import PitchDimensions
from backend.vision.ground_positions import GroundProjector
from backend.vision.selection import compose
from backend.vision.world.camera import FOOTPRINT_MARGIN_M, frame_border, world_camera
from backend.vision.world.frames import image_to_world_at_height, world_to_image
from backend.vision.world.goals import GoalSpec, build_goal, build_goals
from backend.vision.world.scene import build_scene

W, H = 1280, 720


def _camera(lens_k: float = 0.0, target=(45.0, 0.0, 34.0), roll_deg: float = 1.5, focal_px: float = 1400.0):
    return look_at([52.5, 20.0, 103.0], target, focal_px, W, H, roll_deg=roll_deg, lens_k=lens_k)


# --- goals ------------------------------------------------------------------------


@pytest.mark.parametrize("dims", [PitchDimensions(), PitchDimensions(length=100.0, width=64.0)])
def test_goals_anchored_to_the_pitch(dims):
    left, right = build_goals(dims)
    assert (left.side, right.side) == ("left", "right")
    assert left.goal_line_x_m == 0.0 and right.goal_line_x_m == dims.length
    assert left.centre_m == (0.0, 0.0, dims.width / 2) and right.centre_m == (dims.length, 0.0, dims.width / 2)
    assert left.outward == (-1.0, 0.0, 0.0) and right.outward == (1.0, 0.0, 0.0)
    for goal in (left, right):
        m = {x.name: x for x in goal.members}
        top, bottom, bar = m["post_top"], m["post_bottom"], m["crossbar"]
        # Posts stand on the goal line, upright, 7.32 m apart between their inner edges.
        for post in (top, bottom):
            assert post.a_m[0] == post.b_m[0] == goal.goal_line_x_m and post.a_m[1] == 0.0
            assert post.a_m[2] == post.b_m[2]
        inner = (bottom.a_m[2] - bottom.diameter_m / 2) - (top.a_m[2] + top.diameter_m / 2)
        assert inner == pytest.approx(dims.goal_width, abs=1e-4)
        assert (top.a_m[2] + bottom.a_m[2]) / 2 == pytest.approx(dims.width / 2)
        # The crossbar's lower edge is 2.44 m up and it spans the posts.
        assert bar.a_m[1] - bar.diameter_m / 2 == pytest.approx(GOAL_HEIGHT_M)
        assert bar.a_m[2] == pytest.approx(top.a_m[2] - POST_WIDTH_M / 2)
        assert bar.b_m[2] == pytest.approx(bottom.a_m[2] + POST_WIDTH_M / 2)
        assert top.b_m[1] == pytest.approx(bar.a_m[1] + bar.diameter_m / 2)
        assert all(x.standard == (x.kind != "support") for x in goal.members)


def test_goal_frame_is_the_calibrations():
    """The posts and crossbar are the segments the camera fit measures."""
    dims = PitchDimensions(length=110.0, width=70.0)
    segments = goal_segments(dims)
    for goal in build_goals(dims):
        for member in goal.members:
            if member.standard:
                seg = segments[f"goal_{goal.side}_{member.name}"]
                np.testing.assert_allclose(member.a_m, seg.a, atol=1e-4)
                np.testing.assert_allclose(member.b_m, seg.b, atol=1e-4)


def test_net_is_behind_the_goal_line():
    dims = PitchDimensions()
    spec = GoalSpec(net_depth_top_m=1.0, net_depth_bottom_m=2.0, mesh_m=0.25)
    for goal in build_goals(dims, spec):
        out = goal.outward[0]
        behind = lambda p: out * (p[0] - goal.goal_line_x_m)  # noqa: E731
        panels = {p.name: np.array(p.corners_m) for p in goal.net.panels}
        assert set(panels) == {"roof", "back", "side_top", "side_bottom"}
        for corners in panels.values():
            assert all(behind(c) >= POST_WIDTH_M / 2 - 1e-6 for c in corners)
        assert max(behind(c) for c in panels["roof"]) == pytest.approx(POST_WIDTH_M / 2 + 1.0)
        assert max(behind(c) for c in panels["back"] if c[1] == 0) == pytest.approx(POST_WIDTH_M / 2 + 2.0)
        assert goal.net.depth_top_m == 1.0 and goal.net.depth_bottom_m == 2.0
        # Every string lies in its panel: behind the line, between the posts, under the roof.
        lines = np.array(goal.net.lines).reshape(-1, 3)
        assert len(lines) > 0
        assert (out * (lines[:, 0] - goal.goal_line_x_m) >= POST_WIDTH_M / 2 - 1e-4).all()
        z = [x.a_m[2] for x in goal.members if x.kind == "post"]
        assert (lines[:, 2] >= min(z) - 1e-4).all() and (lines[:, 2] <= max(z) + 1e-4).all()
        assert (lines[:, 1] >= -1e-4).all() and (lines[:, 1] <= GOAL_HEIGHT_M + POST_WIDTH_M / 2 + 1e-4).all()


def test_net_strings_follow_the_mesh():
    goal = build_goal(PitchDimensions(), "left", GoalSpec(mesh_m=0.5))
    # The back: 7.44 m across (post centre to centre) and 2.5 m high: 14 strings up, 4 across.
    back = np.array(next(p.corners_m for p in goal.net.panels if p.name == "back"))
    x = back[0][0]
    strings = [ln for ln in goal.net.lines if ln[0][0] == pytest.approx(x) and ln[1][0] == pytest.approx(x)]
    vertical = [ln for ln in strings if ln[0][2] == pytest.approx(ln[1][2])]
    horizontal = [ln for ln in strings if ln[0][1] == pytest.approx(ln[1][1])]
    assert len(vertical) == 14 and len(horizontal) == 4
    assert all(abs(ln[0][1] - ln[1][1]) == pytest.approx(2.5) for ln in vertical)


# --- the camera -------------------------------------------------------------------


@pytest.mark.parametrize("lens_k", [0.0, 0.04, -0.05])
def test_world_camera_pose_and_frustum(lens_k):
    # Zoomed in, as broadcast cameras are: the whole frame shows the pitch.
    camera = _camera(lens_k, target=(45.0, 0.0, 45.0), focal_px=3000.0)
    dims = PitchDimensions()
    c = world_camera(camera, dims)
    assert c.position_m == pytest.approx(tuple(camera.centre))
    np.testing.assert_allclose(c.rotation_world_to_camera, camera.rotation, atol=1e-7)
    assert c.principal_point_px == (W / 2, H / 2) and c.lens_model == "division" and c.lens_k == lens_k
    assert c.roll_deg == pytest.approx(camera.roll_deg, abs=1e-3) and c.tilt_deg == pytest.approx(camera.tilt_deg, abs=1e-3)
    f = c.frustum
    assert f is not None and len(f.corner_rays) == 4 and not f.horizon_in_frame
    # Each corner's ray, followed to the pitch, is seen at that corner (lens included).
    corners = [(0, 0), (W, 0), (W, H), (0, H)]
    for ray, hit, px in zip(f.corner_rays, f.corner_pitch_m, corners):
        assert np.linalg.norm(ray) == pytest.approx(1.0, abs=1e-4)
        assert hit is not None
        np.testing.assert_allclose(world_to_image(camera, [hit[0], 0.0, hit[1]]), [px], atol=0.05)
    # The footprint is the frame's border on the pitch.
    border = image_to_world_at_height(camera, frame_border(camera), 0.0)[:, [0, 2]]
    assert len(f.footprint_m) == len(border)
    np.testing.assert_allclose(f.footprint_m, border, atol=1e-3)


def test_footprint_cut_at_the_horizon():
    # Looking almost level: the top of the frame is above the horizon.
    camera = _camera(target=(30.0, 8.0, 0.0), roll_deg=0.0)
    dims = PitchDimensions()
    f = world_camera(camera, dims).frustum
    assert f is not None and f.horizon_in_frame
    assert f.corner_pitch_m[0] is None and f.corner_pitch_m[1] is None
    assert f.corner_pitch_m[2] is not None and f.corner_pitch_m[3] is not None
    pts = np.array(f.footprint_m)
    m = FOOTPRINT_MARGIN_M
    assert (pts[:, 0] >= -m - 1e-6).all() and (pts[:, 0] <= dims.length + m + 1e-6).all()
    assert (pts[:, 1] >= -m - 1e-6).all() and (pts[:, 1] <= dims.width + m + 1e-6).all()
    # The cut reaches the far side of the pitch's surrounds (the top touchline's side).
    assert pts[:, 1].min() == pytest.approx(-m)
    # Every footprint point inside the margin is seen in the frame.
    image = world_to_image(camera, np.column_stack([pts[:, 0], np.zeros(len(pts)), pts[:, 1]]))
    assert (image[:, 0] > -1).all() and (image[:, 0] < W + 1).all() and (image[:, 1] < H + 1).all()


def test_scene_has_goals_and_camera():
    camera = _camera(0.03)
    dims = PitchDimensions(length=100.0, width=65.0)
    scene = build_scene(compose([], dims), GroundProjector.of_camera(camera))
    assert [g.side for g in scene.goals] == ["left", "right"]
    assert scene.goals[1].goal_line_x_m == 100.0
    assert scene.camera is not None and scene.camera.frustum is not None
    # The goals do not need a camera.
    flat = build_scene(compose([], dims), GroundProjector.of_homography(camera.ground_homography(), 0.03, W, H))
    assert flat.camera is None and len(flat.goals) == 2

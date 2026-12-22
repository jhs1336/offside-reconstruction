"""The offside calculation's inputs: the attack axis, the eligible body
parts, the second-last opponent and the ball, on hand-made scenes with
known positions."""

from __future__ import annotations

import numpy as np
import pytest

from backend.vision.calibration.models import PitchDimensions, PitchKnowledge
from backend.vision.offside import AttackFrame, ContactMoment, offside_inputs, resolve_attack
from backend.vision.offside.body_parts import (
    ARMPIT_FRACTION, MHR_ARMS, MHR_VERTICES, eligible_body, eligible_vertices, mhr_eligible,
)
from backend.vision.pose.landmarks import INDEX, LANDMARKS
from backend.vision.reconstruction.geometric import mannequin
from backend.vision.selection import Corrections, SceneBall, ScenePerson, compose
from backend.vision.world.models import (
    BALL_RADIUS_M, BallReconstruction, CameraFrustum, RootAlignment, WorldBody, WorldCamera, WorldJoint, WorldObject,
    WorldScene,
)

L, W = 105.0, 68.0
MOMENT = ContactMoment(frame_index=100, time_s=4.0)
WHOLE_PITCH = [(-5.0, -5.0), (110.0, -5.0), (110.0, 73.0), (-5.0, 73.0)]


def person(key, x, team, cls="player", z=30.0) -> ScenePerson:
    return ScenePerson(key=key, origin="detection", class_name=cls, team=team, image=(0, 0), pitch_m=(x, z), method="feet",
                       uncertainty_m=0.1)


def placed(p: ScenePerson, joints: dict | None = None, *, level="high", offset=0.0, mesh_offset=(0, 0, 0)) -> WorldObject:
    """A person of the scene; ``joints``: landmark -> (dx, y, dz) from their feet."""
    x, z = p.pitch_m
    body = None
    pose = []
    if joints is not None:
        body = WorldBody(approach="appearance", mesh=p.key, source_frame="camera", to_world=None, stature_m=1.8,
                         scene_offset_m=mesh_offset)
        pose = [WorldJoint(name=n, position_m=(x + dx, y, z + dz), level=level) for n, (dx, y, dz) in joints.items()]
    return WorldObject(key=p.key, kind="person", class_name=p.class_name, team=p.team, image=(0, 0),
                       source_frame="image", method="feet",
                       alignment=RootAlignment(root="feet", before_m=(x, 0, z), target_pitch_m=(x, z), offset_m=offset,
                                               mode="kept"),
                       position_m=(x, 0, z), pitch_m=(x, z), height_m=0, uncertainty_m=0.1, body=body, pose=pose)


def camera(footprint=WHOLE_PITCH) -> WorldCamera:
    return WorldCamera(
        position_m=(52.5, 20.0, 100.0), rotation_world_to_camera=((1, 0, 0), (0, 1, 0), (0, 0, 1)), forward=(0, 0, -1),
        up=(0, 1, 0), right=(1, 0, 0), target_m=None, focal_px=1000, image_width=1280, image_height=720, lens_k=0,
        fov_deg=(60, 35), frustum=CameraFrustum(corner_rays=[], corner_pitch_m=[], footprint_m=footprint,
                                               footprint_margin_m=15, horizon_in_frame=False))


def ball_reading(state, height, sigma=None) -> BallReconstruction:
    return BallReconstruction(state=state, method="trajectory", height_m=height, sigma_m=sigma, automatic_state=state,
                              automatic_height_m=height)


def build(people, *, team=0, direction="right", ball=None, bodies=None, footprint=WHOLE_PITCH, hidden=None, roles=None,
          pitch=None, reading=None):
    """The selection and the world scene of these people."""
    scene_ball = None if ball is None else SceneBall(origin="detection", image=(0, 0), height_m=ball[1],
                                                     pitch_m=(ball[0], ball[2]), world_m=ball)
    dims = PitchDimensions(length=L, width=W)
    sel = compose(people, dims, ball=scene_ball, pitch=pitch,
                  corrections=Corrections(team=team, direction=direction, roles=roles or {},
                                          opponents_out_of_view=hidden))
    objects = [(bodies or {}).get(p.key) or placed(p) for p in people]
    if ball is not None:
        objects.append(WorldObject(key="ball", kind="ball", image=(0, 0), source_frame="image", method="trajectory",
                                   alignment=RootAlignment(root="centre", before_m=ball, target_pitch_m=None,
                                                           offset_m=None, mode="exact"),
                                   position_m=ball, pitch_m=(ball[0], ball[2]), height_m=ball[1], ball=reading))
    cam = camera(footprint) if footprint is not None else None
    scene = WorldScene(dimensions=dims, projection="camera" if cam else "homography", camera=cam, objects=objects)
    return sel, scene


def run(people, *, meshes=None, **options):
    return offside_inputs(*build(people, **options), MOMENT, meshes)


def order(r) -> list[str]:
    return [o.key for o in r.opponents]


def mirrored(people):
    return [p.model_copy(update={"pitch_m": (L - p.pitch_m[0], W - p.pitch_m[1])}) for p in people]


KEEPER = person("keeper", 103, 1, "goalkeeper")
#: Listed in no useful order.
PEOPLE = [person("d80", 80, 1), KEEPER, person("a", 91, 0), person("d92", 92, 1), person("d88", 88, 1)]


# --- the attack -----------------------------------------------------------------


def test_the_attack_always_runs_towards_larger_x() -> None:
    right, left = AttackFrame("right", L, W), AttackFrame("left", L, W)
    assert (right.attack_x(100.0), right.goal_line_x_m) == (100.0, L)
    assert (left.attack_x(5.0), left.goal_line_x_m) == (100.0, 0.0)
    points = np.array([[5.0, 1.0, 10.0], [50.0, 0.0, 60.0]])
    turned = left.transform(points)
    np.testing.assert_allclose(turned[0], [100.0, 1.0, 58.0])
    np.testing.assert_allclose(left.transform(turned), points)
    # A turn, not a mirror image: handedness is kept.
    axes = left.transform(np.eye(3)) - left.transform(np.zeros((1, 3)))
    assert np.linalg.det(axes) == pytest.approx(1.0)


def test_choosing_the_team_changes_who_the_opponents_are() -> None:
    assert order(run(PEOPLE, team=0)) == ["keeper", "d92", "d88", "d80"]
    assert order(run(PEOPLE, team=1)) == ["a"]


def test_both_directions_give_the_same_answer() -> None:
    right = run(PEOPLE, ball=(85.0, 0.11, 30.0))
    left = run(mirrored(PEOPLE), direction="left", ball=(20.0, 0.11, 38.0))
    assert order(left) == order(right)
    assert left.second_last.attack_x_m == right.second_last.attack_x_m == 92.0
    assert left.ball.attack_x_m == pytest.approx(right.ball.attack_x_m)
    assert left.opponents[1].goal_side.world_m[0] == pytest.approx(13.0)  # the scene's own coordinates
    assert (left.attack.goal_line_x_m, left.attack.sign) == (0.0, -1)


def test_no_attack_chosen_yet() -> None:
    r = run([person("x", 80, None)], team=None, direction=None)
    assert r.attack is None and r.second_last is None and r.warnings == ["Choose the attacking team."]


def test_the_attacking_teams_goalkeeper_at_the_attacked_goal_is_pointed_out() -> None:
    r = run(PEOPLE, team=1)
    assert any("goalkeeper of the attacking team" in w for w in r.warnings)


def test_whether_the_goal_line_is_known() -> None:
    def known(end, direction="right"):
        dims = PitchDimensions(length=L, width=W)
        sel = compose(PEOPLE, dims, corrections=Corrections(team=0, direction=direction),
                      pitch=PitchKnowledge(length_known=False, width_known=True, anchor_end=end))
        return resolve_attack(sel)[0].goal_line_known
    assert known("right") and not known("left") and known("left", "left")


# --- eligible body parts -----------------------------------------------------------


def test_the_arms_vertices_are_left_out_of_the_body_models_mesh() -> None:
    keep = mhr_eligible()
    assert keep.shape == (MHR_VERTICES,) and (~keep).sum() == sum(b - a for a, b in MHR_ARMS) == 6300
    p = person("d", 90, 1)
    body = placed(p, {n: (0, 1, 0) for n in LANDMARKS}, mesh_offset=(0.0, 0.5, 0.0))
    v = np.tile([90.0, 1.0, 30.0], (MHR_VERTICES, 1))
    v[MHR_ARMS[2][0]] = [91.0, 1.0, 30.0]  # an outstretched hand
    v[0] = [90.4, 1.0, 30.0]
    e = eligible_body(body, v)
    assert e.source == "mesh" and e.points[:, 0].max() == pytest.approx(90.4)
    assert e.points[0, 1] == pytest.approx(1.5)  # where the scene moved the body
    # A mesh whose arms are not known is not used: the landmarks are.
    assert eligible_vertices(v[:100], "appearance") is None
    assert eligible_body(body, v[:100]).source == "joints"


def test_the_mannequins_upper_arm_counts_down_to_the_armpit() -> None:
    joints = np.zeros((len(LANDMARKS), 3))
    for i in range(len(LANDMARKS)):
        joints[i] = [0.0, 1.0 + 0.01 * i, 0.0]
    joints[INDEX["left_shoulder"]] = [0.2, 1.4, 0.0]
    joints[INDEX["left_elbow"]] = [0.5, 1.4, 0.0]
    joints[INDEX["left_wrist"]] = [0.8, 1.4, 0.0]
    v = mannequin.vertices(joints, np.zeros(len(LANDMARKS), bool), 1.8)
    e = eligible_vertices(v, "geometric")
    assert v[:, 0].max() > 0.8
    assert e[:, 0].max() == pytest.approx(0.2 + ARMPIT_FRACTION * 0.3, abs=0.005)


def test_an_outstretched_arm_does_not_play_anyone_onside_but_a_foot_does() -> None:
    joints = {"left_shoulder": (0.0, 1.4, 0), "left_wrist": (0.9, 1.4, 0), "left_ankle": (0.5, 0.1, 0),
              "left_heel": (0.55, 0.05, 0), "left_big_toe": (0.7, 0.02, 0), "left_hip": (0, 0.9, 0)}
    p = PEOPLE[3]
    r = run(PEOPLE, bodies={"d92": placed(p, joints, level="low")})
    o = r.opponent("d92")
    assert o.geometry == "joints" and o.attack_x_m == pytest.approx(92.7) and o.feet_attack_x_m == 92.0
    assert o.goal_side.part == "left foot" and o.goal_side.confidence == "low"
    assert any("a guess" in n for n in o.notes)


# --- the second-last opponent ---------------------------------------------------------


def test_opponents_are_ranked_by_position_not_by_list_order() -> None:
    r = run(PEOPLE)
    assert [o.rank for o in r.opponents] == [1, 2, 3, 4]
    s = r.second_last
    assert (s.status, s.key, s.attack_x_m, s.goal_distance_m) == ("identified", "d92", 92.0, 13.0)
    assert r.hidden.count == 0 and r.goal_side_in_view == 1.0 and s.close == []


def test_a_goalkeeper_who_has_come_forward_is_ranked_like_anyone() -> None:
    # Ahead of one defender: the keeper is the second-last.
    r = run([person("line", 104, 1), person("gk", 96, 1, "goalkeeper"), person("d", 90, 1), person("a", 95, 0)])
    assert r.second_last.key == "gk" and r.opponents[1].goalkeeper
    # Ahead of two: neither of the last two is the keeper.
    r = run([person("d1", 90, 1), person("d2", 95, 1), person("gk", 60, 1, "goalkeeper"), person("a", 92, 0)])
    assert r.second_last.key == "d1" and order(r) == ["d2", "d1", "gk"]


def test_a_body_part_can_change_who_is_second_last() -> None:
    lunge = placed(PEOPLE[4], {"left_heel": (4.3, 0.05, 0), "left_big_toe": (4.5, 0.02, 0)})
    assert run(PEOPLE).second_last.key == "d92"
    r = run(PEOPLE, bodies={"d88": lunge})
    assert r.second_last.key == "d88" and r.second_last.attack_x_m == pytest.approx(92.5)
    assert r.second_last.close == ["d92"]


def test_the_goalkeeper_out_of_the_frame() -> None:
    people = [p for p in PEOPLE if p.key != "keeper"]
    away = [(50.0, -5.0), (95.0, -5.0), (95.0, 73.0), (50.0, 73.0)]
    r = run(people, footprint=away)
    assert r.hidden.count == 1 and r.hidden.goal_in_view is False
    assert (r.second_last.status, r.second_last.key) == ("assumed", "d92")
    # The goal is in the frame: nobody is assumed, and the missing keeper is pointed out.
    r = run(people)
    assert r.hidden.count == 0 and r.second_last.key == "d88" and any("goalkeeper" in w for w in r.warnings)
    # What the user says stands, and the system's assumption is kept beside it.
    r = run(people, footprint=away, hidden=0)
    assert (r.second_last.status, r.second_last.key) == ("identified", "d88")
    assert r.hidden.source == "corrected" and r.hidden.automatic_count == 1
    assert run(people, footprint=away, hidden=1).second_last.status == "identified"
    assert run(people, footprint=away, hidden=2).second_last.status == "missing"
    # No full camera: it is not known what the frame shows.
    r = run(people, footprint=None)
    assert r.hidden.goal_in_view is None and r.second_last.status == "assumed"


def test_too_few_opponents() -> None:
    r = run([KEEPER, person("a", 90, 0)])
    assert r.second_last.status == "missing" and r.second_last.key is None and r.goal_side_in_view is None


def test_who_counts_as_an_opponent() -> None:
    people = [*PEOPLE, person("ref", 95, None, "referee"), person("nobody", 96, None),
              person("gk", 102, None, "goalkeeper"), person("own_gk", 3, None, "goalkeeper")]
    r = run(people)
    assert order(r) == ["keeper", "gk", "d92", "d88", "d80"]
    r = run(people, roles={"nobody": "defender", "d92": "attacker", "d80": None})
    assert order(r) == ["keeper", "gk", "nobody", "d88", "d80"]
    # In no team and nearer the goal line than the second-last: said, not guessed.
    r = run([*PEOPLE, person("nobody", 96, None)])
    assert r.second_last.key == "d92" and any(w.startswith("nobody is in no team") for w in r.warnings)


def test_people_off_the_pitch_are_left_out_unless_the_user_says_otherwise() -> None:
    steward, linesman = person("steward", 108, 1), person("linesman", 97, 1, z=-0.8)
    r = run([*PEOPLE, steward, linesman])
    assert r.off_pitch == ["steward", "linesman"] and r.second_last.key == "d92"
    assert sum("is left out" in w for w in r.warnings) == 2
    # A defender who has left the field counts as on the goal line.
    r = run([*PEOPLE, steward], roles={"steward": "defender"})
    o = r.opponent("steward")
    assert (o.rank, o.attack_x_m, o.goal_distance_m, o.beyond_goal_line) == (1, L, 0, True)
    assert o.goal_side.attack_x_m == 108.0 and r.second_last.key == "keeper"
    # On a line, or within the position's error of it: on the pitch.
    assert run([*PEOPLE, person("line", 105.4, 1)]).second_last.key == "keeper"
    # The goalkeeper in the goal counts.
    assert run([person("gk", 106, 1, "goalkeeper"), person("d", 90, 1)]).second_last.key == "d"


def test_only_known_lines_put_someone_off_the_pitch() -> None:
    wide = [*PEOPLE, person("wide", 97, 1, z=70)]
    def pitch(width_known):
        return PitchKnowledge(length_known=True, width_known=width_known, anchor_end=None)
    assert run(wide, pitch=pitch(True)).off_pitch == ["wide"]
    assert run(wide, pitch=pitch(False)).off_pitch == []
    # The other end's goal line is only assumed: nobody is beyond it.
    r = run([*PEOPLE, person("far", 108, 1)], pitch=PitchKnowledge(length_known=False, width_known=True, anchor_end="left"))
    assert r.off_pitch == [] and any("length is not known" in w for w in r.warnings)


# --- the ball -----------------------------------------------------------------------


def test_the_ball_on_the_same_axis() -> None:
    r = run(PEOPLE, ball=(95.0, BALL_RADIUS_M, 30.0), reading=ball_reading("ground", BALL_RADIUS_M))
    b = r.ball
    assert r.moment == MOMENT
    assert b.centre_attack_x_m == 95.0 and b.attack_x_m == pytest.approx(95.11)
    assert b.ahead_of_second_last_m == pytest.approx(3.11)  # the ball is the nearer to the goal line
    assert b.on_ground_attack_x_m == pytest.approx(95.0)
    b = run(PEOPLE, ball=(80.0, BALL_RADIUS_M, 30.0)).ball
    assert b.ahead_of_second_last_m == pytest.approx(-11.89)


def test_an_airborne_ball_is_where_its_height_puts_it() -> None:
    r = run(PEOPLE, ball=(80.0, 2.0, 30.0), reading=ball_reading("airborne", 2.0, 0.2))
    b = r.ball
    assert b.centre_attack_x_m == 80.0 and b.height_m == 2.0 and b.state == "airborne"
    # The camera is at x 52.5, 20 m up: the ray through the ball meets the
    # height of a ball on the ground further on.
    t = (20.0 - BALL_RADIUS_M) / (20.0 - 2.0)
    assert b.on_ground_attack_x_m == pytest.approx(52.5 + t * 27.5, abs=1e-3)
    assert b.sigma_m == pytest.approx(0.2 * 27.5 / 18.0, abs=1e-3)
    assert any("In the air, 2.00 m up" in n for n in b.notes)


def test_no_ball() -> None:
    r = run(PEOPLE)
    assert r.ball is None and any(w.startswith("No ball") for w in r.warnings) and r.second_last.key == "d92"

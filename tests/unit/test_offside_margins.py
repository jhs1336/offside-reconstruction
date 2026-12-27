"""The offside boundary, the attackers' margins and their uncertainty, on
hand-made scenes with known positions and known errors."""

from __future__ import annotations

import math
from dataclasses import replace

import numpy as np
import pytest

from backend.vision.calibration.camera_model.camera import look_at
from backend.vision.calibration.models import PitchKnowledge
from backend.vision.ground_positions.projection import GroundProjector
from backend.vision.offside import ErrorInputs, offside_inputs, offside_result, speed_along
from backend.vision.offside.body_parts import MHR_ARMS, MHR_VERTICES, arm_points
from backend.vision.offside.margins import classify
from backend.vision.offside.uncertainty import (
    CALIBRATION_SCALE, CONFIRMED_SCALE, RANGE_SIGMAS, Perturbation, ball_sigma_px, camera_shift, camera_variants, contact_sigma_frames, propagate,
)
from backend.vision.pose.landmarks import LANDMARKS
from tests.unit.test_offside import KEEPER, L, MOMENT, W, ball_reading, build, mirrored, person, placed

CAMERA = look_at(np.array([52.5, 15.0, 100.0]), np.array([90.0, 0.0, 35.0]), 3000.0, 1920, 1080)
PARAMETERS = ["log_focal", "rot_x", "rot_y", "rot_z", "centre_x", "centre_y", "centre_z"]
#: The second-last opponent is at 92 m.
DEFENCE = [KEEPER, person("d92", 92, 1), person("d80", 80, 1)]


def result(people, *, errors=ErrorInputs(), meshes=None, **options):
    options.setdefault("ball", (70.0, 0.11, 30.0))
    selection, scene = build(people, **options)
    return offside_result(offside_inputs(selection, scene, MOMENT, meshes), selection, scene, meshes, errors)


def attacker(r, key="a"):
    return next(a for a in r.attackers if a.key == key)


def sigma(a, source) -> float:
    return next(c.sigma_m for c in a.uncertainty.components if c.source == source)


# --- the boundary --------------------------------------------------------------------


def test_the_boundary_is_the_nearer_of_the_ball_and_the_second_last_opponent() -> None:
    line = result(DEFENCE).line
    assert (line.set_by, line.key, line.attack_x_m, line.world_x_m, line.goal_distance_m) == (
        "second_last_opponent", "d92", 92.0, 92.0, 13.0)
    line = result(DEFENCE, ball=(95.0, 0.11, 30.0)).line
    assert (line.set_by, line.key) == ("ball", None) and line.attack_x_m == pytest.approx(95.11)
    assert line.complete and (line.ball_attack_x_m, line.second_last_attack_x_m) == (pytest.approx(95.11), 92.0)


def test_an_attack_on_the_left_goal_gives_the_same_margins() -> None:
    people = [*DEFENCE, person("a", 92.4, 0, z=40)]
    right, left = result(people), result(mirrored(people), direction="left", ball=(35.0, 0.11, 38.0))
    assert left.line.attack_x_m == right.line.attack_x_m == 92.0
    assert left.line.world_x_m == pytest.approx(13.0)  # the plane in the scene
    assert attacker(left).margin_m == pytest.approx(attacker(right).margin_m) == pytest.approx(0.4)


def test_with_one_of_the_two_missing_the_boundary_is_only_a_lower_limit() -> None:
    ahead, behind = person("a", 99, 0), person("b", 80, 0)
    r = result([*DEFENCE, ahead, behind], ball=None)
    assert not r.line.complete and r.line.key == "d92" and r.cautions
    # The ball could be nearer the goal line than either: only being behind is certain.
    assert attacker(r, "a").classification == "indeterminate" and attacker(r, "a").chance_beyond is None
    assert attacker(r, "b").classification == "onside_position"
    r = result([KEEPER, ahead], hidden=0)
    assert r.line.set_by == "ball" and not r.line.complete
    assert result([ahead], ball=None).line is None


# --- the body ---------------------------------------------------------------------------


def test_the_most_forward_eligible_part_decides_and_the_arm_does_not() -> None:
    joints = {"nose": (0.35, 1.6, 0), "head_top": (0.3, 1.8, 0), "neck": (0.2, 1.5, 0), "pelvis": (0.0, 1.0, 0),
              "left_hip": (0.0, 0.95, 0), "left_knee": (0.1, 0.5, 0), "left_ankle": (-0.2, 0.1, 0),
              "left_shoulder": (0.2, 1.45, 0), "left_elbow": (0.5, 1.4, 0), "left_wrist": (0.8, 1.4, 0)}
    a = person("a", 91.8, 0)
    m = attacker(result([*DEFENCE, a], bodies={"a": placed(a, joints)}))
    # Their feet are behind the boundary; their head is beyond it.
    assert m.feet_margin_m == pytest.approx(-0.2)
    assert m.leading.point.part == "head" and m.margin_m == pytest.approx(0.15) and m.leading == m.parts[0]
    assert m.arm_beyond_m == pytest.approx(0.8 - 0.35)
    by_part = {p.point.part: p.margin_m for p in m.parts}
    assert by_part["left thigh"] == pytest.approx(-0.1) or by_part["left shin"] == pytest.approx(-0.1)
    assert [p.margin_m for p in m.parts] == sorted((p.margin_m for p in m.parts), reverse=True)


def test_every_eligible_vertex_is_compared() -> None:
    a = person("a", 91.8, 0)
    body = placed(a, {n: (0, 1, 0) for n in LANDMARKS})
    v = np.tile([91.8, 1.0, 30.0], (MHR_VERTICES, 1))
    v[MHR_ARMS[2][0]] = [93.0, 1.0, 30.0]
    v[7] = [92.12, 1.0, 30.0]
    m = attacker(result([*DEFENCE, a], bodies={"a": body}, meshes={"a": v}))
    assert m.geometry == "mesh" and m.points == MHR_VERTICES - 6300
    assert m.margin_m == pytest.approx(0.12) and m.arm_beyond_m == pytest.approx(0.88)
    assert len(arm_points(body, v)) == 6300


def test_who_is_measured() -> None:
    people = [*DEFENCE, person("a", 93, 0), person("passer", 70, 0), person("ref", 95, None, "referee"),
              person("other", 94, 0), person("photographer", 107.5, 0)]
    r = result(people, roles={"passer": "passer", "other": None})
    assert [m.key for m in r.attackers] == ["a"] and r.off_pitch == ["photographer"]
    assert [m.key for m in result(people, roles={"photographer": "attacker"}).attackers][0] == "photographer"


# --- what is said ----------------------------------------------------------------------------


def test_a_margin_within_its_uncertainty_is_indeterminate() -> None:
    assert classify(0.08, 0.15, True, "opponents")[0] == "indeterminate"
    assert classify(-0.08, 0.15, True, "opponents")[0] == "indeterminate"
    assert classify(0.16, 0.15, True, "opponents")[0] == "offside_position"
    assert classify(-0.16, 0.15, True, "opponents")[0] == "onside_position"
    # Level is not offside, and is never called so.
    assert classify(0.0, 0.0, True, "opponents")[0] == "indeterminate"
    assert classify(0.5, 0.15, False, "opponents")[0] == "indeterminate"
    assert classify(0.5, 0.15, True, "unsure")[0] == "indeterminate"
    assert classify(0.5, 0.15, True, "own")[0] == "onside_position"


def test_nobody_is_offside_in_their_own_half() -> None:
    people = [person("gk", 60, 1, "goalkeeper"), person("d", 30, 1)]
    r = result([*people, person("a", 45, 0)], ball=(20.0, 0.11, 30.0))
    a = attacker(r)
    assert a.margin_m > 0 and a.classification == "onside_position" and "own half" in a.explanation
    assert attacker(result([*people, person("a", 52.6, 0)], ball=(20.0, 0.11, 30.0))).classification == "indeterminate"
    # A length that is not known leaves the halfway line 45-60 m out.
    unknown = PitchKnowledge(length_known=False, width_known=True, anchor_end="right")
    a = attacker(result([*people, person("a", 55, 0)], ball=(20.0, 0.11, 30.0), pitch=unknown))
    assert a.classification == "indeterminate"


def test_the_parts_of_the_uncertainty_add_up() -> None:
    a = attacker(result([*DEFENCE, person("a", 93, 0)]))
    u = a.uncertainty
    assert u.sigma_m == pytest.approx(math.sqrt(sum(c.sigma_m ** 2 for c in u.components)), abs=1e-3)
    assert u.range_m == pytest.approx(RANGE_SIGMAS * u.sigma_m, abs=1e-3)
    assert {c.source for c in u.components} == {"pitch_calibration", "camera_model", "player_localization",
                                                "pose_estimation", "ball_localization", "contact_time"}
    # Both stand 0.1 m uncertain, and neither has a body.
    assert sigma(a, "player_localization") == pytest.approx(0.1 * math.sqrt(2), abs=1e-3)
    assert sigma(a, "pose_estimation") == pytest.approx(0.5 * math.sqrt(2), abs=1e-3)
    assert a.chance_beyond == pytest.approx(0.5 * (1 + math.erf(1 / u.sigma_m / math.sqrt(2))), abs=1e-3)


# --- the errors ---------------------------------------------------------------------------------


def test_propagation_makes_the_calculation_again() -> None:
    # The boundary is the larger of two: an error in the further one counts only once it passes the other.
    def margin(shifts):
        return 1.0 - max(0.0, -0.3 + shifts.get("b", 0.0))
    assert propagate(margin, [Perturbation("pose_estimation", {"b": 0.2})])["pose_estimation"] == 0
    assert propagate(margin, [Perturbation("pose_estimation", {"b": 0.5})])["pose_estimation"] == pytest.approx(0.2 / math.sqrt(2))


def calibrated(**sigmas) -> ErrorInputs:
    cov = np.diag([sigmas.get(n, 0.0) ** 2 for n in PARAMETERS])
    return ErrorInputs(projector=GroundProjector.of_camera(CAMERA), camera_parameters=PARAMETERS,
                       camera_covariance=cov.tolist())


def test_a_calibration_error_that_moves_everyone_alike_cancels() -> None:
    people = [*DEFENCE, person("a", 93, 0, z=60)]
    # The camera a metre along the pitch from where it was thought to be: everyone is, too.
    assert sigma(attacker(result(people, errors=calibrated(centre_x=1.0))), "pitch_calibration") == pytest.approx(0, abs=1e-6)
    # The camera turned: the lines across the pitch turn with it, which separates people far apart across it.
    far = sigma(attacker(result(people, errors=calibrated(rot_z=0.002))), "pitch_calibration")
    near = sigma(attacker(result([*DEFENCE, person("a", 93, 0, z=32)], errors=calibrated(rot_z=0.002))), "pitch_calibration")
    assert far > 5 * near > 0


def test_the_cameras_covariance_moves_points_as_refitting_would() -> None:
    [(plus, minus)] = camera_variants(CAMERA, PARAMETERS, calibrated(centre_y=0.5).camera_covariance)
    assert {round(plus.centre[1], 6), round(minus.centre[1], 6)} == {14.5, 15.5}
    p = np.array([[90.0, 1.8, 40.0]])
    ground, height = camera_shift(CAMERA, plus, p)
    seen = plus.to_plane(CAMERA.project(p)[0], 1.8)[0, 0]
    assert ground[0] + height[0] == pytest.approx(seen - 90.0)
    a = attacker(result([*DEFENCE, person("a", 93, 0, z=60)], errors=calibrated(centre_y=0.5)))
    moved = [camera_shift(CAMERA, c, np.array([[93.0, 0, 60.0], [92.0, 0, 30.0]]))[0] for c in (plus, minus)]
    expected = CALIBRATION_SCALE * abs((moved[0][0] - moved[0][1]) - (moved[1][0] - moved[1][1])) / 2
    assert sigma(a, "pitch_calibration") == pytest.approx(expected, abs=2e-3)


def test_a_confirmed_pitch_is_as_sure_as_ones_whose_lines_fit() -> None:
    people = [*DEFENCE, person("a", 93, 0, z=60)]
    errors = calibrated(rot_z=0.002)
    before, after = attacker(result(people, errors=errors)), attacker(result(people, errors=replace(errors, pitch_confirmed=True)))
    assert sigma(after, "pitch_calibration") == pytest.approx(sigma(before, "pitch_calibration") * CONFIRMED_SCALE / CALIBRATION_SCALE, abs=2e-4)
    assert after.margin_m == before.margin_m and after.uncertainty.range_m < before.uncertainty.range_m
    # Measured on automatic ones only.
    by_hand = replace(errors, calibrated_automatically=False)
    assert attacker(result(people, errors=replace(by_hand, pitch_confirmed=True))).uncertainty == attacker(result(people, errors=by_hand)).uncertainty


def test_a_camera_that_leaves_its_own_lines_is_as_wrong_as_they_are_apart() -> None:
    people = [*DEFENCE, person("a", 93, 0, z=60)]
    turned = look_at(np.array([52.5, 15.0, 100.0]), np.array([90.4, 0.0, 35.0]), 3000.0, 1920, 1080)
    errors = replace(calibrated(rot_z=0.0005), own_lines=GroundProjector.of_homography(turned.ground_homography(), 0.0, 1920, 1080))
    apart = [turned.to_plane(CAMERA.project(np.array([p]))[0], 0.0)[0, 0] - p[0] for p in ([93.0, 0, 60.0], [92.0, 0, 30.0])]
    a = attacker(result(people, errors=errors))
    assert sigma(a, "pitch_calibration") == pytest.approx(abs(apart[0] - apart[1]), abs=5e-3)
    # The drawn lines are the pitch's own: that they fit says nothing of the camera.
    confirmed = attacker(result(people, errors=replace(errors, pitch_confirmed=True)))
    assert sigma(confirmed, "pitch_calibration") == pytest.approx(sigma(a, "pitch_calibration"), abs=2e-3)


def test_a_badly_known_camera_is_never_taken_for_a_good_one() -> None:
    people = [*DEFENCE, person("a", 93, 0, z=60)]
    good = attacker(result(people, errors=calibrated(rot_x=0.001, rot_z=0.001, centre_y=0.3)))
    # One sigma of tilt puts most of the pitch above the horizon.
    bad = attacker(result(people, errors=calibrated(rot_x=0.3, rot_z=0.1, centre_y=10.0)))
    assert math.isfinite(bad.uncertainty.sigma_m) and bad.uncertainty.sigma_m > 5 * good.uncertainty.sigma_m
    assert bad.classification == "indeterminate"
    # A calibration that failed: its errors reach the horizon even over a small step.
    failed = attacker(result(people, errors=calibrated(rot_x=30.0)))
    assert failed.uncertainty.sigma_m > 10 and failed.classification == "indeterminate"
    # No covariance at all: what an automatic calibration is typically wrong by.
    none = attacker(result(people, errors=ErrorInputs(projector=GroundProjector.of_camera(CAMERA))))
    assert sigma(none, "pitch_calibration") == pytest.approx(0.0045 * 30, abs=1e-3)


def test_the_contact_moment_matters_by_how_fast_the_two_separate() -> None:
    people = [*DEFENCE, person("a", 93, 0)]

    def timing(a_speed, d_speed):
        speeds = {"a": a_speed, "d92": d_speed, "d80": 0.0, "keeper": 0.0}
        return attacker(result(people, errors=ErrorInputs(speeds=speeds)))
    dt = contact_sigma_frames(False) * 0.04
    together, apart = timing(5.0, 5.0), timing(5.0, -3.0)
    assert sigma(together, "contact_time") == pytest.approx(0, abs=1e-6) and together.uncertainty.rate_m_s == 0
    assert sigma(apart, "contact_time") == pytest.approx(8 * dt, abs=1e-3) and apart.uncertainty.rate_m_s == 8
    # Another frame may be the one.
    assert contact_sigma_frames(False, 1.5) == pytest.approx(math.hypot(contact_sigma_frames(False), 1.5))
    # Without tracks, a usual speed for each.
    assert sigma(attacker(result(people)), "contact_time") == pytest.approx(2 * dt * math.sqrt(2), abs=1e-3)


def test_the_balls_errors_count_only_where_the_ball_sets_the_boundary() -> None:
    errors = ErrorInputs(projector=GroundProjector.of_camera(CAMERA))
    people = [*DEFENCE, person("a", 93, 0)]
    reading, roles = ball_reading("airborne", 2.0, 0.3), {"a": "attacker"}
    behind = attacker(result(people, ball=(70.0, 2.0, 30.0), reading=reading, errors=errors, roles=roles))
    ahead = attacker(result(people, ball=(95.0, 2.0, 30.0), reading=reading, errors=errors, roles=roles))
    assert sigma(behind, "ball_localization") == 0
    # 0.3 m of height, 42.5 m along the pitch from a camera 18 m above it.
    assert sigma(ahead, "ball_localization") >= 0.3 * 42.5 / 18 - 1e-3
    assert ahead.uncertainty.rate_m_s is None
    # A ball the track is unsure of, until the user says that it is there; never surer than one that is seen.
    assert ball_sigma_px(1080) == ball_sigma_px(1080, 0.5) == 1.6 and ball_sigma_px(720, 6.0) == 6.0
    unsure = attacker(result(people, ball=(95.0, 2.0, 30.0), reading=reading, errors=replace(errors, ball_px=12.0), roles=roles))
    seen = attacker(result(people, ball=(95.0, 2.0, 30.0), reading=reading, errors=replace(errors, ball_px=1.0), roles=roles))
    assert sigma(unsure, "ball_localization") >= sigma(ahead, "ball_localization") == sigma(seen, "ball_localization")


def test_speed_from_tracked_positions() -> None:
    t = np.arange(0, 1, 0.04)
    assert speed_along(t, 80 + 3 * t, 0.48) == pytest.approx(3)
    assert speed_along(t, 80 + 3 * t, 0.0) is None and speed_along(t[:3], t[:3], 0.04) is None
    assert W == 68 and L == 105

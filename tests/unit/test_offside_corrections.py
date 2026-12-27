"""The user's corrections of the offside calculation, on hand-made scenes
with known positions: what each replaces, and that none of them makes the
result more certain."""

from __future__ import annotations

import numpy as np
import pytest

from backend.vision.calibration.camera_model.camera import look_at
from backend.vision.offside import (
    ErrorInputs, MeasuredPart, OffsideCorrections, marked_point, offside_inputs, offside_result, on_the_body,
)
from tests.unit.test_offside import KEEPER, L, MOMENT, build, mirrored, person, placed
from tests.unit.test_offside_margins import DEFENCE, attacker, sigma

CAMERA = look_at(np.array([52.5, 15.0, 100.0]), np.array([90.0, 0.0, 35.0]), 3000.0, 1920, 1080)
JOINTS = {"nose": (0.35, 1.6, 0), "head_top": (0.3, 1.8, 0), "neck": (0.2, 1.5, 0), "pelvis": (0.0, 1.0, 0),
          "left_ankle": (-0.2, 0.1, 0), "left_heel": (-0.25, 0.05, 0), "left_big_toe": (-0.1, 0.02, 0)}


def run(people, *, errors=ErrorInputs(), second_last=None, parts=None, boundary=None, camera=CAMERA, counted=None,
        **options):
    options.setdefault("ball", (70.0, 0.11, 30.0))
    selection, scene = build(people, **options)
    c = OffsideCorrections(second_last=second_last, counted=counted or {}, parts=parts or {}, boundary_x_m=boundary, camera=camera)
    inputs = offside_inputs(selection, scene, MOMENT, None, c)
    return inputs, offside_result(inputs, selection, scene, None, errors, c)


# --- the second-last opponent -----------------------------------------------------------


def test_the_named_opponent_sets_the_line_whatever_the_order() -> None:
    people = [*DEFENCE, person("a", 85, 0)]
    before = run(people)
    inputs, r = run(people, second_last="d80")
    assert before[0].second_last.key == "d92" and before[1].line.attack_x_m == 92
    assert (inputs.second_last.status, inputs.second_last.key) == ("chosen", "d80")
    assert "d92" in inputs.second_last.reason
    assert r.line.attack_x_m == 80 and attacker(r).margin_m == pytest.approx(5)
    # The ranking itself is kept.
    assert [o.key for o in inputs.opponents] == ["keeper", "d92", "d80"]


def test_a_named_opponent_keeps_only_their_own_errors() -> None:
    # Two defenders side by side: the order could be wrong, a name cannot; their own place still can.
    people = [KEEPER, person("d92", 92, 1), person("d91", 91.95, 1), person("a", 93, 0)]
    a = attacker(run(people, second_last="d91")[1])
    alone = attacker(run([KEEPER, person("d91", 91.95, 1), person("a", 93, 0)])[1])
    assert a.uncertainty.sigma_m == pytest.approx(alone.uncertainty.sigma_m, abs=1e-3)


def test_an_opponent_off_the_pitch_with_leave_does_not_count() -> None:
    people = [*DEFENCE, person("a", 85, 0)]
    inputs, r = run(people, counted={"d92": False})
    assert [o.key for o in inputs.opponents] == ["keeper", "d80"] and inputs.not_counted == ["d92"]
    assert inputs.second_last.key == "d80" and r.line.attack_x_m == 80 and attacker(r).margin_m == pytest.approx(5)
    # The goalkeeper left out is seen: nobody else is taken to be out of view for them.
    inputs, _ = run(people, counted={"keeper": False})
    assert inputs.hidden.count == 0 and inputs.second_last.key == "d80"
    # Only opponents can be left out: an attacker is measured all the same.
    inputs, r = run(people, counted={"a": False})
    assert inputs.not_counted == [] and attacker(r).margin_m == pytest.approx(-7)


def test_an_opponent_who_left_the_pitch_without_leave_counts_on_the_line() -> None:
    people = [*DEFENCE, person("gone", 108, 1), person("wide", 95, 1, z=70), person("a", 93, 0)]
    before, _ = run(people)
    assert before.off_pitch == ["gone", "wide"] and before.second_last.key == "d92"
    after, r = run(people, counted={"gone": True})
    assert after.off_pitch == ["wide"] and after.opponent("gone").attack_x_m == L
    assert after.second_last.key == "keeper" and attacker(r).classification == "onside_position"
    # Over the touchline: as far from the goal line as they are.
    wide, r = run(people, counted={"wide": True})
    assert wide.second_last.key == "wide" and r.line.attack_x_m == 95


def test_a_name_that_is_no_opponent_now_is_not_used_and_said() -> None:
    inputs, r = run([*DEFENCE, person("a", 93, 0)], second_last="a")
    assert inputs.second_last.key == "d92" and r.line.attack_x_m == 92
    assert any("a, is not an opponent" in w for w in inputs.warnings)


# --- the body part ------------------------------------------------------------------------


def test_a_chosen_part_is_measured_instead_of_the_most_forward() -> None:
    a = person("a", 91.8, 0)
    bodies = {"a": placed(a, JOINTS)}
    head = attacker(run([*DEFENCE, a], bodies=bodies)[1])
    foot = attacker(run([*DEFENCE, a], bodies=bodies, parts={"a": MeasuredPart("left foot")})[1])
    assert head.leading.point.part == "head" and head.leading.point.origin == "reconstructed"
    assert foot.leading.point.part == "left foot" and foot.leading.point.origin == "chosen"
    assert foot.margin_m == pytest.approx(-0.3) and foot.leading == foot.parts[0]
    # Each part once, and the head's margin still there to compare with.
    assert len({p.point.part for p in foot.parts}) == len(foot.parts)
    assert next(p for p in foot.parts if p.point.part == "head").margin_m == head.margin_m
    assert "45 cm further forward" in foot.notes[0]


def test_a_chosen_part_of_an_opponent_moves_the_line() -> None:
    d = person("d92", 92, 1)
    people, bodies = [KEEPER, d, person("a", 93, 0)], {"d92": placed(d, JOINTS)}
    assert run(people, bodies=bodies)[1].line.attack_x_m == pytest.approx(92.35)
    inputs, r = run(people, bodies=bodies, parts={"d92": MeasuredPart("left foot")})
    assert r.line.attack_x_m == pytest.approx(91.9) and inputs.second_last.attack_x_m == pytest.approx(91.9)


def test_a_part_the_scene_does_not_have_is_not_used_and_said() -> None:
    a = person("a", 91.8, 0)
    m = attacker(run([*DEFENCE, a], parts={"a": MeasuredPart("head")})[1])
    assert m.leading.point.part == "ground position" and "no 3D body" in m.notes[0]
    m = attacker(run([*DEFENCE, a], bodies={"a": placed(a, JOINTS)}, parts={"a": MeasuredPart("right foot")})[1])
    assert m.leading.point.part == "head" and "no right foot" in m.notes[0]


def test_a_mark_on_the_frame_is_placed_at_the_persons_depth() -> None:
    toe = np.array([92.3, 0.05, 30.0])
    image = CAMERA.project(toe[None])[0][0]
    # From the depth of the feet, which are not at the toe: across the view it moves, along it not.
    p = marked_point(CAMERA, tuple(image), (91.8, 0.0, 30.0))
    view = (np.array([91.8, 0, 30.0]) - CAMERA.centre) * [1, 0, 1]
    assert (p - [91.8, 0, 30.0]) @ view == pytest.approx(0, abs=1e-6)
    np.testing.assert_allclose(CAMERA.project(p[None])[0][0], image, atol=1e-6)
    # Marked at its own depth, it is exact.
    np.testing.assert_allclose(marked_point(CAMERA, tuple(image), toe), toe, atol=1e-6)
    # Below the pitch at that depth: on the pitch.
    low = CAMERA.project(np.array([[91.8, 0.0, 30.5]]))[0][0]
    assert marked_point(CAMERA, tuple(low), (91.8, 0.0, 30.0))[1] == pytest.approx(0, abs=1e-9)
    assert on_the_body(p, (91.8, 30.0)) and not on_the_body(p, (85.0, 30.0))


def test_a_marked_part_is_used_with_or_without_a_body() -> None:
    a = person("a", 91.8, 0)
    image = tuple(CAMERA.project(np.array([[92.3, 1.2, 30.0]]))[0][0])
    wanted = {"a": MeasuredPart("torso", image)}
    plain = attacker(run([*DEFENCE, a], parts=wanted)[1])
    assert plain.leading.point.origin == "marked" and plain.leading.point.world_m[1] == pytest.approx(1.2, abs=0.05)
    # The mark lies in the plane facing the camera, so off the toe's exact x by its depth from the feet.
    assert plain.margin_m == pytest.approx(0.3, abs=0.2) and [p.point.part for p in plain.parts] == ["torso"]
    # Without a body, marking the part says more than not knowing how far they reach (0.5 m) ...
    assert plain.sigma_pose_m < 0.5
    # ... with a well-seen body, it is never called more certain than the reconstruction.
    bodies = {"a": placed(a, JOINTS)}
    head = tuple(CAMERA.project(np.array([[92.15, 1.6, 30.0]]))[0][0])
    seen, marked = (attacker(run([*DEFENCE, a], bodies=bodies, parts=p)[1]) for p in ({}, {"a": MeasuredPart("head", head)}))
    assert marked.margin_m == pytest.approx(seen.margin_m, abs=1e-3)
    assert marked.sigma_pose_m >= POSE_FLOOR * 1.8
    # Marked somewhere they are not: the reconstruction's own point, and why.
    far = tuple(CAMERA.project(np.array([[80.0, 1.2, 30.0]]))[0][0])
    m = attacker(run([*DEFENCE, a], bodies=bodies, parts={"a": MeasuredPart("head", far)})[1])
    assert m.margin_m == seen.margin_m and "too far" in m.notes[0]


#: Two-way error of a medium landmark, as a share of the stature.
POSE_FLOOR = 0.036


# --- the boundary -----------------------------------------------------------------------------


def test_a_boundary_moved_by_hand_shifts_the_margins_and_keeps_the_uncertainty() -> None:
    people = [*DEFENCE, person("a", 93, 0)]
    _, auto = run(people)
    _, mine = run(people, boundary=92.4)
    assert (mine.line.set_by, mine.line.key, mine.line.world_x_m) == ("user", None, 92.4)
    assert mine.line.moved_m == pytest.approx(0.4) and "0.40 m nearer" in mine.line.reason
    a, b = attacker(auto), attacker(mine)
    assert b.margin_m == pytest.approx(a.margin_m - 0.4)
    assert b.uncertainty.sigma_m == pytest.approx(a.uncertainty.sigma_m, abs=1e-3)
    assert any("not more certain" in c for c in mine.cautions)


def test_a_boundary_moved_in_an_attack_on_the_left_goal() -> None:
    people = [*DEFENCE, person("a", 93, 0)]
    _, r = run(mirrored(people), direction="left", ball=(35.0, 0.11, 38.0), boundary=L - 92.4)
    assert r.line.moved_m == pytest.approx(0.4) and r.line.world_x_m == pytest.approx(12.6)
    assert attacker(r).margin_m == pytest.approx(0.6)


def test_a_boundary_with_nothing_to_compare_it_with() -> None:
    _, r = run([person("a", 93, 0)], ball=None, boundary=92.0)
    a = attacker(r)
    assert r.line.moved_m is None and r.line.complete and a.margin_m == pytest.approx(1.0)
    # Theirs, and half a metre for a line put there by eye.
    assert sigma(a, "player_localization") == pytest.approx(np.hypot(0.1, 0.5), abs=1e-3)


def test_corrections_together() -> None:
    a = person("a", 91.8, 0)
    _, r = run([*DEFENCE, a], bodies={"a": placed(a, JOINTS)}, second_last="d80", boundary=81.0,
               parts={"a": MeasuredPart("left foot")})
    assert r.line.moved_m == pytest.approx(1.0) and attacker(r).margin_m == pytest.approx(91.7 - 81.0)

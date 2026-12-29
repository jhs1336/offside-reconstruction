"""No verdict where the answer rests on something nobody has settled, and the
verdict as it was where it does not: on hand-made scenes."""

from __future__ import annotations

import numpy as np
import pytest

from backend.vision.calibration.models import PitchKnowledge
from backend.vision.offside import ErrorInputs, Unfound, offside_inputs, offside_result, with_doubts
from backend.vision.selection import compose
from tests.unit.test_offside import KEEPER, MOMENT, ball_reading, build, person

#: The second-last opponent is at 92 m, and the passer at the ball.
DEFENCE = [KEEPER, person("d92", 92, 1), person("d80", 80, 1)]
PASSER = person("p", 70, 0)
BEYOND, BEHIND = person("beyond", 97, 0), person("behind", 85, 0)
PEOPLE = [*DEFENCE, PASSER, BEYOND, BEHIND]
GROUND = ball_reading("ground", 0.11)


def answer(people=PEOPLE, *, errors=ErrorInputs(), suggested=False, **options):
    options = {"ball": (70.0, 0.11, 30.0), "reading": GROUND, **options}
    selection, scene = build(people, **options)
    if suggested:  # nobody has said who attacks
        selection = compose(selection.people, selection.dimensions, ball=selection.ball)
    inputs = offside_inputs(selection, scene, MOMENT)
    return with_doubts(inputs, offside_result(inputs, selection, scene, None, errors), selection, scene, None, errors)


def said(r) -> dict[str, str]:
    # Without a ball nobody passes it, and "p" is an attacker like any other.
    return {a.key: a.classification.removesuffix("_position") for a in r.attackers if a.key != "p"}


def codes(r, key) -> list[str]:
    return [d.code for d in next(a for a in r.attackers if a.key == key).doubts]


def unsure(p, **changes):
    return p.model_copy(update={"team_uncertain": True, **changes})


def test_nothing_is_withheld_where_everything_is_settled() -> None:
    for r in (answer(), answer(suggested=True)):
        assert said(r) == {"beyond": "offside", "behind": "onside"} and r.doubts == []
        assert all(a.doubts == [] and a.chance_beyond is not None for a in r.attackers)


@pytest.mark.parametrize("pitch", ["unchecked", "poor", "thin"])
def test_marks_that_nothing_checks_or_that_disagree_allow_no_verdict(pitch) -> None:
    r = answer(errors=ErrorInputs(pitch=pitch))
    assert said(r) == {"beyond": "indeterminate", "behind": "indeterminate"}
    assert codes(r, "beyond") == [f"pitch_{pitch}"] and r.attackers[0].chance_beyond is None
    # What was measured is still given.
    assert r.attackers[0].margin_m == answer().attackers[0].margin_m


@pytest.mark.parametrize("pitch", ["low", "apart"])
def test_a_doubtful_automatic_pitch_is_only_pointed_out(pitch) -> None:
    r = answer(errors=ErrorInputs(pitch=pitch))
    assert said(r) == {"beyond": "offside", "behind": "onside"}
    assert [(d.code, d.withholds) for d in r.doubts] == [(f"pitch_{pitch}", "none")] and codes(r, "beyond") == []


def test_what_could_only_be_nearer_the_goal_withholds_an_offside_position_alone() -> None:
    r = answer(ball=None)
    assert said(r) == {"beyond": "indeterminate", "behind": "onside"} and codes(r, "beyond") == ["no_ball"]
    # The keeper is in view, and most of what is behind the line is not.
    r = answer(footprint=[(0, 0), (93, 0), (93, 68), (0, 68)])
    assert said(r) == {"beyond": "indeterminate", "behind": "onside"} and codes(r, "beyond") == ["unseen"]
    assert said(answer(footprint=[(0, 0), (93, 0), (93, 68), (0, 68)], hidden=0))["beyond"] == "offside"
    r = answer([KEEPER, PASSER, BEYOND, person("back", 60, 0)])
    assert codes(r, "beyond") == ["no_second_last"] and said(r)["back"] == "onside"


def test_another_defender_who_may_be_out_of_view_with_the_keeper_is_only_pointed_out() -> None:
    people = [p for p in PEOPLE if p.key != "keeper"]

    def seen_to(x: float, **options):
        return answer(people, footprint=[(0, 0), (x, 0), (x, 68), (0, 68)], **options)

    r = seen_to(94)  # 2 of the 13 m behind the line
    assert said(r) == {"beyond": "offside", "behind": "onside"} and codes(r, "beyond") == []
    assert [(d.code, d.key, d.withholds) for d in r.doubts] == [("unseen_more", "d92", "none")]
    assert r.attackers[0].chance_beyond is not None
    # More of it in view, or the user has looked.
    assert seen_to(97).doubts == []
    only_the_keeper = seen_to(94, hidden=1)
    assert only_the_keeper.doubts == [] and said(only_the_keeper) == said(r)
    # One more: the second-last opponent is out of view too.
    assert codes(seen_to(94, hidden=2), "beyond") == ["no_second_last"]


def test_a_ball_whose_height_nothing_can_tell() -> None:
    assert codes(answer(reading=None), "beyond") == ["no_ball_height"] and said(answer(reading=None))["behind"] == "onside"
    # Where it sets the line, that could be on either side.
    r = answer([*DEFENCE, person("p", 93, 0), BEYOND, BEHIND], ball=(93.0, 0.11, 30.0), reading=None)
    assert said(r) == {"beyond": "indeterminate", "behind": "indeterminate"}


def test_who_attacks_must_not_be_a_guess() -> None:
    far = person("p", 60, 0)
    r = answer([*DEFENCE, far, BEYOND, BEHIND], suggested=True)
    assert {d.code for d in r.doubts} == {"attack_guessed"} and set(said(r).values()) == {"indeterminate"}
    # The user says who attacks.
    assert set(said(answer([*DEFENCE, far, BEYOND, BEHIND])).values()) == {"offside", "onside"}
    r = answer([*PEOPLE, person("rival", 70.1, 1)], suggested=True)
    assert {d.code for d in r.doubts} == {"attack_contested"}
    r = answer([*DEFENCE, unsure(PASSER), BEYOND, BEHIND], suggested=True)
    assert [(d.code, d.key) for d in r.doubts] == [("attack_passer", "p")]
    assert answer([*DEFENCE, unsure(PASSER, confirmed="said"), BEYOND, BEHIND], suggested=True).doubts == []


def test_the_attackers_own_keeper_at_the_goal_they_attack() -> None:
    odd = [person("theirs", 104, 0, "goalkeeper"), *PEOPLE]
    selection, scene = build(odd, ball=(70.0, 0.11, 30.0), reading=GROUND)
    selection = selection.model_copy(update={"attack": selection.attack.model_copy(update={"direction_source": "automatic"})})
    inputs = offside_inputs(selection, scene, MOMENT)
    r = with_doubts(inputs, offside_result(inputs, selection, scene), selection, scene)
    assert "attack_contradicted" in {d.code for d in r.doubts} and set(said(r).values()) == {"indeterminate"}
    # Both set by the user: a keeper who came forward.
    assert answer(odd).doubts == []


def test_a_close_call_between_the_teams_withholds_only_what_it_would_change() -> None:
    # The second-last opponent: in the other team, the line is at 80 m, and "behind" is beyond it.
    r = answer([KEEPER, unsure(DEFENCE[1]), DEFENCE[2], PASSER, BEYOND, BEHIND])
    assert said(r) == {"beyond": "offside", "behind": "indeterminate"}
    assert [(d.code, d.key) for d in r.attackers[1].doubts] == [("team", "d92")]
    # Someone far from it changes nothing.
    assert said(answer([*DEFENCE, unsure(person("d50", 50, 1)), PASSER, BEYOND, BEHIND]))["behind"] == "onside"
    # In the attacker's own case there is no verdict on them, and it stands for the others.
    r = answer([*DEFENCE, PASSER, BEYOND, unsure(BEHIND)])
    assert said(r) == {"beyond": "offside", "behind": "indeterminate"}
    # Said by the user, it is settled.
    assert said(answer([KEEPER, unsure(DEFENCE[1], team_source="corrected"), DEFENCE[2], PASSER, BEYOND, BEHIND]))["behind"] == "onside"


def test_someone_in_neither_team_who_would_move_the_line() -> None:
    nobodys = person("x", 98, None)
    r = answer([*PEOPLE, nobodys])
    # As an opponent they would be the last but one, ahead of "beyond".
    assert said(r) == {"beyond": "indeterminate", "behind": "onside"} and codes(r, "beyond") == ["team"]
    assert said(answer([*PEOPLE, nobodys.model_copy(update={"origin": "manual", "team_source": "corrected"})]))["beyond"] == "indeterminate"
    assert said(answer([*PEOPLE, nobodys.model_copy(update={"team_source": "corrected"})]))["beyond"] == "offside"


def test_an_unknown_halfway_line_and_a_pitch_that_failed() -> None:
    people = [person("gk", 103, 1, "goalkeeper"), person("d", 48, 1), person("p", 30, 0), person("a", 53, 0)]
    r = answer(people, ball=(30.0, 0.11, 30.0), pitch=PitchKnowledge(length_known=False, width_known=True, anchor_end="right"), hidden=0)
    assert said(r)["a"] == "indeterminate" and codes(r, "a") == ["own_half"]

    from backend.vision.calibration.camera_model.camera import look_at
    from backend.vision.ground_positions.projection import GroundProjector

    camera = look_at(np.array([52.5, 15.0, 100.0]), np.array([90.0, 0.0, 35.0]), 3000.0, 1920, 1080)
    names = ["log_focal", "rot_x", "rot_y", "rot_z", "centre_x", "centre_y", "centre_z"]
    lost = ErrorInputs(projector=GroundProjector.of_camera(camera), camera_parameters=names,
                       camera_covariance=(np.eye(7) * 1e12).tolist())
    r = answer(errors=lost)
    assert "pitch_failed" in codes(r, "beyond") and set(said(r).values()) == {"indeterminate"}


def test_a_range_too_wide_to_tell_is_not_called_a_close_call() -> None:
    # Nobody has a body: ±1.4 m. Within it, that is no close call; well beyond or behind it, it is an answer.
    near = person("near", 92.5, 0)
    r = answer([*PEOPLE, near])
    wide = next(a for a in r.attackers if a.key == "near")
    assert wide.uncertainty.range_m > 1 and said(r) == {"beyond": "offside", "near": "indeterminate", "behind": "onside"}
    (doubt,) = wide.doubts
    assert (doubt.code, doubt.source, doubt.key) == ("too_coarse", "pose_estimation", "near")
    assert "near and d92 are measured without a 3D body" in doubt.text and wide.chance_beyond is None
    # Where they stand is what is least known: it is about whoever that is.
    lost = near.model_copy(update={"uncertainty_m": 3.0})
    selection, scene = build([*PEOPLE, lost], ball=(70.0, 0.11, 30.0), reading=GROUND)
    scene = scene.model_copy(update={"objects": [o.model_copy(update={"uncertainty_m": 3.0}) if o.key == "near" else o for o in scene.objects]})
    inputs = offside_inputs(selection, scene, MOMENT)
    r = with_doubts(inputs, offside_result(inputs, selection, scene), selection, scene)
    doubt = next(d for a in r.attackers if a.key == "near" for d in a.doubts)
    assert (doubt.source, doubt.key) == ("player_localization", "near") and "where near stands" in doubt.text


def test_a_line_put_there_by_the_user_is_not_doubted_for_what_it_replaces() -> None:
    from backend.vision.offside import OffsideCorrections

    selection, scene = build(PEOPLE, ball=None)
    mine = OffsideCorrections(boundary_x_m=90.0)
    inputs = offside_inputs(selection, scene, MOMENT, None, mine)
    r = with_doubts(inputs, offside_result(inputs, selection, scene, None, ErrorInputs(), mine), selection, scene, None,
                    ErrorInputs(), mine)
    assert r.doubts == [] and said(r) == {"beyond": "offside", "behind": "onside"}


def test_a_barely_seen_ball_withholds_every_verdict_only_when_the_line_is_at_it() -> None:
    def with_faint(at, source="automatic"):
        selection, scene = build(PEOPLE, ball=at, reading=GROUND)
        ball = selection.ball.model_copy(update={"origin": "scan", "faint": True, "source": source})
        selection = selection.model_copy(update={"ball": ball})
        inputs = offside_inputs(selection, scene, MOMENT)
        return with_doubts(inputs, offside_result(inputs, selection, scene, None, ErrorInputs()), selection, scene)

    away = with_faint((70.0, 0.11, 30.0))
    assert [(d.code, d.withholds) for d in away.doubts] == [("faint_ball", "none")] and said(away) == said(answer())
    at_line = with_faint((95.0, 0.11, 60.0))
    assert at_line.line.set_by == "ball" and "faint_ball" in codes(at_line, "beyond")
    assert said(at_line)["beyond"] == "indeterminate"
    # Once the user has said it is right, it is as good as any.
    assert not with_faint((95.0, 0.11, 60.0), "corrected").doubts


def test_someone_the_frames_around_show_withholds_what_they_would_change() -> None:
    def with_them(x: float, team: int | None = 1, people=PEOPLE, **options):
        selection, scene = build(people, ball=(70.0, 0.11, 30.0), reading=GROUND, **options)
        inputs = offside_inputs(selection, scene, MOMENT)
        return with_doubts(inputs, offside_result(inputs, selection, scene), selection, scene,
                           unfound=[Unfound("miss_7", (x, 30.0), team)])

    # Nearer the goal than the line, and than "beyond": the line would be at them.
    r = with_them(99)
    assert said(r) == {"beyond": "indeterminate", "behind": "onside"}
    assert [(d.code, d.key) for d in r.attackers[0].doubts] == [("missing_person", "miss_7")]
    assert said(with_them(99, None))["beyond"] == "indeterminate"
    # A team-mate, or someone who leaves "beyond" clearly beyond the line, changes nothing.
    for r in (with_them(99, 0), with_them(60), with_them(92.5)):
        assert said(r) == {"beyond": "offside", "behind": "onside"}

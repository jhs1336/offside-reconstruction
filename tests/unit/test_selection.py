"""Offside selection: the system's suggestion (passer, direction, attacking
team, relevant defenders, attackers) and the user's corrections on top."""

from __future__ import annotations

import pytest

from backend.vision.calibration.models import PitchDimensions
from backend.vision.selection import Corrections, Fixed, ScenePerson, compose, depth_of, suggest

L = 105.0


def person(key: str, x: float, z: float = 34.0, team=0, cls: str = "player") -> ScenePerson:
    return ScenePerson(key=key, origin="detection", class_name=cls, team=team, image=(0.0, 0.0), pitch_m=(x, z),
                       method="feet")


#: Team 0 attacks the right goal; team 1 defends it with its keeper at x 103.
PEOPLE = [
    person("pass", 60.5, team=0),
    person("a_ahead", 91.0, team=0),
    person("a_close", 88.0, z=20, team=0),
    person("a_far", 80.0, z=50, team=0),
    person("a_own", 30.0, team=0),
    person("keeper", 103.0, team=None, cls="goalkeeper"),
    person("d_90", 90.0, z=30, team=1),
    person("d_88", 88.0, z=40, team=1),
    person("d_85", 85.0, z=10, team=1),
    person("d_80", 80.0, z=60, team=1),
    person("ref", 89.0, z=5, team=None, cls="referee"),
]
BALL = (61.0, 34.0)


def roles(s) -> dict[str, str | None]:
    return {k: r for k, (r, _) in s.roles.items()}


def test_depth_is_measured_from_the_attacked_goal_line() -> None:
    assert depth_of(10.0, "left", L) == 10.0
    assert depth_of(10.0, "right", L) == 95.0


def test_suggestion_from_the_keeper_the_passer_and_the_line() -> None:
    s = suggest(PEOPLE, BALL, L)
    assert s.direction == "right" and "goalkeeper keeper" in s.direction_reason
    assert s.passer == "pass" and s.team == 0 and "passer" in s.team_reason
    assert s.line is not None and s.line.by == "second_last_opponent" and s.line.key == "d_90"
    assert s.line.depth_m == pytest.approx(15.0)
    r = roles(s)
    # Defenders: the keeper (last), the second-last, and one within 2 m of it.
    assert [k for k, v in r.items() if v == "defender"] == ["keeper", "d_90", "d_88"]
    assert r["d_85"] is None and r["d_80"] is None
    # Attackers: ahead of the line, or less than 2 m behind it.
    assert r["a_ahead"] == "attacker" and "1.0 m nearer" in s.roles["a_ahead"][1]
    assert r["a_close"] == "attacker" and "2.0 m behind" in s.roles["a_close"][1]
    assert r["a_far"] is None
    assert r["a_own"] is None and s.roles["a_own"][1] == "in their own half"
    assert r["pass"] == "passer"
    assert "ref" not in r  # referees take no role


def test_a_ball_two_opponents_go_for_is_played_by_the_side_that_attacks() -> None:
    # A header at 24 m from the left goal: the defender a few centimetres nearer the ball (inc_edbf).
    ball = (23.8, 11.4)
    header = [person("d_up", 23.5, z=11.7, team=0), person("a_up", 24.3, z=11.4, team=1),
              person("d_1", 11.4, team=0), person("d_2", 13.2, team=0), person("d_3", 14.0, team=0),
              person("a_1", 17.8, team=1)]
    s = suggest(header, ball, L)
    assert s.direction == "left" and s.team == 1 and s.passer == "a_up" and s.contested == ("a_up", "d_up")
    assert "as near the ball as d_up" in s.roles["a_up"][1] and any("which team attacks" in w for w in s.warnings)
    # The user's word on who plays it, or who attacks, settles it.
    assert suggest(header, ball, L, Fixed(passer="d_up")).team == 0
    by_team = suggest(header, ball, L, Fixed(team=0))
    assert by_team.passer == "d_up" and by_team.contested == ()
    # Clearly nearer: no doubt, whoever stands where.
    clear = [person("d_up", 23.7, z=11.4, team=0), person("a_up", 24.7, z=11.4, team=1), *header[2:]]
    assert suggest(clear, ball, L).passer == "d_up" and suggest(clear, ball, L).contested == ()
    # The same ball in the air: its place depends on its height, so that is not clear (inc_f633).
    assert suggest(clear, ball, L, ball_sigma_m=0.2).contested == ()
    in_the_air = suggest(clear, ball, L, ball_sigma_m=0.4)
    assert in_the_air.passer == "a_up" and in_the_air.contested == ("a_up", "d_up")
    # The teams stand level: the nearer one, and still worth a look.
    level = [person("p", 60.5, team=0), person("q", 61.6, team=1), person("r", 80.0, team=0), person("s", 79.5, team=1)]
    assert suggest(level, BALL, L).passer == "p" and suggest(level, BALL, L).contested == ("p", "q")


def test_a_ball_on_a_player_in_the_picture_is_theirs_though_it_lands_beyond_them() -> None:
    beyond = (63.0, 34.0)  # half a metre past the radius: a few cm of the ball's height
    assert suggest(PEOPLE, beyond, L).passer is None
    s = suggest(PEOPLE, beyond, L, on="pass")
    assert s.passer == "pass" and "in the picture" in s.roles["pass"][1]
    assert suggest(PEOPLE, (66.0, 34.0), L, on="pass").passer is None  # too far for that
    assert suggest(PEOPLE, BALL, L, on="a_own").passer == "pass"  # the nearest still comes first


def test_the_ball_is_the_line_when_it_is_nearer_the_goal() -> None:
    people = [p for p in PEOPLE if p.key != "pass"] + [person("pass", 93.5, team=0)]
    s = suggest(people, (94.0, 34.0), L)
    assert s.passer == "pass" and s.line.by == "ball" and s.line.depth_m == pytest.approx(11.0)
    assert roles(s)["a_ahead"] is None and s.roles["a_ahead"][1] == "3.0 m behind the ball"


def test_what_the_user_fixed_comes_first() -> None:
    s = suggest(PEOPLE, BALL, L, Fixed(direction="left"))
    assert s.direction == "left" and s.direction_reason == "set by you"
    # Attacking the left goal: team 1's last two are at x 80 and 85, the
    # keeper at the far end is no opponent, and a_own (x 30) is beyond them.
    assert roles(s)["d_80"] == "defender" and roles(s)["d_85"] == "defender" and "keeper" not in roles(s)
    assert roles(s)["a_own"] == "attacker" and s.line.by == "ball"  # x 61 is nearer the left goal than d_85
    s = suggest(PEOPLE, BALL, L, Fixed(passer="a_far"))
    assert s.passer == "a_far" and roles(s)["a_far"] == "passer" and roles(s)["pass"] is None
    s = suggest(PEOPLE, BALL, L, Fixed(not_passer=frozenset({"pass"})))
    assert s.passer is None and any("passer" in w for w in s.warnings)


def test_without_ball_or_keeper() -> None:
    people = [p for p in PEOPLE if p.key != "keeper"]
    s = suggest(people, None, L)
    assert s.passer is None and any("No ball" in w for w in s.warnings)
    assert s.direction == "right" and "half" in s.direction_reason
    # Team 1 stands nearer the right goal on average, so team 0 attacks.
    assert s.team == 0 and "Team B" in s.team_reason
    assert [k for k, (v, _) in s.roles.items() if v == "defender"] == ["d_90", "d_88"]
    alone = [p for p in people if p.team != 1 or p.key == "d_90"]
    s = suggest(alone, BALL, L)
    assert s.line.by == "only_opponent" and any("Only one opponent" in w for w in s.warnings)


def test_no_suggestion_without_teams() -> None:
    people = [p.model_copy(update={"team": None}) for p in PEOPLE if p.class_name == "player"]
    s = suggest(people, BALL, L)
    assert s.team is None and s.passer is None
    assert any("attacking team" in w for w in s.warnings) and not s.roles


def test_corrections_on_top_of_the_suggestion() -> None:
    dims = PitchDimensions()
    plain = compose(PEOPLE, dims)
    # No ball, so no passer; the team comes from the depths instead.
    assert plain.keys("passer") == [] and plain.attack.team == 0 and plain.attack.direction == "right"
    assert plain.member("a_ahead").role == "attacker" and plain.member("a_ahead").source == "automatic"

    corrected = compose(PEOPLE, dims, corrections=Corrections(roles={"a_far": "passer", "d_85": "defender",
                                                                    "a_ahead": None}))
    m = {x.key: x for x in corrected.members}
    assert m["a_far"].role == "passer" and m["a_far"].source == "corrected"
    assert m["a_ahead"].role is None and m["a_ahead"].automatic_role == "attacker"
    assert m["d_85"].role == "defender" and m["d_85"].automatic_role is None
    assert corrected.keys("passer") == ["a_far"]

    flipped = compose(PEOPLE, dims, corrections=Corrections(team=1, direction="left"))
    assert flipped.attack.team == 1 and flipped.attack.team_source == "corrected"
    assert flipped.attack.automatic_team == 0 and flipped.attack.automatic_direction == "right"
    assert "goalkeeper" in flipped.attack.direction_reason  # the system's reason, beside the user's choice
    assert flipped.member("d_80").depth_m == pytest.approx(80.0)


def test_role_against_team_is_warned() -> None:
    s = compose(PEOPLE, PitchDimensions(), corrections=Corrections(roles={"d_80": "attacker", "a_far": "defender"}))
    assert any("d_80 is an attacker but is in the defending team" in w for w in s.warnings)
    assert any("a_far is a defender but is in the attacking team" in w for w in s.warnings)


# --- Pitch length not known ---------------------------------------------------

def test_own_half_with_the_length_unknown_uses_the_45_to_60_m_range() -> None:
    from backend.vision.calibration.models import PitchKnowledge
    from backend.vision.selection.suggest import half_of

    known = PitchKnowledge(length_known=True, width_known=True, anchor_end="right")
    unknown = PitchKnowledge(length_known=False, width_known=True, anchor_end="right")
    # Known: the halfway line of the 105 m pitch, with the 2 m margin.
    assert half_of(54.0, "right", L, 2.0, known) == "opponents"
    assert half_of(55.0, "right", L, 2.0, known) == "own"
    # Unknown, the frame showing the attacked end: exact depths, halfway 45-60 m.
    assert half_of(46.0, "right", L, 2.0, unknown) == "opponents"
    assert half_of(55.0, "right", L, 2.0, unknown) == "unsure"
    assert half_of(63.0, "right", L, 2.0, unknown) == "own"
    # Unknown, the frame showing the other end: exact from that goal line.
    other = PitchKnowledge(length_known=False, width_known=True, anchor_end="left")
    assert half_of(L - 40.0, "right", L, 2.0, other) == "own"
    assert half_of(L - 50.0, "right", L, 2.0, other) == "unsure"
    assert half_of(L - 60.0, "right", L, 2.0, other) == "opponents"
    # Older calibrations without the knowledge behave as before.
    assert half_of(55.0, "right", L, 2.0, None) == "own"


def test_an_attacker_who_may_be_in_their_own_half_is_kept_and_noted() -> None:
    from backend.vision.calibration.models import PitchKnowledge

    # A deep line: the defenders 58 and 60 m from the attacked (right) goal
    # line, an attacker 56 m from it, just past halfway on a 105 m pitch.
    people = [person("pass", 105.0 - 70.0, team=0), person("a_mid", 105.0 - 56.0, team=0),
              person("d1", 105.0 - 58.0, team=1), person("d2", 105.0 - 60.0, team=1)]
    ball = (105.0 - 70.0, 34.0)
    fixed = Fixed(direction="right")
    known = PitchKnowledge(length_known=True, width_known=True, anchor_end="right")
    s = suggest(people, ball, L, fixed, pitch=known)
    assert s.roles["a_mid"] == (None, "in their own half")
    unknown = PitchKnowledge(length_known=False, width_known=True, anchor_end="right")
    s = suggest(people, ball, L, fixed, pitch=unknown)
    role, reason = s.roles["a_mid"]
    assert role == "attacker" and "may be in their own half" in reason
    assert any(w.startswith("a_mid may be in their own half") for w in s.warnings)

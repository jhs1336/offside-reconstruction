"""Quality scores: what a score means, how an answer's is made from everything it
rests on, and when there is not enough to go on."""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from backend.api.offside import against_the_pitch
from backend.api.quality import _behind, _by_the_pitch, _changes, _near, _pitch_holds
from backend.vision.offside.doubts import COARSE_RANGE_M
from backend.vision.offside.uncertainty import RANGE_SIGMAS
from backend.vision.quality import (
    ErrorPart,
    Factor,
    Measured,
    Reason,
    Risk,
    Someone,
    combine,
    incident_quality,
    level_of,
    line_at,
    mistakes,
    nobody_missed,
    scores,
    stage_quality,
)


def factor(code: str, score: float) -> Factor:
    return Factor(code=code, score=score, basis="assumed", text=f"{code} text")


def test_more_error_and_less_evidence_never_score_better() -> None:
    falling = [scores.by_error, scores.in_view, scores.camera_px]
    rising = [scores.detected, scores.found, scores.none_unseen, scores.body]
    steps = [k / 20 for k in range(0, 60)] + [5, 10, 100]
    for f in falling:
        assert all(f(a) >= f(b) for a, b in zip(steps, steps[1:]))
    for f in rising:
        assert all(f(a) <= f(b) for a, b in zip(steps, steps[1:]))
    for f in (*falling, *rising):
        assert all(0 <= f(x) <= 1 for x in steps)
    assert scores.by_error(float("nan")) == 0 and scores.by_error(-0.2) == scores.by_error(0.2)


def test_an_answer_that_is_too_coarse_is_not_scored_as_fair() -> None:
    coarse = COARSE_RANGE_M / RANGE_SIGMAS
    assert round(100 * scores.by_error(coarse)) <= 50 < round(100 * scores.by_error(coarse / 2))


def test_a_stage_is_as_good_as_its_weakest_factor() -> None:
    s = stage_quality("feet", [factor("a", 0.9), factor("b", 0.31), factor("c", 0.6)])
    assert (s.score, s.level, [f.code for f in s.factors]) == (31, "poor", ["b", "c", "a"])
    unmade = stage_quality("ball", [])
    assert unmade.score is None and unmade.level is None
    assert [level_of(x) for x in (100, 75, 74, 50, 49, 25, 24, 0)] == ["good", "good", "fair", "fair", "poor", "poor",
                                                                       "insufficient", "insufficient"]


def test_an_answer_loses_to_every_part_by_what_it_does_to_it() -> None:
    errors = [Measured(1, [ErrorPart("feet", 0.2, "feet"), ErrorPart("pitch", 0.05, "pitch")])]
    clean = combine(errors, [])
    assert clean.sound == 1 and clean.score == clean.exact == scores.by_error((0.2 ** 2 + 0.05 ** 2) ** 0.5)
    assert [x.stage for x in clean.losses] == ["feet", "pitch"] and clean.losses[0].share == pytest.approx(16 / 17, abs=0.01)
    # Several doubts count for more than the worst of them; a certain thing costs nothing.
    one = combine(errors, [Risk("teams", "team", 0.8, "a", "a")])
    three = combine(errors, [Risk("teams", "team", 0.8, "a", "a"), Risk("people", "person", 0.8, "b", "b"), Risk("pitch", "pitch", 0.8, "c")])
    assert three.score < one.score < clean.score and one.score == pytest.approx(0.8 * clean.score)
    assert combine(errors, [Risk("teams", "team", 1.0, "a", "a")]).score == clean.score
    assert sum(x.share for x in three.losses) == pytest.approx(1, abs=0.01)
    # A stage is named by what costs it most, its error or a mistake.
    assert next(x for x in three.losses if x.stage == "pitch").code == "pitch"
    hopeless = combine([], [Risk("ball", "ball", 0.0, "gone", "ball")])
    assert hopeless.score == 0 and hopeless.losses[0].share == 1


def test_the_stages_are_judged_at_the_attackers_near_the_line() -> None:
    def near(*margins: float) -> list[float]:
        return [a.margin_m for a in _near(SimpleNamespace(result=SimpleNamespace(attackers=[SimpleNamespace(margin_m=m) for m in margins])))]

    assert near(3, 0.4, -0.2, -9) == [-0.2, 0.4] and near(-9, 6) == [6] and near() == [] and _near(None) == []


def test_every_attacker_counts_by_how_near_the_line_they_are() -> None:
    def one(margin: float, sigma: float, key: str = "a", **more) -> Measured:
        return Measured(scores.nearness(margin), [ErrorPart("bodies", sigma, key, key)], **more)

    assert scores.nearness(0) == 1 and scores.nearness(-1) == scores.nearness(1) == 0.8 and scores.nearness(4) == pytest.approx(0.2)
    assert scores.nearness(15) < 0.02
    good, bad = scores.by_error(0.1), scores.by_error(0.8)
    # Alone, how near they are says nothing.
    assert combine([one(0.1, 0.1)], []).exact == pytest.approx(good) and combine([one(9, 0.1)], []).exact == pytest.approx(good)
    # One bad one at the line lowers it and does not decide it, whichever of the two is a little nearer.
    a, b = combine([one(0.6, 0.1), one(-0.7, 0.8, "b")], []), combine([one(0.7, 0.1), one(-0.6, 0.8, "b")], [])
    assert bad < b.exact < a.exact < good and a.exact - b.exact < 0.03 and a.losses[0].key == "b"
    # Far away, they hardly matter; and however bad they are, they do not drown the rest.
    assert combine([one(0.6, 0.1), one(-15, 0.8)], []).exact > good - 0.02
    assert combine([one(0.6, 0.1), one(-0.7, 50.0)], []).exact > good / 2 - 0.05
    # What is wrong with one of them alone counts as far as they do.
    fault = Risk("bodies", "body", 0.7, "misfit", "b")
    assert combine([one(0.6, 0.1), one(-0.7, 0.1, "b", faults=[fault])], []).exact == pytest.approx(good * (1 - 0.3 * scores.nearness(0.7) / (scores.nearness(0.6) + scores.nearness(0.7))))
    assert sum(x.share for x in a.losses) == pytest.approx(1, abs=0.01)


def test_a_pitch_that_goes_past_the_users_own_marks_is_not_relied_on() -> None:
    def pitch(*followed: bool) -> SimpleNamespace:
        automatic = SimpleNamespace(hypothesis="network", confidence="high", corrections=[SimpleNamespace(followed=x) for x in followed],
                                    line_corrections=[], quality=SimpleNamespace(markings_seen=8))
        return SimpleNamespace(automatic=automatic)

    assert against_the_pitch(pitch()) is None and against_the_pitch(pitch(True, True)) is None
    assert against_the_pitch(pitch(True, False)) == "low"
    assert _pitch_holds(pitch(True, False)) < 0.5 < _pitch_holds(pitch(True, True))


def test_what_the_user_confirmed_is_as_good_as_certain() -> None:
    assert scores.looked(0.6, False) == 0.6 and scores.looked(0.6, True) == pytest.approx(0.96) and scores.looked(1, True) == 1


def test_a_confirmed_pitch_narrows_only_its_own_part() -> None:
    def at(**sigmas: float) -> SimpleNamespace:
        parts = [SimpleNamespace(source=k, sigma_m=v) for k, v in sigmas.items()]
        return SimpleNamespace(uncertainty=SimpleNamespace(components=parts, sigma_m=sum(v * v for v in sigmas.values()) ** 0.5))

    automatic, by_hand = SimpleNamespace(method="automatic"), SimpleNamespace(method="manual_correspondences")
    all_of_it = at(pitch_calibration=0.39)
    assert _by_the_pitch(all_of_it, automatic) == pytest.approx(RANGE_SIGMAS * 0.39 * (1 - 1.1 / 1.3))
    assert 0 < _by_the_pitch(at(pitch_calibration=0.05, pose_estimation=0.7), automatic) < 0.005
    assert _by_the_pitch(at(pose_estimation=0.7), automatic) == 0 == _by_the_pitch(all_of_it, by_hand)


def test_a_mistake_counts_only_where_the_verdict_would_be_another() -> None:
    def at(margin: float, said: str) -> SimpleNamespace:
        return SimpleNamespace(margin_m=margin, classification=said, uncertainty=SimpleNamespace(range_m=0.5))

    onside, offside, close = at(-4, "onside_position"), at(2, "offside_position"), at(0.1, "indeterminate")
    own_half = at(1, "onside_position")
    assert _behind(onside) and _behind(own_half) and not _behind(offside) and not _behind(close)
    # The line nearer the goal puts someone onside further onside, and may save someone offside.
    assert not _changes(onside, 30) and not _changes(onside, -3) and _changes(onside, -4)
    assert _changes(offside, 2) and not _changes(offside, 1) and not _changes(offside, -30)
    assert not _changes(close, 0.3) and _changes(close, 1) and _changes(close, -1)
    assert not any(_changes(own_half, by) for by in (-30, 0, 30))
    assert all(_changes(a, None) for a in (onside, offside, close))


def test_only_mistakes_that_would_move_the_line_count() -> None:
    def at(key: str, x: float, opponent: bool = True, **chances: float) -> Someone:
        return Someone(key, x, opponent, **chances)

    last, second, third = at("last", 50, team=0.9), at("second", 40, person=0.8, team=0.9), at("third", 30, team=0.5)
    mate, far = at("mate", 45, False, team=0.7), at("far", 10, False, team=0.5)
    people = [last, second, third, mate, far]

    def beyond(m: float):
        return lambda by: by is None or abs(by) > m
    assert line_at([50, 40, 30], 0, None) == 40 and line_at([50, 40], 1, None) == 50 and line_at([50, 40], 0, 60) == 60
    assert line_at([50], 0, None) is None
    # The one behind the line changes nothing in either team, nor does a team-mate who stands there.
    assert {(m.key, m.kind, m.right) for m in mistakes(people, 0, None, beyond(0.5))} == {
        ("last", "team", 0.9), ("second", "person", 0.8), ("second", "team", 0.9), ("mate", "team", 0.7)}
    # Where the next one is as near as the range is wide, it does not matter who it is.
    assert not mistakes([last, second, at("next", 39.8)], 0, None, beyond(11))
    # At the ball, it takes someone beyond it.
    assert not mistakes([last, second, third, at("mate", 45, False, team=0.7)], 0, 60, beyond(0.5))
    # Someone well onside: only what puts the line further back, away from the goal.
    assert {m.key for m in mistakes(people, 0, None, lambda by: by is None or by < 0)} == {"last", "second"}
    # Without one of only two, there is no line.
    assert {m.key for m in mistakes([last, second], 0, None, lambda by: by is None)} == {"last", "second"}
    assert nobody_missed(0.9, 0) == pytest.approx(0.81) and nobody_missed(0.9, 1) == 0.9 and nobody_missed(0.9, 2) == 1


def test_the_verdict_and_what_it_is_put_down_to() -> None:
    stages = [stage_quality("pitch", [factor("a", 0.9)]), stage_quality("bodies", [])]
    good = combine([Measured(1, [ErrorPart("feet", 0.1, "feet")])], [Risk("teams", "team", 0.9, "team text", "a")])
    q = incident_quality("inc", stages, good)
    assert (q.verdict, q.reasons, q.score) == ("enough", [], round(100 * good.score))
    assert (q.exact, q.sound) == (95, 90)
    weak = combine([Measured(1, [ErrorPart("feet", 0.1, "feet")])], [Risk("teams", "team", 0.4, "team text", "a")])
    q = incident_quality("inc", stages, weak)
    assert (q.verdict, q.level) == ("limited", "poor") and [(r.stage, r.text) for r in q.reasons] == [("teams", "team text")]
    # What makes an answer impossible is said; how good the reconstruction is stays what it is.
    q = incident_quality("inc", stages, good, [Reason(stage="ball", code="no_ball", text="No ball.")])
    assert (q.verdict, q.score) == ("insufficient", round(100 * good.score)) and [r.code for r in q.reasons] == ["no_ball"]
    q = incident_quality("inc", stages, None, [Reason(stage="pitch", code="not_made", text="No pitch.")])
    assert q.score is None and q.verdict == "insufficient"


def test_the_measured_pitch_rates_keep_their_order() -> None:
    for k in (0, 1):  # exact, and the right pitch at all
        few, some, many = (scores.pitch("low", n)[k] for n in (2, 5, 9))
        assert few < 0.05 < some < many < scores.pitch("medium", 9)[k] <= scores.pitch("high", 9)[k]
    assert all(scores.pitch(r, n)[0] <= scores.pitch(r, n)[1] for r in ("high", "medium", "low") for n in (None, 3, 6, 12))

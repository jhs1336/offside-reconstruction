"""What is written down of an incident's answers, and what is not."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from pathlib import Path
from types import SimpleNamespace

import pytest

from backend.api import answer_history
from backend.api.answer_history import AnswerHistory, sources_of
from backend.api.corrections import SavedCorrections, differing
from backend.api.database import ProjectDatabase
from backend.api.incident_store import CALIBRATION_NAME, DETECTIONS_NAME, TEAMS_NAME, IncidentStore
from backend.api.offside_models import AppliedCorrection, OffsideStatus
from backend.vision.offside.models import (
    AttackerMargin,
    ContactMoment,
    EligiblePoint,
    MarginUncertainty,
    OffsideInputs,
    OffsideLine,
    OffsideResult,
    PartMargin,
)

NOW = datetime(2026, 12, 1, 12, tzinfo=timezone.utc)
SOURCES = {part: "a" for part, *_ in answer_history.SOURCES}
INC = "inc_" + "a" * 32


def _answer(margin: float = 0.2, *corrections: tuple[str, str]) -> OffsideStatus:
    leading = PartMargin(margin_m=margin, point=EligiblePoint(world_m=(80, 1, 30), attack_x_m=80, part="head"))
    attacker = AttackerMargin(
        key="det_001", team=0, goalkeeper=False, reason="", selected=True, geometry="mesh", points=9, margin_m=margin,
        leading=leading, parts=[leading], arm_beyond_m=None, feet_margin_m=margin, sigma_position_m=0.1, sigma_pose_m=0.1,
        uncertainty=MarginUncertainty(sigma_m=0.05, range_m=0.1, components=[]), chance_beyond=0.9,
        classification="offside_position" if margin > 0.1 else "indeterminate", explanation="")
    line = OffsideLine(attack_x_m=80, world_x_m=80, goal_distance_m=25, set_by="second_last_opponent", key="det_002",
                       point_m=(80, 0, 30), ball_attack_x_m=None, second_last_attack_x_m=80, complete=True, reason="")
    return OffsideStatus(
        state="ready", inputs=OffsideInputs(moment=ContactMoment(frame_index=1, time_s=1), approach="hybrid",
                                            align="image", attack=None),
        result=OffsideResult(line=line, attackers=[attacker]),
        corrections=[AppliedCorrection(kind=kind, text=text) for kind, text in corrections])


@pytest.fixture
def history(tmp_path: Path):
    database = ProjectDatabase(tmp_path)
    yield AnswerHistory(database)
    database.close()


def test_each_answer_is_kept_with_what_changed_before_it(history: AnswerHistory) -> None:
    history.add(INC, "1", SOURCES, _answer(0.2), NOW)
    history.add(INC, "2", SOURCES, _answer(0.05, ("ball", "The ball is where you put it.")), NOW + timedelta(minutes=5))
    history.add(INC, "3", {**SOURCES, "pitch": "b", "feet": "b", "bodies": "b"}, _answer(0.12), NOW + timedelta(minutes=9))
    third, second, first = history.list(INC, "3")
    assert (third.current, second.current, first.current) == (True, False, False)
    assert first.changes == [] and second.changes == ["The ball is where you put it."]
    # Where people stand follows from the pitch: that is not said as well.
    assert third.changes == ["The pitch was changed.", "The bodies were rebuilt.", "Undone: The ball is where you put it."]
    assert [a.margins[0].margin_m for a in (third, second, first)] == [0.12, 0.05, 0.2]
    assert second.margins[0].classification == "indeterminate" and second.line_goal_distance_m == 25
    assert history.get(INC, first.number) == _answer(0.2)
    assert history.get("inc_other", first.number) is None and history.list("inc_other") == []


def test_the_same_answer_again_is_not_another_one(history: AnswerHistory) -> None:
    history.add(INC, "1", SOURCES, _answer(0.2), NOW)
    assert history.last_inputs(INC) is None  # asked for again, it is written down with what was set by hand
    history.add(INC, "2", {**SOURCES, "code": "b"}, _answer(0.20004), NOW + timedelta(minutes=5), SavedCorrections())
    only, = history.list(INC, "2")
    assert only.current and only.made_at == NOW and history.last_inputs(INC) == "2"
    # What changed without changing the answer is not blamed for the next one.
    history.add(INC, "3", {**SOURCES, "code": "b", "bodies": "b"}, _answer(0.3), NOW + timedelta(minutes=6))
    assert history.list(INC)[0].changes == ["The bodies were rebuilt."]


def test_goes_at_one_correction_are_one(history: AnswerHistory) -> None:
    history.add(INC, "0", SOURCES, _answer(0.2), NOW)
    for n in range(1, 6):
        history.add(INC, str(n), SOURCES, _answer(0.2 + n / 100, ("boundary", f"The boundary is at x {n}.")),
                    NOW + timedelta(seconds=10 * n))
    last, first = history.list(INC)
    assert last.changes == ["The boundary is at x 5."] and first.margins[0].margin_m == 0.2
    # Another correction is another answer, however soon.
    history.add(INC, "6", SOURCES, _answer(0.4, ("boundary", "The boundary is at x 5."), ("ball", "The ball.")),
                NOW + timedelta(seconds=55))
    # And so is the same one after a while.
    history.add(INC, "7", SOURCES, _answer(0.5, ("boundary", "The boundary is at x 5."), ("ball", "Higher.")),
                NOW + timedelta(minutes=5))
    assert [a.changes for a in history.list(INC)] == [["Higher."], ["The ball."], ["The boundary is at x 5."], []]


def test_a_correction_tried_and_undone_at_once_leaves_nothing(history: AnswerHistory) -> None:
    history.add(INC, "1", SOURCES, _answer(0.2), NOW)
    history.add(INC, "2", SOURCES, _answer(0.4, ("boundary", "There.")), NOW + timedelta(seconds=10))
    history.add(INC, "3", SOURCES, _answer(0.2), NOW + timedelta(seconds=20))
    only, = history.list(INC, "3")
    assert only.current and only.margins[0].margin_m == 0.2


def test_going_back_is_a_step_however_soon(history: AnswerHistory) -> None:
    there = ("boundary", "There.")
    history.add(INC, "1", SOURCES, _answer(0.2), NOW, SavedCorrections())
    history.add(INC, "2", SOURCES, _answer(0.4, there), NOW + timedelta(seconds=10), SavedCorrections())
    history.leave(INC, NOW)
    history.add(INC, "3", SOURCES, _answer(0.2), NOW + timedelta(seconds=20), SavedCorrections())
    # Nor does another go straight after take that step away.
    history.add(INC, "4", SOURCES, _answer(0.5, there), NOW + timedelta(seconds=30), SavedCorrections())
    assert [(a.margins[0].margin_m, a.back_to) for a in history.list(INC)] == [(0.5, None), (0.2, NOW), (0.4, None),
                                                                             (0.2, None)]


def test_what_was_set_by_hand_is_compared_by_person_not_by_key() -> None:
    def of(**selection) -> SavedCorrections:
        return SavedCorrections.model_validate({"selection": {"incident_id": INC, "updated_at": NOW, **selection}})

    box = {"x_min": 1, "y_min": 2, "x_max": 3, "y_max": 4}
    role = {"key": "det_001", "box": box, "role": "attacker"}
    assert differing(SavedCorrections(), of()) == []
    assert differing(of(roles=[role]), of(roles=[{**role, "key": "det_007"}])) == []
    assert differing(of(roles=[role]), of(roles=[{**role, "role": "passer"}])) == ["selection"]
    assert differing(of(attack_team=1), of()) == ["selection"]
    kind = SavedCorrections.model_validate({"kinds": [{"key": "a", "box": box, "class_name": "referee"}]})
    assert differing(kind, SavedCorrections()) == ["people"] == differing(SavedCorrections(), kind)


def test_only_the_newest_are_kept(history: AnswerHistory, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(answer_history, "KEEP", 3)
    history.add("inc_other", "1", SOURCES, _answer(), NOW)
    for n in range(6):
        history.add(INC, str(n), SOURCES, _answer(n / 10), NOW + timedelta(minutes=n))
    assert [a.margins[0].margin_m for a in history.list(INC)] == [0.5, 0.4, 0.3]
    assert len(history.list("inc_other")) == 1
    history.forget(INC)
    assert history.list(INC) == [] and len(history.list("inc_other")) == 1


def test_it_moves_with_its_project(history: AnswerHistory, tmp_path: Path) -> None:
    history.add(INC, "1", SOURCES, _answer(0.2), NOW)
    history.add(INC, "2", SOURCES, _answer(0.4, ("ball", "The ball.")), NOW + timedelta(minutes=1))
    there = AnswerHistory(ProjectDatabase(tmp_path / "there"))
    there.bring_in("inc_new", history.archived(INC))
    assert [a.model_dump(exclude={"number"}) for a in there.list("inc_new")] == [
        a.model_dump(exclude={"number"}) for a in history.list(INC)]
    # It goes on from there: the same answer is not written down again.
    there.add("inc_new", "x", SOURCES, _answer(0.4, ("ball", "The ball.")))
    assert len(there.list("inc_new")) == 2
    there.database.close()


def test_a_copy_of_an_incident_has_the_same_sources(tmp_path: Path) -> None:
    store, other = IncidentStore(tmp_path), "inc_" + "b" * 32
    for incident in (INC, other):
        (tmp_path / incident).mkdir()
        (tmp_path / incident / CALIBRATION_NAME).write_text(f'{{"incident_id": "{incident}"}}')
        (tmp_path / incident / DETECTIONS_NAME).write_text("{}")
    a, b = sources_of(store, INC, "code"), sources_of(store, other, "code")
    assert a == b and a["pitch"] != a["people"] != a["teams"]
    (tmp_path / other / TEAMS_NAME).write_text("{}")
    c = sources_of(store, other, "code")
    assert {part for part in c if c[part] != b[part]} == {"teams"}


def test_a_damaged_database_does_not_keep_an_answer_from_being_given(tmp_path: Path) -> None:
    from backend.api import answers

    (tmp_path / "projects.db").write_bytes(b"not a database, " * 100)
    app = SimpleNamespace(state=SimpleNamespace(answer_history=AnswerHistory(ProjectDatabase(tmp_path)),
                                                incident_store=IncidentStore(tmp_path)))
    answers._remember(app, INC, "auto", "image", "1", _answer())  # said in the log


def test_earlier_answers_are_about_the_same_people_after_looking_again(history: AnswerHistory) -> None:
    history.add(INC, "1", SOURCES, _answer(0.2, ("role", "det_001: attacker (system: no role).")), NOW)
    # They changed places in the list, and someone is not there any more.
    history.follow_people(INC, {"det_001": "det_002", "det_002": "det_001"})
    only, = history.list(INC)
    assert only.margins[0].key == "det_002" and only.line_key == "det_001"
    assert only.corrections[0].text == "det_002: attacker (system: no role)."
    assert history.get(INC, only.number).result.attackers[0].key == "det_002"
    history.follow_people(INC, {"det_002": None})
    assert history.list(INC)[0].margins[0].key == "det_9002" and history.list(INC)[0].line_key == "det_001"

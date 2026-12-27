"""What an answer rests on that nobody has settled, and that its ± does not
count.

A margin's uncertainty (``uncertainty``) is that of measurements: how far off
a camera, a foot or a ball can be. It says nothing of a question with a wrong
answer: which team someone is in, who attacks, whether a mark on the pitch was
taken for the right line. Beyond the line by three times the ± is no offside
position when the attacking team was a guess. So where such a question is open
and the verdict depends on it, none is given: the position is *indeterminate*,
whatever the margin, and the doubt says what would settle it.

Each doubt ``withholds``

- ``all``: every verdict. Nothing can be said while it is open;
- ``beyond``: only an offside position. The real line is this one or nearer the
  goal, so whoever is behind it is behind the real one too;
- ``none``: nothing. The ± does count it, but the user should look.

=====================  =========  ==============================================
``pitch_unchecked``    all        Only as many marks as fix the pitch: a wrong
                                  one would not show, and is not in the ±
``pitch_poor``         all        The marks contradict each other
``pitch_failed``       all        The camera's own errors have no finite effect
``pitch_low``          none       A low-rated automatic pitch. Measured: its
                                  errors are within the ± as often as those of
                                  any other (97% of 37 frames)
``no_ball_height``     all or     Without a camera a ball in the air is put
                       beyond     where it is not
``attack_guessed``     all        Nobody is at the ball, so who attacks comes
                                  from where the teams stand. Where there is a
                                  passer too, that agreed with them in 12 of 21
``attack_contested``   all        Two opponents are as near the ball, and the
                                  same guess chose between them
``attack_passer``      all        The passer's own team is a close call
``attack_contradicted`` all       The attackers' goalkeeper is at the goal they
                                  attack
``team``               some       Someone's team is a close call, or not known,
                                  and in the other one this verdict changes
``unseen``             beyond     Most of the pitch behind the line is out of
                                  the frame: an opponent there would move it
``no_ball``            beyond     The ball could be nearer the goal
``faint_ball``         all or     The ball was barely seen: nothing while the
                       none       line is not at it, every verdict when it is
``no_second_last``     beyond     So could the second-last opponent
``own_half``           beyond     The halfway line is too close to tell
=====================  =========  ==============================================

The measurements are in docs/experiments/offside-analysis.md. ``team`` is not a
rule of thumb: the calculation is made again with that person in the other team,
and only the attackers whose verdict changes are left without one.
"""

from __future__ import annotations

from collections.abc import Mapping

import numpy as np

from ..selection.models import OffsideSelection, ScenePerson
from ..selection.suggest import ELIGIBLE_CLASSES
from ..world.models import WorldScene
from .attack import attack_warnings, resolve_attack
from .corrections import OffsideCorrections
from .inputs import MIN_IN_VIEW, offside_inputs
from .margins import offside_result
from .models import AttackerMargin, Doubt, OffsideInputs, OffsideResult
from .uncertainty import UNKNOWN_PLACE_M, ErrorInputs

_PITCH = {
    "unchecked": Doubt(code="pitch_unchecked", withholds="all", text=(
        "The pitch rests on only as many lines and corners as it takes, so a misplaced one would not show. One more "
        "checks them all.")),
    "poor": Doubt(code="pitch_poor", withholds="all", text=(
        "The lines and corners placed on the pitch do not agree with each other, so one of them is wrong.")),
    "low": Doubt(code="pitch_low", withholds="none", text=(
        "The pitch is uncertain in this frame. The ± allows for that, but check that the drawn lines sit on the painted "
        "ones.")),
}


def _of_the_pitch(errors: ErrorInputs) -> list[Doubt]:
    return [_PITCH[errors.pitch]] if errors.pitch in _PITCH else []


def _of_the_attack(selection: OffsideSelection) -> list[Doubt]:
    """Whether it is settled who attacks which goal."""
    attack, resolved = selection.attack, resolve_attack(selection)
    if resolved is None:
        return []
    out = []
    if attack.team_source == "automatic":
        passer = next((m.key for m in selection.members if m.role == "passer"), None)
        person = next((p for p in selection.people if p.key == passer), None)
        if len(attack.contested) == 2:
            a, b = attack.contested
            out.append(Doubt(code="attack_contested", key=a, withholds="all", text=(
                f"{a} and {b} are about as near the ball, and who plays it decides which team attacks.")))
        elif passer is None:
            out.append(Doubt(code="attack_guessed", withholds="all", text=(
                "Nobody was found playing the ball, so which team attacks is a guess.")))
        elif person is not None and person.team_uncertain and person.team_source == "automatic":
            out.append(Doubt(code="attack_passer", key=passer, withholds="all", text=(
                f"{passer} plays the ball, but their team is a close call, and it decides which team attacks.")))
    if "automatic" in (attack.team_source, attack.direction_source) and attack_warnings(selection, resolved[1]):
        out.append(Doubt(code="attack_contradicted", withholds="all", text=(
            "The attacking team’s own goalkeeper stands at the goal it attacks, so the team, the direction or the "
            "goalkeeper’s team is wrong.")))
    return out


def _of_the_line(inputs: OffsideInputs, result: OffsideResult, selection: OffsideSelection) -> list[Doubt]:
    """What could move the line, unless the user put it there."""
    line, ball, second, hidden = result.line, inputs.ball, inputs.second_last, inputs.hidden
    if line is not None and line.set_by == "user":
        return []
    out = []
    if ball is None:
        out.append(Doubt(code="no_ball", key="ball", withholds="beyond", text=(
            "The ball was not found. If it was nearer the goal than the second-last opponent, so is the line.")))
    elif ball.state is None:
        out.append(Doubt(code="no_ball_height", key="ball", withholds="all" if line is not None and line.set_by == "ball" else "beyond", text=(
            "No camera could be worked out from the pitch, so a ball in the air cannot be told from one on the ground.")))
    if ball is not None and selection.ball is not None and selection.ball.faint and selection.ball.source == "automatic":
        at_ball = line is not None and line.set_by == "ball"
        out.append(Doubt(code="faint_ball", key="ball", withholds="all" if at_ball else "none", text=(
            "The ball is barely visible in this frame, so it may be marked in the wrong place"
            + (", and the line is drawn at it." if at_ball else "."))))
    if second is None or second.key is None:
        out.append(Doubt(code="no_second_last", withholds="beyond", text=(
            "The second-last opponent is not in view. If they were nearer the goal than the ball, so is the line.")))
    elif (second.status != "chosen" and hidden is not None and hidden.source == "automatic" and hidden.count == 0
          and inputs.goal_side_in_view is not None and inputs.goal_side_in_view < MIN_IN_VIEW):
        out.append(Doubt(code="unseen", key=second.key, withholds="beyond", text=(
            f"Most of the pitch between {second.key} and the goal is out of the frame. An opponent there would move the "
            "line.")))
    return out


def _of_themselves(a: AttackerMargin, result: OffsideResult) -> list[Doubt]:
    pitch = next((c.sigma_m for c in a.uncertainty.components if c.source == "pitch_calibration"), 0.0)
    if pitch >= UNKNOWN_PLACE_M:
        return [Doubt(code="pitch_failed", withholds="all", text=(
            "The pitch did not fit well enough to say where anyone stands."))]
    if a.classification == "indeterminate" and result.line.complete and a.margin_m > a.uncertainty.range_m:
        return [Doubt(code="own_half", key=a.key, withholds="beyond", text=(
            f"{a.key} may be in their own half, where nobody is offside: the halfway line is too close to tell."))]
    return []


def _other_team(person: ScenePerson, selection: OffsideSelection) -> int | None:
    """The team someone could be in just as well, while the user has not said
    (``None``: they are where they belong)."""
    member = selection.member(person.key)
    if person.class_name not in ELIGIBLE_CLASSES or (member is not None and (
            member.role == "passer" or member.source == "corrected")):
        return None
    if person.team is not None:
        return 1 - person.team if person.team_uncertain and person.team_source == "automatic" else None
    # In no team they count for nothing; a goalkeeper belongs to the goal they stand at.
    unsaid = person.origin == "manual" or person.team_source == "automatic"
    return 1 - selection.attack.team if unsaid and person.class_name != "goalkeeper" else None


def _of_the_teams(inputs: OffsideInputs, result: OffsideResult, selection: OffsideSelection, scene: WorldScene,
                  meshes: Mapping[str, np.ndarray] | None, errors: ErrorInputs,
                  corrections: OffsideCorrections) -> dict[str, list[Doubt]]:
    """Per attacker with a verdict: the people whose team it depends on."""
    said = {a.key: a.classification for a in result.attackers if a.classification != "indeterminate"}
    out: dict[str, list[Doubt]] = {}
    if not said or selection.attack.team is None:
        return out
    for person in selection.people:
        team = _other_team(person, selection)
        if team is None or person.key in corrections.counted:
            continue
        people = [p.model_copy(update={"team": team}) if p.key == person.key else p for p in selection.people]
        other = selection.model_copy(update={"people": people})
        again = offside_result(offside_inputs(other, scene, inputs.moment, meshes, corrections), other, scene, meshes,
                               errors, corrections)
        now = {a.key: a.classification for a in again.attackers} if again is not None else {}
        for key, before in said.items():
            if now.get(key) == before:
                continue
            what = "is in neither team" if person.team is None else "could be in either team"
            text = (f"{key} could be in either team, and only an attacker can be offside." if key == person.key
                    else f"{person.key} {what}, and as a defender or not they change this answer.")
            out.setdefault(key, []).append(Doubt(code="team", key=person.key, withholds="all", text=text))
    return out


def with_doubts(inputs: OffsideInputs, result: OffsideResult, selection: OffsideSelection, scene: WorldScene,
                meshes: Mapping[str, np.ndarray] | None = None, errors: ErrorInputs = ErrorInputs(),
                corrections: OffsideCorrections = OffsideCorrections()) -> OffsideResult:
    """The result (``margins.offside_result``, of the same arguments) with
    what is not settled, and without the verdicts that depend on it."""
    general = [*_of_the_pitch(errors), *_of_the_attack(selection), *_of_the_line(inputs, result, selection)]
    teams = _of_the_teams(inputs, result, selection, scene, meshes, errors, corrections)
    attackers = []
    for a in result.attackers:
        behind = a.classification == "onside_position"
        doubts = [d for d in (*general, *_of_themselves(a, result), *teams.get(a.key, []))
                  if d.withholds == "all" or (d.withholds == "beyond" and not behind)]
        if doubts:
            a = a.model_copy(update={"doubts": doubts, "classification": "indeterminate", "chance_beyond": None,
                                     "explanation": a.explanation if a.classification == "indeterminate" else doubts[0].text})
        attackers.append(a)
    return result.model_copy(update={"attackers": attackers, "doubts": general})

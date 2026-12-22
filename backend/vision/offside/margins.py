"""Each attacker's margin to the offside boundary, and what can be said of it.

For every eligible point of an attacker's body (``body_parts``: head, trunk,
pelvis, legs and feet, and the shoulder down to the armpit; never the arms)::

    margin = attack_x(point) - line

The largest is theirs: one part of them beyond the boundary is enough. The
parts are kept apart, so the result says which part it was.

**What is said.** A margin is set against its own uncertainty
(``uncertainty``): only one larger than the 95% range is called an offside
or onside position, and the rest are *indeterminate*. A player cannot be in
an offside position in their own half. With a boundary that may be further
on (``OffsideLine.complete``), being behind it still counts, and being
beyond it does not.

The user can choose the part someone is measured at, or put the boundary
elsewhere (``corrections``); the margins are then those, with no less
uncertainty.

This is an estimate of a position. Whether the player then committed an
offence is not looked at.
"""

from __future__ import annotations

import math
from collections.abc import Mapping

import numpy as np

from ..selection.models import OffsideSelection, ScenePerson
from ..selection.suggest import ELIGIBLE_CLASSES, half_of
from ..teams.models import TEAM_LABELS
from ..world.models import WorldObject, WorldScene
from .attack import AttackFrame, resolve_attack
from .body_parts import EligibleBody, arm_points, eligible_body, parts_of
from .boundary import offside_line
from .corrections import OffsideCorrections, choice_note, corrected_point
from .models import (
    AttackerMargin,
    Classification,
    EligiblePoint,
    ErrorBasis,
    ErrorComponent,
    ErrorSource,
    MarginUncertainty,
    OffsideInputs,
    OffsideLine,
    OffsideResult,
    PartMargin,
)
from .opponents import body_notes, off_the_pitch
from .uncertainty import (
    BALL_KEY,
    BALL_PATH_RMS_PX,
    DEFAULT_SIGMA_M,
    LINE_KEY,
    RANGE_SIGMAS,
    ErrorInputs,
    Perturbation,
    ball_errors,
    calibration_errors,
    contact_errors,
    contact_sigma_frames,
    pose_sigma,
    position_sigma,
    propagate,
)


def why_attacker(person: ScenePerson, selection: OffsideSelection) -> str | None:
    """Why a person of the scene is measured as an attacker (``None``: they
    are not one). The passer cannot be offside from their own pass."""
    if person.class_name not in ELIGIBLE_CLASSES or selection.attack.team is None:
        return None
    member = selection.member(person.key)
    if member is not None and member.source == "corrected":
        if member.role == "attacker":
            return "set as an attacker by you"
        return None
    if member is not None and member.role == "passer":
        return None
    if person.team == selection.attack.team:
        return f"in {TEAM_LABELS[selection.attack.team]}, the attacking team"
    return None


def part_margins(placed: WorldObject, body: EligibleBody, frame: AttackFrame, line_x: float) -> list[PartMargin]:
    """Every eligible point against the boundary: each part's most forward
    one, the most forward part first."""
    along = np.asarray(frame.attack_x(body.points[:, 0]), np.float64)
    if body.source == "ground":
        labels = [("ground position", None)] * len(along)
    else:
        labels = parts_of(placed, body.points)
    out: dict[str, PartMargin] = {}
    for k in np.argsort(-along, kind="stable"):
        part, level = labels[k]
        if part in out:
            continue
        x = round(float(along[k]), 4)
        out[part] = PartMargin(margin_m=round(x - line_x, 4), point=EligiblePoint(
            world_m=tuple(round(float(v), 4) for v in body.points[k]), attack_x_m=x, part=part, confidence=level))
    return list(out.values())


def with_choice(parts: list[PartMargin], point: EligiblePoint, line_x: float) -> list[PartMargin]:
    """The parts with the user's point of one of them leading."""
    mine = PartMargin(point=point, margin_m=round(point.attack_x_m - line_x, 4))
    return [mine, *(p for p in parts if p.point.part not in (point.part, "ground position"))]


def margin_function(key: str, lead_x: float, inputs: OffsideInputs, length_m: float, boundary: OffsideLine):
    """The margin when people and the ball are moved along the attack
    (``uncertainty.propagate``): the opponents ranked again, the boundary
    chosen again. A second-last opponent the user named stays the one, and
    a boundary the user moved stays that far from the calculated one."""
    opponents = [(o.key, o.goal_side.attack_x_m) for o in inputs.opponents]
    index = 1 - (inputs.hidden.count if inputs.hidden is not None else 0)
    ball = inputs.ball.attack_x_m if inputs.ball is not None else None
    second = inputs.second_last
    named = second.key if second is not None and second.status == "chosen" else None

    def margin(shifts: Mapping[str, float]) -> float:
        if boundary.set_by == "user" and boundary.moved_m is None:
            return lead_x + shifts.get(key, 0.0) - boundary.attack_x_m - shifts.get(LINE_KEY, 0.0)
        at = {k: min(x + shifts.get(k, 0.0), length_m) for k, x in opponents}
        ranked = sorted(at.values(), reverse=True)
        line = [at[named]] if named is not None else [ranked[index]] if 0 <= index < len(ranked) else []
        if ball is not None:
            line.append(ball + shifts.get(BALL_KEY, 0.0))
        return lead_x + shifts.get(key, 0.0) - max(line) - (boundary.moved_m or 0.0)

    return margin


def _components(sigmas: Mapping[ErrorSource, float], inputs: OffsideInputs, errors: ErrorInputs,
                key: str) -> list[ErrorComponent]:
    known = key in errors.speeds
    ms = 1000 * contact_sigma_frames(errors.suggested_frame) * errors.frame_interval_s
    automatic = errors.calibrated_automatically and len(errors.camera_covariance) > 0
    bodies = inputs.approach is not None
    about: dict[ErrorSource, tuple[ErrorBasis, str]] = {
        "pitch_calibration": ("measured", "The camera's own errors on the pitch, scaled to what annotated frames show.")
        if automatic else ("partly", "Taken to be at least that of an automatic calibration: a manual one's was not "
                                     "measured."),
        "camera_model": ("measured", "What a wrong camera does to points above the pitch.") if automatic
        else ("partly", "What a wrong camera does to points above the pitch, as for an automatic calibration."),
        "player_localization": ("measured", "Where the attacker and the opponents stand."),
        "pose_estimation": ("partly", "Where the body part is: measured across the view, assumed twice that along it.")
        if bodies else ("assumed", "No bodies: how far a body reaches from where it stands."),
        "ball_localization": ("partly", "The ball's pixel, and its height above the pitch."),
        "contact_time": ("partly", f"The ball played {ms:.0f} ms earlier or later, "
                         + ("at the players' own speeds." if known else "at usual speeds (no track of this player).")),
    }
    return sorted((ErrorComponent(source=s, sigma_m=round(sigmas.get(s, 0.0), 4), basis=basis, detail=detail)
                   for s, (basis, detail) in about.items()), key=lambda c: -c.sigma_m)


def _half(lead_x: float, spread: float, selection: OffsideSelection, frame: AttackFrame) -> str:
    """``own``, ``opponents`` or ``unsure`` for the most forward point,
    within its uncertainty."""
    depth = frame.goal_distance(lead_x)
    halves = {half_of(max(depth + d, 0.0), frame.direction, frame.length_m, 0.0, selection.pitch)
              for d in (-spread, spread)}
    return halves.pop() if len(halves) == 1 else "unsure"


def _cm(m: float) -> str:
    return f"{100 * m:.0f} cm"


def _range(m: float) -> str:
    """Never rounded down, as the app shows it."""
    return f"±{math.ceil(100 * m - 1e-6)} cm"


def classify(margin_m: float, range_m: float, complete: bool, half: str) -> tuple[Classification, str]:
    """What can be said of a margin, and why."""
    if half == "own":
        return "onside_position", "In their own half, where nobody is in an offside position."
    if margin_m < -range_m:
        return "onside_position", f"Behind the boundary by {_cm(-margin_m)}, more than the uncertainty of {_range(range_m)}."
    if margin_m <= range_m:
        return "indeterminate", f"The margin is within its uncertainty of {_range(range_m)}: it could be on either side."
    if not complete:
        return "indeterminate", ("Beyond what is known of the boundary, but the real one may be nearer the goal line: "
                                 "the ball or the second-last opponent is missing.")
    if half == "unsure":
        return "indeterminate", "Beyond the boundary, but they may be in their own half: the halfway line is too close to tell."
    return "offside_position", f"Beyond the boundary by {_cm(margin_m)}, more than the uncertainty of {_range(range_m)}."


def _rate(key: str, line: OffsideLine, errors: ErrorInputs, sign: int) -> float | None:
    """How fast the margin changes. Not at a boundary the ball sets: its
    speed is another one before and after it is played."""
    if key not in errors.speeds or line.key not in errors.speeds:
        return None
    return round(sign * (errors.speeds[key] - errors.speeds[line.key]), 3)


def offside_result(inputs: OffsideInputs, selection: OffsideSelection, scene: WorldScene,
                   meshes: Mapping[str, np.ndarray] | None = None,
                   errors: ErrorInputs = ErrorInputs(),
                   corrections: OffsideCorrections = OffsideCorrections()) -> OffsideResult | None:
    """The boundary and every attacker's margin, from the inputs
    (``inputs.offside_inputs``, with the same scene, meshes and
    corrections). ``None`` while the attack is not chosen."""
    resolved = resolve_attack(selection)
    if resolved is None or inputs.attack is None:
        return None
    attack, frame = resolved
    line = offside_line(inputs, frame, corrections.boundary_x_m)
    cautions = _cautions(inputs, line)
    if line is None:
        return OffsideResult(line=None, cautions=cautions)

    measured, outside = [], []
    for person in selection.people:
        reason, placed = why_attacker(person, selection), scene.object(person.key)
        if reason is None or placed is None:
            continue
        if off_the_pitch(person, selection, frame, attack.goal_line_known) is not None:
            outside.append(person.key)
            continue
        vertices = (meshes or {}).get(placed.body.mesh) if placed.body is not None else None
        body = eligible_body(placed, vertices)
        parts, chosen = part_margins(placed, body, frame, line.attack_x_m), []
        if (wanted := corrections.parts.get(person.key)) is not None:
            point, problem = corrected_point(placed, body, frame, wanted, corrections.camera)
            chosen = [problem if point is None else choice_note(point, parts[0].point)]
            parts = parts if point is None else with_choice(parts, point, line.attack_x_m)
        measured.append((person, placed, reason, body, parts, arm_points(placed, vertices), chosen))

    # One error moves the attackers and the opponents alike, so they are perturbed together.
    points = {o.key: o.goal_side.world_m for o in inputs.opponents}
    points |= {person.key: parts[0].point.world_m for person, _, _, _, parts, *_ in measured}
    people = list(points)
    ball_speed = None
    shared: list[Perturbation] = []
    if inputs.ball is not None:
        points[BALL_KEY] = inputs.ball.world_m
        placed_ball = scene.object(BALL_KEY)
        path = placed_ball.ball.trajectory if placed_ball is not None and placed_ball.ball is not None else None
        if path is not None and path.rms_px <= BALL_PATH_RMS_PX:
            ball_speed = path.velocity_m_s[0]
        shared += ball_errors(inputs.ball, selection.ball.image if selection.ball is not None else None, errors)
    shared += calibration_errors(points, errors, frame.sign)
    shared += [p for p in contact_errors(people, ball_speed, errors, frame.sign)
               if inputs.ball is not None or BALL_KEY not in p.shifts]
    if line.set_by == "user" and line.moved_m is None:
        shared.append(Perturbation("player_localization", {LINE_KEY: DEFAULT_SIGMA_M}))
    for o in inputs.opponents:
        shared.append(Perturbation("player_localization", {o.key: o.sigma_position_m}))
        shared.append(Perturbation("pose_estimation", {o.key: o.sigma_pose_m}))

    attackers = []
    for person, placed, reason, body, parts, arms, chosen in measured:
        lead = parts[0]
        where, pose = position_sigma(person, placed), pose_sigma(placed, body.source, lead.point, scene.camera)
        own = [Perturbation("player_localization", {person.key: where}), Perturbation("pose_estimation", {person.key: pose})]
        sigmas = propagate(margin_function(person.key, lead.point.attack_x_m, inputs, frame.length_m, line),
                           [*shared, *own])
        sigma = math.sqrt(sum(v ** 2 for v in sigmas.values()))
        spread = RANGE_SIGMAS * sigma
        half = _half(lead.point.attack_x_m, spread, selection, frame)
        classification, explanation = classify(lead.margin_m, spread, line.complete, half)
        arm = float(np.max(frame.attack_x(arms[:, 0]))) - lead.point.attack_x_m if len(arms) else 0.0
        member = selection.member(person.key)
        attackers.append(AttackerMargin(
            key=person.key, team=person.team, goalkeeper=person.class_name == "goalkeeper", reason=reason,
            selected=member is not None and member.role == "attacker", geometry=body.source, points=len(body.points),
            margin_m=lead.margin_m, leading=lead, parts=parts, arm_beyond_m=round(arm, 4) if arm > 0 else None,
            feet_margin_m=round(float(frame.attack_x(placed.pitch_m[0])) - line.attack_x_m, 4),
            sigma_position_m=round(where, 4), sigma_pose_m=round(pose, 4),
            uncertainty=MarginUncertainty(sigma_m=round(sigma, 4), range_m=round(spread, 4),
                                          components=_components(sigmas, inputs, errors, person.key),
                                          rate_m_s=_rate(person.key, line, errors, frame.sign)),
            chance_beyond=round(0.5 * (1 + math.erf(lead.margin_m / (sigma * math.sqrt(2)))), 4)
            if line.complete and sigma > 0 else None,
            classification=classification, explanation=explanation,
            notes=[*chosen, *body_notes(body, lead.point, placed)]))
    attackers.sort(key=lambda a: (-a.margin_m, a.key))
    return OffsideResult(line=line, attackers=attackers, off_pitch=outside, cautions=cautions)


def _cautions(inputs: OffsideInputs, line: OffsideLine | None) -> list[str]:
    """What the result rests on that no margin's uncertainty counts."""
    out = []
    if line is None:
        out.append("Neither the ball nor a second-last opponent is known: there is no boundary to measure from.")
    elif not line.complete:
        out.append(line.reason)
    elif line.set_by == "user":
        out.append("You put the boundary there. " + (
            "The uncertainty is still that of the calculated one: a line drawn by eye is not more certain."
            if line.moved_m is not None else "Its own error is taken to be half a metre."))
    second = inputs.second_last
    if second is not None and second.status == "assumed" and (line is None or line.set_by != "user"):
        out.append(f"The boundary assumes one more opponent out of view, nearer the goal line than {second.key}.")
    if inputs.ball is not None and inputs.ball.state == "unknown" and line is not None and line.set_by == "ball":
        out.append("The ball sets the boundary, and nothing says whether it was on the ground or in the air.")
    return out

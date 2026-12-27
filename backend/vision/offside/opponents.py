"""The opponents in order from the goal they defend, and the second-last.

The second-last opponent is a matter of position only. Every opponent
counts, a goalkeeper like anyone else: usually the last one, but one who
has come forward can be the second-last or further back, and then two
outfield players are the last two. Each opponent is ranked by their own
most goal-side eligible point (``body_parts``), not by their feet, and not
by their place in any list.

**Opponents out of the frame.** A broadcast frame often leaves the
defending goal out. When no opponent in view is a goalkeeper and the middle
of the goal is not in the frame, the goalkeeper is taken to be out of view
and nearer the goal line than everyone in view; the last opponent *in view*
is then the second-last. That is an assumption, reported as one, and the
user can say how many there are instead (0, 1 or 2).

**Off the pitch.** Someone standing clearly outside the lines is left out,
and said to be: in broadcast frames that is an assistant referee, a
photographer or a steward whom the detector took for a player. Law 11 does
count a defending player who has left the field without the referee's
permission, as on the goal line or touchline, so a goalkeeper, and anyone
the user sets as a defender, counts there too; a position beyond the goal
line is taken to be on it. One who is off it with the referee's permission,
being treated or sent off, does not count: that cannot be seen in the frame,
so it is the user's to say of anyone (``OffsideCorrections.counted``), in
either direction.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence

import numpy as np

from ..selection.models import OffsideSelection, ScenePerson
from ..selection.suggest import ELIGIBLE_CLASSES
from ..teams.models import TEAM_LABELS
from ..world.models import WorldCamera, WorldObject, WorldScene
from .attack import AttackFrame
from .body_parts import EligibleBody, eligible_body, part_of
from .corrections import OffsideCorrections, choice_note, corrected_point
from .models import EligiblePoint, HiddenOpponents, OpponentPosition, SecondLastOpponent
from .uncertainty import pose_sigma, position_sigma

#: Two opponents closer than this many sigmas of their difference cannot
#: be told apart.
CLOSE_SIGMAS = 2.0
#: A body kept this far (m) from the feet the frame shows is pointed out.
BODY_OFFSET_M = 1.0
#: Standing further than this (m) outside the lines, beyond what the
#: position's own error explains, is off the pitch. A choice.
OUTSIDE_M = 0.5


def why_opponent(person: ScenePerson, selection: OffsideSelection, frame: AttackFrame) -> str | None:
    """Why a person of the scene is an opponent of the attacking team
    (``None``: they are not one). A role the user set decides first, then
    the team, and a goalkeeper in no team belongs to the goal they are
    nearer to."""
    if person.class_name not in ELIGIBLE_CLASSES or selection.attack.team is None:
        return None
    member = selection.member(person.key)
    role = member.role if member is not None else None
    if role is not None and member.source == "corrected":
        return "set as a defender by you" if role == "defender" else None
    if role == "passer":
        return None
    defending = 1 - selection.attack.team
    if person.team == defending:
        return f"in {TEAM_LABELS[defending]}, the defending team"
    if (person.team is None and person.class_name == "goalkeeper"
            and frame.attack_x(person.pitch_m[0]) > frame.length_m / 2):
        return "a goalkeeper in no team, in the half under attack"
    return None


def off_the_pitch(person: ScenePerson, selection: OffsideSelection, frame: AttackFrame, goal_line_known: bool) -> float | None:
    """How far (m) outside the lines someone stands when that is too far to
    be a player in the game, or ``None``. Never a goalkeeper, nor someone
    whose role the user set."""
    member = selection.member(person.key)
    by_user = member is not None and member.role is not None and member.source == "corrected"
    if by_user or person.class_name == "goalkeeper":
        return None
    distance = outside_by(person, selection, frame, goal_line_known)
    return distance if distance > OUTSIDE_M + (person.uncertainty_m or 0.0) else None


def outside_by(person: ScenePerson, selection: OffsideSelection, frame: AttackFrame, goal_line_known: bool) -> float:
    """How far (m) a person stands outside the attacked goal line or a
    touchline (0: inside, or that line's place is only assumed)."""
    x, z = frame.attack_x(person.pitch_m[0]), person.pitch_m[1]
    out = [0.0]
    if goal_line_known:
        out.append(x - frame.length_m)
    if selection.pitch is None or selection.pitch.width_known:
        out += [-z, z - frame.width_m]
    return max(out)


def off_pitch(selection: OffsideSelection, frame: AttackFrame, goal_line_known: bool = True,
              counted: Mapping[str, bool] = {}) -> dict[str, float]:
    """The people who would be opponents but stand off the pitch, and by how
    much (``off_the_pitch``); not those of whom the user said whether they count."""
    return {p.key: distance for p in selection.people if why_opponent(p, selection, frame) is not None
            and p.key not in counted and (distance := off_the_pitch(p, selection, frame, goal_line_known)) is not None}


def goal_side_point(body: EligibleBody, person: WorldObject, frame: AttackFrame) -> EligiblePoint:
    """The eligible point nearest the attacked goal line."""
    along = frame.attack_x(body.points[:, 0])
    k = int(np.argmax(along))
    point = body.points[k]
    part, level = part_of(person, point) if body.source != "ground" else ("ground position", None)
    return EligiblePoint(world_m=tuple(round(float(v), 4) for v in point), attack_x_m=round(float(along[k]), 4),
                         part=part, confidence=level)


def body_notes(body: EligibleBody, point: EligiblePoint, placed: WorldObject) -> list[str]:
    """What makes a person's measured position doubtful."""
    notes = []
    if point.origin == "marked":
        return notes
    if body.source == "ground":
        notes.append("No reconstructed body: measured where they stand, not at the body part nearest the goal.")
    else:
        if body.source == "joints":
            notes.append("Measured at the body's landmarks, which lie inside it: its surface reaches a little further.")
        offset = placed.alignment.offset_m
        if offset is not None and placed.alignment.mode == "kept" and offset > BODY_OFFSET_M:
            notes.append(f"Their body stands {offset:.1f} m from the feet the frame shows.")
        if point.confidence == "low":
            notes.append(f"The deciding part ({point.part}) is hidden or poorly seen in the frame: its place is a guess.")
    return notes


def _position(person: ScenePerson, placed: WorldObject, reason: str, frame: AttackFrame, vertices: np.ndarray | None,
              goal_line_known: bool, camera: WorldCamera | None, corrections: OffsideCorrections) -> OpponentPosition:
    body = eligible_body(placed, vertices)
    point = goal_side_point(body, placed, frame)
    chosen = []
    if (wanted := corrections.parts.get(person.key)) is not None:
        corrected, problem = corrected_point(placed, body, frame, wanted, corrections.camera)
        chosen = [problem if corrected is None else choice_note(corrected, point)]
        point = corrected or point
    where, pose = position_sigma(person, placed), pose_sigma(placed, body.source, point, camera)
    notes = [*chosen, *body_notes(body, point, placed)]
    beyond = goal_line_known and point.attack_x_m > frame.length_m
    if beyond:
        notes.append("Beyond the goal line: counted as on it.")
    x = min(point.attack_x_m, frame.length_m)
    return OpponentPosition(
        key=person.key, team=person.team, goalkeeper=person.class_name == "goalkeeper", reason=reason,
        geometry=body.source, points=len(body.points), goal_side=point, attack_x_m=x,
        goal_distance_m=round(frame.length_m - x, 4), beyond_goal_line=beyond,
        feet_attack_x_m=round(float(frame.attack_x(placed.pitch_m[0])), 4), sigma_m=round(math.hypot(where, pose), 4),
        sigma_position_m=round(where, 4), sigma_pose_m=round(pose, 4), rank=0, notes=notes)


def rank_opponents(selection: OffsideSelection, scene: WorldScene, frame: AttackFrame,
                   meshes: Mapping[str, np.ndarray], goal_line_known: bool = True,
                   corrections: OffsideCorrections = OffsideCorrections()) -> list[OpponentPosition]:
    """Every opponent in view and on the pitch, nearest the attacked goal
    line first.
    ``meshes``: the stored bodies' vertices by mesh name."""
    found, outside = [], off_pitch(selection, frame, goal_line_known, corrections.counted)
    for person in selection.people:
        if person.key in outside or not corrections.counted.get(person.key, True):
            continue
        reason = why_opponent(person, selection, frame)
        placed = scene.object(person.key)
        if reason is None or placed is None:
            continue
        vertices = meshes.get(placed.body.mesh) if placed.body is not None else None
        found.append(_position(person, placed, reason, frame, vertices, goal_line_known, scene.camera, corrections))
    # Level on the goal line: the one whose body reaches further first.
    found.sort(key=lambda o: (-o.attack_x_m, -o.goal_side.attack_x_m, o.key))
    return [o.model_copy(update={"rank": i}) for i, o in enumerate(found, start=1)]


# --- opponents out of the frame ------------------------------------------------


def _inside(points: np.ndarray, polygon: np.ndarray) -> np.ndarray:
    """Which points ``(N, 2)`` are inside a polygon ``(M, 2)`` (even-odd rule)."""
    x, y = points[:, 0], points[:, 1]
    inside = np.zeros(len(points), bool)
    for (x0, y0), (x1, y1) in zip(polygon, np.roll(polygon, -1, axis=0)):
        crosses = (y0 > y) != (y1 > y)
        if crosses.any():
            inside[crosses] ^= x[crosses] < x0 + (y[crosses] - y0) * (x1 - x0) / (y1 - y0)
    return inside


def _footprint(scene: WorldScene) -> np.ndarray | None:
    """The part of the pitch plane the frame shows, as a polygon."""
    frustum = scene.camera.frustum if scene.camera is not None else None
    if frustum is None or len(frustum.footprint_m) < 3:
        return None
    return np.array(frustum.footprint_m, np.float64)


def goal_in_view(scene: WorldScene, frame: AttackFrame) -> bool | None:
    """Whether the frame shows the middle of the attacked goal's line."""
    polygon = _footprint(scene)
    if polygon is None:
        return None
    return bool(_inside(np.array([[frame.goal_line_x_m, frame.width_m / 2]]), polygon)[0])


def goal_side_in_view(scene: WorldScene, frame: AttackFrame, attack_x: float) -> float | None:
    """The share of the pitch between ``attack_x`` and the attacked goal
    line that the frame shows."""
    polygon = _footprint(scene)
    if polygon is None or frame.length_m - attack_x < 0.1:
        return None
    x, z = np.meshgrid(np.linspace(attack_x, frame.length_m, 42)[1:-1], np.linspace(0, frame.width_m, 70)[1:-1])
    # attack_x is its own inverse.
    return float(_inside(np.column_stack([frame.attack_x(x.ravel()), z.ravel()]), polygon).mean())


def hidden_opponents(selection: OffsideSelection, scene: WorldScene, frame: AttackFrame,
                     opponents: list[OpponentPosition], not_counted: Sequence[str] = ()) -> HiddenOpponents:
    """How many opponents are taken to be out of the frame, nearer the goal
    line than everyone in view. ``not_counted``: opponents the user left out;
    a goalkeeper among them is not out of view all the same."""
    visible = goal_in_view(scene, frame)
    keepers = [o.key for o in opponents if o.goalkeeper]
    keepers += [p.key for p in selection.people if p.key in not_counted and p.class_name == "goalkeeper"]
    if keepers:
        automatic, reason = 0, f"the goalkeeper ({', '.join(keepers)}) is in view"
    elif visible:
        automatic, reason = 0, "the goal is in the frame and no goalkeeper was found"
    elif visible is None:
        automatic, reason = 1, ("no goalkeeper is in view, and without a full camera it is not known whether the "
                                "frame shows the goal")
    else:
        automatic, reason = 1, "no goalkeeper is in view and the goal is out of the frame"
    user = selection.opponents_out_of_view
    return HiddenOpponents(count=automatic if user is None else user, source="automatic" if user is None else "corrected",
                           automatic_count=automatic, reason=reason, goal_in_view=visible)


# --- the second-last opponent ---------------------------------------------------


def second_last_opponent(opponents: list[OpponentPosition], hidden: HiddenOpponents,
                         chosen: str | None = None) -> SecondLastOpponent:
    """The second-last opponent, counting ``hidden`` ones behind everyone in
    view. ``opponents``: ranked (``rank_opponents``). ``chosen``: the one the
    user named, if they are an opponent in view."""
    ranked = _by_order(opponents, hidden)
    named = next((o for o in opponents if o.key == chosen), None)
    if named is None:
        return ranked
    order = f"the order gives {ranked.key}" if ranked.key is not None else "the order gives none"
    return SecondLastOpponent(
        status="chosen", key=named.key, attack_x_m=named.attack_x_m, goal_distance_m=named.goal_distance_m,
        sigma_m=named.sigma_m, reason=f"Chosen by you ({'as the order gives' if ranked.key == named.key else order}).")


def _by_order(opponents: list[OpponentPosition], hidden: HiddenOpponents) -> SecondLastOpponent:
    index = 1 - hidden.count
    if index < 0:
        return SecondLastOpponent(status="missing", reason="The last two opponents are both out of view.")
    if index >= len(opponents):
        seen = "No opponent is" if not opponents else "Only one opponent is"
        return SecondLastOpponent(status="missing", reason=f"{seen} in view, so there is no second-last one to "
                                                           "measure from.")
    chosen = opponents[index]
    close = [o.key for o in opponents if o.key != chosen.key
             and abs(o.attack_x_m - chosen.attack_x_m) <= CLOSE_SIGMAS * math.hypot(o.sigma_m, chosen.sigma_m)]
    if hidden.count == 0:
        reason = f"Second nearest the goal line of the {len(opponents)} opponents in view (the last is {opponents[0].key})."
    else:
        who = "you said one opponent is out of view" if hidden.source == "corrected" else hidden.reason
        reason = f"The nearest to the goal line of the opponents in view, with one more behind them: {who}."
    return SecondLastOpponent(
        status="assumed" if hidden.count > 0 and hidden.source == "automatic" else "identified", key=chosen.key,
        attack_x_m=chosen.attack_x_m, goal_distance_m=chosen.goal_distance_m, sigma_m=chosen.sigma_m, close=close,
        reason=reason)

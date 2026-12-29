"""The system's suggested selection, from where everyone stands.

Order, each step taking what the user fixed as given (``Fixed``):

1. **Passer**: the player (with a team) nearest the ball, if within
   ``passer_radius_m``. The incident frame is the moment the ball is
   played, so the passer's foot is at the ball; ground positions are the
   midpoint of the feet, so a reach of a metre or so is normal. Nobody that
   near: whoever the ball is on in the picture (``on``), within twice that (from
   a low camera, 30 cm of the ball's height is two metres of its place). When an
   opponent is as near as can be told (``passer_tie_m``, and for a ball in
   the air what its height leaves open of its place: a header or a
   tackle both go for), a few centimetres must not decide who attacks: the
   one whose team stands farther from the attacked goal is taken, and both
   are reported (``contested``).
2. **Direction**: a goalkeeper within ``keeper_zone_m`` of a goal line
   (taken to be the defending one, unless the user put them in the
   attacking team); else the half the players stand in, since broadcast
   footage of an offside incident looks at the attacked goal.
3. **Attacking team**: the passer's; else the team that stands farther
   from the attacked goal on average (defenders are goal-side).
4. **Defenders**: the opponents (the defending team, and goalkeepers with
   no team in the attacked half) by distance from the attacked goal line
   (``depth``): the last two always, then any within ``margin_m`` of the
   second-last. When the goalkeeper is out of view, the last *visible*
   opponent may be the real second-last, so both are kept.
5. **Attackers**: the attacking team's players (not the passer) in the
   opponents' half, nearer the goal than the line (the second-last
   opponent, or the ball when it is nearer the goal) or within
   ``margin_m`` behind it.

**Pitch length not known.** When the calibration assumed the length (only
one end of the pitch was in view, and none was entered for the video), the
halfway line is only known to be 45-60 m from either goal line (an
11-a-side pitch is 90-120 m long). Positions are exact from the goal line
the frame shows (``PitchKnowledge.anchor_end``), so an attacker is in their
own half only when that holds for every length in the range, and a player
between the two is suggested as before but noted as possibly in their own
half.

``margin_m`` (2 m) is a choice, not a measurement: the ground positions are
feet, about 0.5 m one-sigma from the box when the feet are hidden
(docs/experiments/ground-positions.md), and a leaning head or torso can be
another half metre ahead of the feet; 2 m leaves room for both. Everything
is a suggestion for the user to correct.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field

from .models import (
    AttackDirection,
    OffsideRole,
    Point2,
    ScenePerson,
    SelectionSettings,
    SuggestionLine,
)
from ..calibration.models import PitchKnowledge
from ..teams.models import TEAM_LABELS, TeamId

#: Roles that can take part: outfield players, goalkeepers and people of
#: unknown role (a COCO detector's). Referees and others cannot.
ELIGIBLE_CLASSES = frozenset({"player", "goalkeeper", "person"})
#: Where the halfway line can be from a goal line when the length is not
#: known: half of an 11-a-side pitch's 90-120 m.
HALFWAY_RANGE_M = (45.0, 60.0)
#: The two teams' mean distances from the goal differ by at least this (m)
#: when they say which team attacks.
TELLING_DEPTH_M = 1.0
UNSURE_HALF = ("may be in their own half: the pitch length is not known, so the halfway line is only known to be "
               "45-60 m from the goal line")


def half_of(depth: float, direction: AttackDirection, length: float, margin: float,
            pitch: PitchKnowledge | None) -> str:
    """``own`` when a player ``depth`` m from the attacked goal line is in
    their own half (beyond ``margin`` past the halfway line), ``opponents``
    when not, ``unsure`` when it depends on a length that is not known."""
    if pitch is None or pitch.length_known:
        return "own" if depth > length / 2 + margin else "opponents"
    lo, hi = HALFWAY_RANGE_M
    if pitch.anchor_end is None or pitch.anchor_end == direction:
        # Exact from the attacked goal line.
        if depth > hi + margin:
            return "own"
        return "unsure" if depth > lo + margin else "opponents"
    # Exact from the other goal line: the attacking team's own.
    own_end = length - depth
    if own_end < lo - margin:
        return "own"
    return "unsure" if own_end < hi - margin else "opponents"


@dataclass(frozen=True)
class Fixed:
    """What the user decided, which the suggestion builds on."""

    team: TeamId | None = None
    direction: AttackDirection | None = None
    passer: str | None = None
    #: People the user gave another role (or none), so not the passer.
    not_passer: frozenset[str] = frozenset()


@dataclass(frozen=True)
class Suggestion:
    team: TeamId | None
    team_reason: str | None
    direction: AttackDirection | None
    direction_reason: str | None
    passer: str | None
    #: ``key -> (role, reason)`` for every eligible person once the team
    #: and direction are known.
    roles: dict[str, tuple[OffsideRole | None, str | None]] = field(default_factory=dict)
    depths: dict[str, float] = field(default_factory=dict)
    line: SuggestionLine | None = None
    warnings: list[str] = field(default_factory=list)
    contested: tuple[str, ...] = ()


def depth_of(x: float, direction: AttackDirection, length: float) -> float:
    """Distance from the attacked goal line along the pitch (m)."""
    return x if direction == "left" else length - x


def team_name(team: TeamId | None) -> str:
    return "no team" if team is None else TEAM_LABELS[team]


def _distance(a: Point2, b: Point2) -> float:
    return ((a[0] - b[0]) ** 2 + (a[1] - b[1]) ** 2) ** 0.5


def _side(direction: AttackDirection) -> str:
    return "left" if direction == "left" else "right"


def _nearer_goal(keeper: ScenePerson, length: float) -> AttackDirection:
    return "left" if keeper.pitch_m[0] < length / 2 else "right"


def _mean_depths(eligible: Sequence[ScenePerson], direction: AttackDirection, length: float) -> dict[int, float]:
    """Each team's outfield players' mean distance from the attacked goal
    line; a team with none in view is left out."""
    means = {}
    for t in (0, 1):
        outfield = [p for p in eligible if p.team == t and p.class_name != "goalkeeper"]
        if outfield:
            means[t] = sum(depth_of(p.pitch_m[0], direction, length) for p in outfield) / len(outfield)
    return means


def _attacker_of(nearest: ScenePerson, rival: ScenePerson, eligible: Sequence[ScenePerson], keeper: ScenePerson | None,
                 length: float, fixed: Fixed) -> ScenePerson:
    """Which of two opponents as near the ball plays it: the one whose team
    stands farther from the attacked goal, on average (defenders are
    goal-side); the nearer one when that tells nothing."""
    direction = fixed.direction or (_nearer_goal(keeper, length) if keeper is not None else (
        "left" if sum(p.pitch_m[0] for p in eligible) / len(eligible) < length / 2 else "right"))
    means = _mean_depths(eligible, direction, length)
    if len(means) < 2 or abs(means[0] - means[1]) < TELLING_DEPTH_M:
        return nearest
    attacking = 0 if means[0] > means[1] else 1
    return nearest if nearest.team == attacking else rival


def suggest(people: Sequence[ScenePerson], ball: Point2 | None, length: float, fixed: Fixed = Fixed(),
            settings: SelectionSettings = SelectionSettings(), pitch: PitchKnowledge | None = None,
            ball_sigma_m: float = 0.0, on: str | None = None) -> Suggestion:
    """``ball_sigma_m``: one sigma of the ball's place on the pitch from its height;
    ``on``: the person it is on in the picture."""
    eligible = [p for p in people if p.class_name in ELIGIBLE_CLASSES]
    by_key = {p.key: p for p in people}
    warnings: list[str] = []

    keepers = [p for p in eligible if p.class_name == "goalkeeper"]
    keeper = min(keepers, key=lambda p: min(p.pitch_m[0], length - p.pitch_m[0]), default=None)
    if keeper is not None and min(keeper.pitch_m[0], length - keeper.pitch_m[0]) > settings.keeper_zone_m:
        keeper = None  # too far from either goal line to show which it defends

    # 1. Passer.
    contested: tuple[str, ...] = ()
    passer, passer_reason = fixed.passer, ("set by you" if fixed.passer else None)
    if passer is None and ball is not None:
        candidates = [p for p in eligible if p.team is not None and p.key not in fixed.not_passer]
        if fixed.team is not None:
            candidates = [p for p in candidates if p.team == fixed.team]
        nearest = min(candidates, key=lambda p: _distance(p.pitch_m, ball), default=None)
        if nearest is not None:
            d = _distance(nearest.pitch_m, ball)
            if d <= settings.passer_radius_m:
                passer, passer_reason = nearest.key, f"nearest player to the ball ({d:.1f} m)"
                rival = min((p for p in candidates if p.team != nearest.team),
                            key=lambda p: _distance(p.pitch_m, ball), default=None)
                reach = min(settings.passer_radius_m, d + settings.passer_tie_m + ball_sigma_m)
                if rival is not None and _distance(rival.pitch_m, ball) <= reach:
                    taken = _attacker_of(nearest, rival, eligible, keeper, length, fixed)
                    other = rival if taken is nearest else nearest
                    contested = (taken.key, other.key)
                    if taken is rival:
                        passer, passer_reason = rival.key, (
                            f"as near the ball as {nearest.key} ({_distance(rival.pitch_m, ball):.1f} m and {d:.1f} m), "
                            "and their team stands farther from the goal")
                    warnings.append(f"{taken.key} and {other.key} are about as near the ball: {taken.key} is taken to "
                                    "play it. Check it, as it decides which team attacks.")
            elif (seen := next((p for p in candidates if p.key == on), None)) is not None and (
                    _distance(seen.pitch_m, ball) <= 2 * settings.passer_radius_m):
                passer, passer_reason = seen.key, f"the ball is on them in the picture ({_distance(seen.pitch_m, ball):.1f} m from it)"
            else:
                warnings.append(f"No player is within {settings.passer_radius_m:.0f} m of the ball "
                                f"(nearest: {nearest.key}, {d:.1f} m); choose the passer.")
    elif ball is None and passer is None:
        warnings.append("No ball: put the ball on the frame, or choose the passer.")
    passer_team = by_key[passer].team if passer is not None and passer in by_key else None
    team_hint = fixed.team if fixed.team is not None else passer_team

    # 2. Direction.
    direction, direction_reason = fixed.direction, ("set by you" if fixed.direction else None)
    if direction is None:
        if keeper is not None:
            near = _nearer_goal(keeper, length)
            own = keeper.team is not None and team_hint is not None and keeper.team == team_hint
            direction = ("right" if near == "left" else "left") if own else near
            gap = min(keeper.pitch_m[0], length - keeper.pitch_m[0])
            direction_reason = (f"goalkeeper {keeper.key} is {gap:.0f} m from the {_side(near)} goal line"
                                + (", and is the attacking team's" if own else ""))
        elif eligible:
            mean_x = sum(p.pitch_m[0] for p in eligible) / len(eligible)
            direction = "left" if mean_x < length / 2 else "right"
            direction_reason = f"the players stand in the {_side(direction)} half (mean x {mean_x:.1f} m)"

    # 3. Attacking team.
    team, team_reason = fixed.team, ("set by you" if fixed.team is not None else None)
    if team is None and passer_team is not None:
        team, team_reason = passer_team, f"the passer's ({passer}) team"
    if team is None and direction is not None:
        means = _mean_depths(eligible, direction, length)
        if len(means) == 2 and abs(means[0] - means[1]) > 1e-6:
            defending = 0 if means[0] < means[1] else 1
            team = 1 - defending
            team_reason = (f"{TEAM_LABELS[defending]} stands nearer the {_side(direction)} goal on average "
                           f"({means[defending]:.1f} m against {means[team]:.1f} m), so it defends")

    if direction is None:
        warnings.append("Choose the direction of attack.")
    if team is None:
        warnings.append("Choose the attacking team.")
    out = Suggestion(team=team, team_reason=team_reason, direction=direction, direction_reason=direction_reason,
                     passer=passer, warnings=warnings, contested=contested)
    if direction is not None:
        out.depths.update({p.key: depth_of(p.pitch_m[0], direction, length) for p in people})
    if team is None or direction is None:
        if passer is not None:
            out.roles[passer] = ("passer", passer_reason)
        return out

    # 4. Defenders.
    depths = out.depths
    defending = 1 - team
    half = length / 2
    opponents = sorted((p for p in eligible if p.team == defending
                        or (p.team is None and p.class_name == "goalkeeper" and depths[p.key] < half)),
                       key=lambda p: depths[p.key])
    opponents = [p for p in opponents if p.key != passer]
    line: SuggestionLine | None = None
    if not opponents:
        warnings.append(f"No opponent ({TEAM_LABELS[defending]}) is in view, so no line to measure from.")
    else:
        second = opponents[1] if len(opponents) >= 2 else opponents[0]
        if len(opponents) == 1:
            warnings.append("Only one opponent is in view; the second-last opponent may be out of the frame.")
        line_depth = depths[second.key]
        line = SuggestionLine(by="second_last_opponent" if len(opponents) >= 2 else "only_opponent",
                              key=second.key, x_m=second.pitch_m[0], depth_m=line_depth)
        for rank, p in enumerate(opponents):
            behind = depths[p.key] - line_depth
            if rank == 0:
                out.roles[p.key] = ("defender", "last opponent" if len(opponents) >= 2 else "only opponent in view")
            elif rank == 1:
                out.roles[p.key] = ("defender", "second-last opponent")
            elif behind <= settings.margin_m:
                out.roles[p.key] = ("defender", f"{behind:.1f} m behind the second-last opponent")
            else:
                out.roles[p.key] = (None, f"{behind:.1f} m behind the second-last opponent")

    # 5. Attackers.
    if line is not None:
        reference = line
        if ball is not None:
            ball_depth = depth_of(ball[0], direction, length)
            if ball_depth < line.depth_m:
                reference = SuggestionLine(by="ball", x_m=ball[0], depth_m=ball_depth)
        line = reference
        what = "the ball" if reference.by == "ball" else "the second-last opponent"
        unsure = []
        for p in eligible:
            if p.team != team or p.key == passer:
                continue
            a = depths[p.key]
            ahead = reference.depth_m - a
            where = half_of(a, direction, length, settings.margin_m, pitch)
            if where == "own":
                out.roles[p.key] = (None, "in their own half")
                continue
            if ahead >= 0:
                role, reason = "attacker", f"{ahead:.1f} m nearer the goal than {what}"
            elif -ahead <= settings.margin_m:
                role, reason = "attacker", f"{-ahead:.1f} m behind {what}"
            else:
                role, reason = None, f"{-ahead:.1f} m behind {what}"
            if where == "unsure" and role == "attacker":
                reason += f"; {UNSURE_HALF}"
                unsure.append(p.key)
            out.roles[p.key] = (role, reason)
        if unsure:
            out.warnings.append(f"{', '.join(unsure)} may be in their own half: "
                                "the pitch length is not known, so the halfway line is only known to be 45-60 m "
                                "from the goal line. Enter the length for the video if you know it.")
    if passer is not None:
        out.roles[passer] = ("passer", passer_reason)
    return Suggestion(team=out.team, team_reason=out.team_reason, direction=out.direction,
                      direction_reason=out.direction_reason, passer=out.passer, roles=out.roles, depths=out.depths,
                      line=line, warnings=out.warnings, contested=contested)

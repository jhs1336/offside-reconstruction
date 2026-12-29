"""The selection in effect: the system's suggestion with the user's
corrections on top.

The suggestion is made with what the user fixed (the attacking team, the
direction, the passer), so the rest follows a correction: choosing the
other direction moves every suggested defender and attacker with it. A
person whose role the user set keeps it, whatever the suggestion says.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field

from ..calibration.models import PitchDimensions, PitchKnowledge
from ..teams.models import TeamId, TeamKit
from .models import (
    AttackChoice,
    AttackDirection,
    OffsideRole,
    OffsideSelection,
    SceneBall,
    SceneCamera,
    ScenePerson,
    SelectionMember,
    SelectionSettings,
)
from .suggest import Fixed, suggest, team_name


@dataclass(frozen=True)
class Corrections:
    """The user's choices, keyed by the people of the scene."""

    team: TeamId | None = None
    direction: AttackDirection | None = None
    #: ``key -> role`` (``None``: not selected).
    roles: Mapping[str, OffsideRole | None] = field(default_factory=dict)
    #: Opponents out of the frame, nearer the goal than anyone in view.
    opponents_out_of_view: int | None = None


ROLE_NAMES: dict[OffsideRole, str] = {"attacker": "an attacker", "defender": "a defender", "passer": "the passer"}


def _place_sigma(ball: SceneBall | None, camera: SceneCamera | None) -> float:
    """How far (m, one sigma) the error of a ball's height moves it along the
    camera's ray, over the pitch."""
    if ball is None or camera is None or ball.reconstruction is None or ball.reconstruction.sigma_m is None:
        return 0.0
    x, y, z = ball.world_m
    cx, cy, cz = camera.position_m
    return ball.reconstruction.sigma_m * math.hypot(x - cx, z - cz) / (cy - y) if cy - y > 1e-6 else 0.0


def compose(people: Sequence[ScenePerson], dimensions: PitchDimensions, *, ball: SceneBall | None = None,
            automatic_ball: SceneBall | None = None, camera: SceneCamera | None = None,
            kits: Sequence[TeamKit] = (), corrections: Corrections = Corrections(),
            settings: SelectionSettings = SelectionSettings(), warnings: Sequence[str] = (),
            pitch: PitchKnowledge | None = None) -> OffsideSelection:
    keys = {p.key for p in people}
    roles = {k: r for k, r in corrections.roles.items() if k in keys}
    passer = next((k for k, r in roles.items() if r == "passer"), None)
    not_passer = frozenset(k for k, r in roles.items() if r != "passer")
    ball_at = ball.pitch_m if ball is not None else None
    ball_sigma = _place_sigma(ball, camera)
    readings = ball.reconstruction.hypotheses if ball is not None and ball.reconstruction is not None else []
    on = next((h.key for h in readings if h.kind == "contact"), None)
    length = dimensions.length

    final = suggest(people, ball_at, length, Fixed(corrections.team, corrections.direction, passer, not_passer),
                    settings, pitch, ball_sigma, on)
    # What the system says of the attack, and of each corrected person's
    # role, without that correction.
    free = suggest(people, ball_at, length, Fixed(None, None, passer, not_passer), settings, pitch, ball_sigma, on)
    base = final if passer is None else suggest(
        people, ball_at, length, Fixed(corrections.team, corrections.direction, None, not_passer), settings, pitch, ball_sigma, on)

    members = []
    for p in people:
        auto_role, reason = (base if p.key in roles else final).roles.get(p.key, (None, None))
        if p.key in roles:
            role, source = roles[p.key], "corrected"
        else:
            role, source = auto_role, "automatic"
        members.append(SelectionMember(key=p.key, role=role, source=source, automatic_role=auto_role, reason=reason,
                                       depth_m=final.depths.get(p.key)))

    attack = AttackChoice(
        team=final.team, team_source="corrected" if corrections.team is not None else "automatic",
        automatic_team=free.team, team_reason=free.team_reason if corrections.team is not None else final.team_reason,
        direction=final.direction, direction_source="corrected" if corrections.direction is not None else "automatic",
        automatic_direction=free.direction,
        direction_reason=free.direction_reason if corrections.direction is not None else final.direction_reason,
        contested=list(final.contested))

    notes = list(warnings) + [w for w in final.warnings]
    by_key = {p.key: p for p in people}
    if final.team is not None:
        defending = 1 - final.team
        for m in members:
            team = by_key[m.key].team
            if m.role in ("attacker", "passer") and team == defending:
                notes.append(f"{m.key} is {ROLE_NAMES[m.role]} but is in the defending team ({team_name(team)}).")
            elif m.role == "defender" and team == final.team:
                notes.append(f"{m.key} is a defender but is in the attacking team ({team_name(team)}).")
    return OffsideSelection(dimensions=dimensions, pitch=pitch, camera=camera, kits=list(kits), people=list(people),
                            ball=ball,
                            automatic_ball=automatic_ball, attack=attack, members=members, line=final.line,
                            opponents_out_of_view=corrections.opponents_out_of_view,
                            settings=settings, warnings=notes)

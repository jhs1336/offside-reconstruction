"""The attack: which team attacks which goal, and the axis everything is
measured along.

The team and the direction are the selection's (suggested, or set by the
user). Teams attack opposite goals, but the two are kept as separate
choices: a wrong suggested team does not make the suggested direction
wrong, since the frame shows the goal under attack either way.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ..selection.models import AttackDirection, OffsideSelection
from .models import Attack


@dataclass(frozen=True)
class AttackFrame:
    """World coordinates turned so that the attack runs towards ``+x``.

    For the left goal this is half a turn about the pitch's centre,
    ``(x, y, z) -> (length - x, y, width - z)``: a rotation, not a mirror
    image, so left and right stay what they are. It is its own inverse."""

    direction: AttackDirection
    length_m: float
    width_m: float

    @property
    def sign(self) -> int:
        return 1 if self.direction == "right" else -1

    @property
    def goal_line_x_m(self) -> float:
        """World ``x`` of the goal line attacked."""
        return self.length_m if self.direction == "right" else 0.0

    def transform(self, world) -> np.ndarray:
        """World points ``(N, 3)`` in attack coordinates (or back)."""
        p = np.asarray(world, np.float64).reshape(-1, 3)
        if self.direction == "right":
            return p.copy()
        return np.column_stack([self.length_m - p[:, 0], p[:, 1], self.width_m - p[:, 2]])

    def attack_x(self, x):
        """World ``x`` as a position along the attack."""
        return x if self.direction == "right" else self.length_m - x

    def goal_distance(self, attack_x: float) -> float:
        return self.length_m - attack_x


def resolve_attack(selection: OffsideSelection) -> tuple[Attack, AttackFrame] | None:
    """The selection's attack, or ``None`` while the team or the direction
    is not known."""
    choice = selection.attack
    if choice.team is None or choice.direction is None:
        return None
    d, pitch = selection.dimensions, selection.pitch
    frame = AttackFrame(choice.direction, d.length, d.width)
    known = pitch is None or pitch.length_known or pitch.anchor_end == choice.direction
    return Attack(team=choice.team, team_source=choice.team_source, direction=choice.direction,
                  direction_source=choice.direction_source, goal_line_x_m=frame.goal_line_x_m, sign=frame.sign,
                  length_m=d.length, goal_line_known=known), frame


def attack_warnings(selection: OffsideSelection, frame: AttackFrame) -> list[str]:
    """What in the frame contradicts the attack: the attacking team's own
    goalkeeper at the goal it attacks."""
    return [f"{p.key} is a goalkeeper of the attacking team but stands {depth:.0f} m from the goal it attacks: the "
            "attacking team, the direction or their team may be wrong."
            for p in selection.people
            if p.class_name == "goalkeeper" and p.team is not None and p.team == selection.attack.team
            and (depth := frame.goal_distance(frame.attack_x(p.pitch_m[0]))) < frame.length_m / 4]

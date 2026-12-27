"""Everything the offside boundary is worked out from, for one incident:
the attack, the ranked opponents with the second-last, and the ball."""

from __future__ import annotations

from collections.abc import Mapping

import numpy as np

from ..selection.models import OffsideSelection
from ..selection.suggest import ELIGIBLE_CLASSES
from ..world.models import WorldScene
from .attack import attack_warnings, resolve_attack
from .ball import ball_position
from .corrections import OffsideCorrections
from .models import ContactMoment, OffsideInputs
from .opponents import (
    goal_side_in_view,
    hidden_opponents,
    off_pitch,
    rank_opponents,
    second_last_opponent,
    why_opponent,
)

#: The frame showing less than this share of the pitch behind the
#: second-last opponent is pointed out: someone could be in the rest. A
#: broadcast frame of the goal leaves out a near corner (about a third).
MIN_IN_VIEW = 0.5


def _percent(share: float) -> str:
    return f"{100 * share:.0f}%"


def offside_inputs(selection: OffsideSelection, scene: WorldScene, moment: ContactMoment,
                   meshes: Mapping[str, np.ndarray] | None = None,
                   corrections: OffsideCorrections = OffsideCorrections()) -> OffsideInputs:
    """``scene``: the world scene built from ``selection``. ``meshes``: its
    bodies' stored vertices by mesh name (without them, the landmarks)."""
    base = dict(moment=moment, approach=scene.approach, align=scene.align)
    resolved = resolve_attack(selection)
    if resolved is None:
        missing = [name for name, value in (("attacking team", selection.attack.team),
                                            ("direction of attack", selection.attack.direction)) if value is None]
        return OffsideInputs(**base, attack=None, warnings=[f"Choose the {' and the '.join(missing)}."])
    attack, frame = resolved
    warnings = attack_warnings(selection, frame)
    if not attack.goal_line_known:
        warnings.append(f"The pitch length is not known and the frame shows the other end: distances from the "
                        f"{attack.direction} goal line assume a pitch of {attack.length_m:.0f} m. The order of the "
                        "players does not depend on it.")

    opponents = rank_opponents(selection, scene, frame, meshes or {}, attack.goal_line_known, corrections)
    outside = off_pitch(selection, frame, attack.goal_line_known, corrections.counted)
    not_counted = [p.key for p in selection.people if not corrections.counted.get(p.key, True)
                   and why_opponent(p, selection, frame) is not None]
    hidden = hidden_opponents(selection, scene, frame, opponents, not_counted)
    second = second_last_opponent(opponents, hidden, corrections.second_last)
    named = second.status == "chosen"
    if corrections.second_last is not None and not named:
        warnings.append(f"The second-last opponent you chose, {corrections.second_last}, is not an opponent in view "
                        "now: the calculated one is used.")
    if not named and hidden.goal_in_view and not any(o.goalkeeper for o in opponents) and hidden.source == "automatic":
        warnings.append("The goal is in the frame but no opponent is a goalkeeper: check the roles (Player "
                        "detection), or say how many opponents are out of view.")
    if second.status == "assumed":
        warnings.append(f"{second.key} is the second-last opponent only if one more (the goalkeeper) is out of view "
                        "nearer the goal line. Say how many are if that is wrong.")
    if second.close:
        warnings.append(f"{second.key} and {', '.join(second.close)} are too close together to be sure which is the "
                        "second-last opponent.")

    share = goal_side_in_view(scene, frame, second.attack_x_m) if second.attack_x_m is not None else None
    if share is not None and share < MIN_IN_VIEW and hidden.count == 0 and not named:
        warnings.append(f"The frame shows {_percent(share)} of the pitch between {second.key} and the goal line: an "
                        "opponent in the rest would change the second-last.")
    if second.attack_x_m is not None and not named:
        for p in selection.people:
            if p.key in outside and frame.attack_x(p.pitch_m[0]) > second.attack_x_m:
                warnings.append(f"{p.key} is left out: they stand {outside[p.key]:.1f} m outside the pitch, like an "
                                "official or a bystander. An opponent who left the pitch without the referee's leave "
                                "counts.")
        # Someone in neither team here could be an opponent, and change the order.
        known = {o.key for o in opponents}
        for p in selection.people:
            if (p.team is None and p.key not in known and p.class_name in ELIGIBLE_CLASSES
                    and (m := selection.member(p.key)) is not None and m.role is None and m.source == "automatic"
                    and frame.attack_x(p.pitch_m[0]) > second.attack_x_m):
                warnings.append(f"{p.key} is in no team and nearer the goal line than {second.key}: if they are an "
                                "opponent, set their team.")

    ball = ball_position(selection, scene, frame, second)
    if ball is None:
        warnings.append("No ball in the frame: put it there, since it can be nearer the goal line than the "
                        "second-last opponent.")
    return OffsideInputs(**base, attack=attack, opponents=opponents, off_pitch=list(outside), not_counted=not_counted,
                         hidden=hidden, second_last=second, ball=ball,
                         goal_side_in_view=None if share is None else round(share, 3), warnings=warnings)

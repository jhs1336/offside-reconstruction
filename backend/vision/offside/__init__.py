"""The offside calculation, from the reconstructed scene.

A calculation on its own: it takes the selection (``selection``), the world
scene (``world``) and the bodies' meshes, and returns numbers and reasons.
It draws nothing and knows nothing of the 3D viewer.

- ``attack``: which goal is attacked, and the axis along the attack;
- ``body_parts``: the parts of a body that count (not the arms);
- ``opponents``: the opponents by their most goal-side eligible point, the
  ones out of the frame, and the second-last;
- ``ball``: the ball's place on the same axis, at its reconstructed height;
- ``inputs``: all of it for one incident.

The boundary itself and the attackers' margins are not worked out yet.
"""

from .attack import AttackFrame, resolve_attack
from .body_parts import eligible_body, eligible_vertices
from .inputs import offside_inputs
from .models import (
    Attack,
    BallPosition,
    ContactMoment,
    HiddenOpponents,
    OffsideInputs,
    OpponentPosition,
    SecondLastOpponent,
)
from .opponents import rank_opponents, second_last_opponent

__all__ = [
    "Attack", "AttackFrame", "BallPosition", "ContactMoment", "HiddenOpponents", "OffsideInputs", "OpponentPosition",
    "SecondLastOpponent", "eligible_body", "eligible_vertices", "offside_inputs", "rank_opponents", "resolve_attack",
    "second_last_opponent",
]

"""The offside calculation, from the reconstructed scene.

A calculation on its own: it takes the selection (``selection``), the world
scene (``world``) and the bodies' meshes, and returns numbers and reasons.
It draws nothing and knows nothing of the 3D viewer.

- ``attack``: which goal is attacked, and the axis along the attack;
- ``body_parts``: the parts of a body that count (not the arms);
- ``opponents``: the opponents by their most goal-side eligible point, the
  ones out of the frame, and the second-last;
- ``ball``: the ball's place on the same axis, at its reconstructed height;
- ``inputs``: all of that for one incident;
- ``boundary``: the offside line, at whichever of the two is nearer the
  goal line;
- ``margins``: each attacker's body parts against it, and what can be said;
- ``uncertainty``: the errors behind a margin, and what each does to it;
- ``motion``: people's speed along the pitch, for the moment's own error.
"""

from .attack import AttackFrame, resolve_attack
from .body_parts import eligible_body, eligible_vertices
from .boundary import offside_line
from .inputs import offside_inputs
from .margins import offside_result
from .models import (
    Attack,
    AttackerMargin,
    BallPosition,
    ContactMoment,
    HiddenOpponents,
    OffsideInputs,
    OffsideLine,
    OffsideResult,
    OpponentPosition,
    SecondLastOpponent,
)
from .motion import speed_along
from .opponents import rank_opponents, second_last_opponent
from .uncertainty import ErrorInputs

__all__ = [
    "Attack", "AttackFrame", "AttackerMargin", "BallPosition", "ContactMoment", "ErrorInputs", "HiddenOpponents",
    "OffsideInputs", "OffsideLine", "OffsideResult", "OpponentPosition", "SecondLastOpponent", "eligible_body",
    "eligible_vertices", "offside_inputs", "offside_line", "offside_result", "rank_opponents", "resolve_attack",
    "second_last_opponent", "speed_along",
]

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
- ``doubts``: what is not settled and no uncertainty counts, and the verdicts
  that are not given because of it;
- ``motion``: people's speed along the pitch, for the moment's own error;
- ``corrections``: what the user corrected in the calculation by hand.
"""

from .attack import AttackFrame, resolve_attack
from .body_parts import eligible_body, eligible_vertices
from .boundary import offside_line
from .corrections import MeasuredPart, OffsideCorrections, marked_point, on_the_body
from .doubts import Unfound, moved_by, with_doubts
from .inputs import offside_inputs
from .margins import offside_result
from .models import (
    Attack,
    AttackerMargin,
    BallPosition,
    ContactMoment,
    Doubt,
    EligiblePart,
    HiddenOpponents,
    OffsideInputs,
    OffsideLine,
    OffsideResult,
    OpponentPosition,
    SecondLastOpponent,
)
from .motion import speed_along
from .opponents import rank_opponents, second_last_opponent, why_opponent
from .uncertainty import ErrorInputs

__all__ = [
    "Attack", "AttackFrame", "AttackerMargin", "BallPosition", "ContactMoment", "Doubt", "EligiblePart", "ErrorInputs",
    "HiddenOpponents", "MeasuredPart", "OffsideCorrections", "OffsideInputs", "OffsideLine", "OffsideResult", "OpponentPosition", "SecondLastOpponent", "eligible_body",
    "eligible_vertices", "marked_point", "offside_inputs", "offside_line", "offside_result", "on_the_body", "rank_opponents",
    "resolve_attack", "second_last_opponent", "speed_along", "Unfound", "moved_by", "why_opponent",
    "with_doubts",
]

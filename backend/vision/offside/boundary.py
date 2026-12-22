"""The offside boundary, in attack coordinates (``attack.AttackFrame``)::

    line = max(ball, second-last opponent)

Both positions are on the one axis that grows towards the goal attacked, so
the larger is the nearer to the opponents' goal line, whichever end that is.
The boundary is the vertical plane at that ``x``, square to the length of
the pitch.

With only one of the two known, the maximum can only be larger than that
one: the line is then the least the boundary can be (``complete`` false).

The user can put the line elsewhere by hand (``corrections``). How far that
is from the calculated one is kept.
"""

from __future__ import annotations

from .attack import AttackFrame
from .models import BallPosition, OffsideInputs, OffsideLine, OpponentPosition


def offside_line(inputs: OffsideInputs, frame: AttackFrame, user_x_m: float | None = None) -> OffsideLine | None:
    """The boundary; ``user_x_m``: the world ``x`` the user put it at."""
    line = _calculated(inputs, frame)
    if user_x_m is None:
        return line
    x = round(float(frame.attack_x(user_x_m)), 4)
    moved = None if line is None else round(x - line.attack_x_m, 4)
    if moved is None:
        reason = "Put there by you: there is no calculated boundary to compare it with."
    else:
        where = "at" if abs(moved) < 0.005 else f"{abs(moved):.2f} m {'nearer' if moved > 0 else 'further from'} the goal line than"
        reason = f"Put there by you, {where} the calculated one ({line.reason[0].lower()}{line.reason[1:].rstrip('.')})."
    return OffsideLine(
        attack_x_m=x, world_x_m=round(user_x_m, 4), goal_distance_m=round(frame.goal_distance(x), 4), set_by="user",
        key=None, point_m=(round(user_x_m, 4), 0.0, frame.width_m / 2),
        ball_attack_x_m=line.ball_attack_x_m if line is not None else None,
        second_last_attack_x_m=line.second_last_attack_x_m if line is not None else None, complete=True, reason=reason,
        moved_m=moved)


def _calculated(inputs: OffsideInputs, frame: AttackFrame) -> OffsideLine | None:
    second = inputs.second_last
    opponent = inputs.opponent(second.key) if second is not None and second.key is not None else None
    ball = inputs.ball
    if ball is None and opponent is None:
        return None
    by_ball = opponent is None or (ball is not None and ball.attack_x_m > opponent.attack_x_m)
    x = ball.attack_x_m if by_ball else opponent.attack_x_m
    return OffsideLine(
        attack_x_m=x, world_x_m=round(float(frame.attack_x(x)), 4), goal_distance_m=round(frame.goal_distance(x), 4),
        set_by="ball" if by_ball else "second_last_opponent", key=None if by_ball else opponent.key,
        point_m=ball.world_m if by_ball else opponent.goal_side.world_m,
        ball_attack_x_m=ball.attack_x_m if ball is not None else None,
        second_last_attack_x_m=opponent.attack_x_m if opponent is not None else None,
        complete=ball is not None and opponent is not None, reason=_reason(ball, opponent, by_ball))


def _reason(ball: BallPosition | None, opponent: OpponentPosition | None, by_ball: bool) -> str:
    if ball is None:
        return (f"At the second-last opponent, {opponent.key} ({opponent.goal_side.part}). The ball is not known: if it "
                "was nearer the goal line, so is the boundary.")
    if opponent is None:
        return ("At the ball. The second-last opponent is not known: if they were nearer the goal line, so is the "
                "boundary.")
    gap = abs(ball.attack_x_m - opponent.attack_x_m)
    if by_ball:
        return f"At the ball, {gap:.2f} m nearer the goal line than the second-last opponent ({opponent.key})."
    return (f"At the second-last opponent, {opponent.key} ({opponent.goal_side.part}), {gap:.2f} m nearer the goal "
            "line than the ball.")

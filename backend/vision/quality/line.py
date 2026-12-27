"""How likely the line is at the right person.

The offside line rests on who the second-last opponent is, and that on
everyone near them: a defender put in the wrong team, a detection that is no
player, an opponent nobody detected. The ± of a margin counts none of these.
Most such mistakes change nothing, as a defender far behind the line can be in
either team, so each one is tried: the line is found again without them (or
with them), and only a mistake that moves it so far that it ``matters`` counts.
What matters is another thing for how good the reconstruction is than for one
attacker's verdict, so whoever asks says it.

Checked against annotated positions by ``evaluation line-chance``
(docs/experiments/quality.md).
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Literal


@dataclass(frozen=True)
class Someone:
    """A person as the line is found from them."""

    key: str
    #: Along the attack: larger is nearer the goal.
    x: float
    opponent: bool
    #: How likely they are a player at all, and in the team they were given.
    person: float = 1.0
    team: float = 1.0


@dataclass(frozen=True)
class Mistake:
    """One thing that, if wrong, puts the line elsewhere."""

    kind: Literal["person", "team"]
    key: str
    #: How likely it is right after all.
    right: float


def line_at(opponents: Sequence[float], hidden: int, ball: float | None) -> float | None:
    """Where the line is: at the second-last opponent, ``hidden`` of them out
    of view nearer the goal, or at the ball if that is nearer."""
    index = 1 - hidden
    ranked = sorted(opponents, reverse=True)
    found = [ranked[index]] if 0 <= index < len(ranked) else []
    return max([*found, *([ball] if ball is not None else [])], default=None)


def mistakes(people: Sequence[Someone], hidden: int, ball: float | None,
             matters: Callable[[float | None], bool]) -> list[Mistake]:
    """Those that would move the line so far that it ``matters``: it is asked
    with how far (m, towards the goal), ``None`` when no line is left."""
    opponents = {p.key: p.x for p in people if p.opponent}
    now = line_at(list(opponents.values()), hidden, ball)
    if now is None:
        return []

    def moves(xs: list[float]) -> bool:
        other = line_at(xs, hidden, ball)
        return matters(None if other is None else other - now)

    out = []
    for p in people:
        if p.opponent and (p.person < 1 or p.team < 1) and moves([x for k, x in opponents.items() if k != p.key]):
            out += [Mistake("person", p.key, p.person), Mistake("team", p.key, p.team)]
        elif not p.opponent and p.team < 1 and moves([*opponents.values(), p.x]):
            out.append(Mistake("team", p.key, p.team))
    return [m for m in out if m.right < 1]


def nobody_missed(seen: float, hidden: int) -> float:
    """How likely all the opponents who place the line were found, when one
    like them is with the chance ``seen``."""
    return seen ** max(0, 2 - hidden)

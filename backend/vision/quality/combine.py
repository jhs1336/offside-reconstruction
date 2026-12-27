"""One score for a reconstruction, from everything the offside line rests on.

It can fail in two ways, and each needs its own arithmetic:

- **It is not exact.** Every part adds an error in metres, and the uncertainty
  of each attacker's margin (``offside.uncertainty``) already puts them
  together. ``scores.by_error`` says how good that is, and the attackers' are
  averaged, each counting by how near the line they are (``scores.nearness``).
  So one who is badly reconstructed does not decide it alone, nor does a good
  one hide them, and whoever is far away hardly matters. What all of them
  share, as the defender the line is at, is in each one's and counts in full.
  It is the scores that are averaged, not the errors: one of 10 m would drown
  all others.
- **Something is simply wrong**: a player in the wrong team, a detection that is
  nobody, a pitch fitted to the wrong lines. No ± covers that. Each such
  ``Risk`` has a chance of being right after all, and only those that would
  move the line are counted (``line.mistakes``). They have different causes,
  so the chance that nothing is wrong is their product.

The score is the two multiplied. Nothing else is averaged, so a good part never
makes up for a bad one, and no part is ignored, so five doubtful ones count
for more than one.

``losses`` says what the score lost to each stage. In logarithms a product is a
sum, so each risk has its own share; the part lost to the error is split among
the attackers by what each took from the average, and then as their variance is.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass

from .models import Basis, Loss, Stage
from .scores import by_error

#: Something as good as certain to be wrong still has a finite share.
_LEAST = 1e-3


@dataclass(frozen=True)
class Risk:
    """Something that is right or wrong, and would move the line."""

    stage: Stage
    code: str
    right: float
    text: str
    key: str | None = None
    basis: Basis = "measured"


@dataclass(frozen=True)
class ErrorPart:
    """What a stage adds to the error."""

    stage: Stage
    #: One sigma of the margin (m).
    sigma_m: float
    text: str
    key: str | None = None


@dataclass(frozen=True)
class Measured:
    """One attacker, as far as how exact the reconstruction is goes."""

    #: How much they count (``scores.nearness``).
    weight: float
    errors: Sequence[ErrorPart]
    #: What could be wrong with them alone.
    faults: Sequence[Risk] = ()

    @property
    def variance(self) -> float:
        return sum(e.sigma_m ** 2 for e in self.errors)

    @property
    def exact(self) -> float:
        return by_error(math.sqrt(self.variance)) * math.prod(r.right for r in self.faults)


@dataclass(frozen=True)
class Combined:
    #: 0 to 1: ``exact`` times ``sound``.
    score: float
    exact: float
    sound: float
    #: What it lost, the most first; the shares sum to 1.
    losses: list[Loss]


def _log(x: float) -> float:
    return -math.log(max(x, _LEAST))


Lost = tuple[float, Stage, str, str, str | None]


def _inexact(measured: Sequence[Measured], exact: float) -> list[Lost]:
    """What was lost to every error, in logarithms."""
    out: list[Lost] = []
    for m in measured:
        size = _log(by_error(math.sqrt(m.variance)))
        parts = [(size * e.sigma_m ** 2 / m.variance, e.stage, "error", e.text, e.key) for e in m.errors if m.variance > 0]
        parts += [(_log(r.right), r.stage, r.code, r.text, r.key) for r in m.faults]
        whole = sum(x[0] for x in parts)
        if whole > 0:
            out += [(m.weight * (1 - m.exact) * x[0] / whole, *x[1:]) for x in parts]
    total = sum(x[0] for x in out)
    return [(_log(exact) * x[0] / total, *x[1:]) for x in out] if total > 0 else []


def combine(measured: Sequence[Measured], risks: Sequence[Risk]) -> Combined:
    """``measured``: the attackers; ``risks``: what would move the line for all."""
    weight = sum(m.weight for m in measured)
    exact = sum(m.weight * m.exact for m in measured) / weight if weight > 0 else 1.0
    sound = math.prod(r.right for r in risks)
    lost = [*_inexact(measured, exact), *((_log(r.right), r.stage, r.code, r.text, r.key) for r in risks)]
    total = sum(x[0] for x in lost)
    by_stage: dict[Stage, list[Lost]] = {}
    for x in sorted(lost, key=lambda x: -x[0]):
        by_stage.setdefault(x[1], []).append(x)
    losses = [Loss(stage=stage, share=round(sum(x[0] for x in xs) / total, 3), code=xs[0][2], text=xs[0][3], key=xs[0][4])
              for stage, xs in by_stage.items() if total > 0]
    return Combined(exact * sound, exact, sound, sorted([x for x in losses if x.share >= 0.005], key=lambda x: -x.share))


def errors_by_stage(sigma_of: Mapping[str, float]) -> dict[Stage, float]:
    """The sources of a margin's error (``offside.models.ErrorSource``) as
    the stages they come from."""
    stage: dict[str, Stage] = {"pitch_calibration": "pitch", "camera_model": "pitch", "player_localization": "feet",
                               "pose_estimation": "bodies", "ball_localization": "ball", "contact_time": "moment"}
    out: dict[Stage, float] = {}
    for source, sigma in sigma_of.items():
        out[stage[source]] = math.hypot(out.get(stage[source], 0.0), sigma)
    return out

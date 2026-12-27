"""A stage's quality from its factors, and an incident's from its stages.

**A stage is as good as its weakest factor.** An average would hide the one
thing that is wrong with it.

**A reconstruction is judged from everything the line rests on** (``combine``),
each part by what it does there: a part that is weak in itself can matter
little, and several that are only fair can matter a lot together.

**Enough to go on.** An incident is ``insufficient`` when nobody can be given a
meaningful answer: a part it cannot do without is missing, or every attacker's
answer is withheld (``offside.doubts``), be it for an open question or for a range
that is too wide. It is not when a margin is honestly too close: that is an answer.
"""

from __future__ import annotations

from collections.abc import Sequence

from .combine import Combined
from .models import Check, Factor, IncidentQuality, Level, Reason, Stage, StageQuality

#: Scores (0 to 100) from which a level starts.
GOOD, SHAKY, POOR = 75, 50, 25
#: A score under ``SHAKY`` is put down to what lost it at least this share.
MAIN_SHARE = 0.25


def level_of(score: int) -> Level:
    return "good" if score >= GOOD else "fair" if score >= SHAKY else "poor" if score >= POOR else "insufficient"


def stage_quality(stage: Stage, factors: Sequence[Factor], matters: bool = True) -> StageQuality:
    """``factors`` empty: the stage has not been made."""
    if not factors:
        return StageQuality(stage=stage, score=None, level=None, matters=matters)
    ordered = sorted(factors, key=lambda f: f.score)
    score = round(100 * ordered[0].score)
    return StageQuality(stage=stage, score=score, level=level_of(score), matters=matters, factors=ordered)


def incident_quality(incident_id: str, stages: Sequence[StageQuality], combined: Combined | None = None,
                     missing: Sequence[Reason] = (), about: str | None = None,
                     checks: Sequence[Check] = (), raises: Sequence[Check] = ()) -> IncidentQuality:
    """``combined``: of the reconstruction, if there is a line. ``missing``: why
    nobody can be given a meaningful answer, if so. ``about``, ``checks``: what
    the user could confirm for one attacker's answer; ``raises``: for the score."""
    score = None if combined is None else round(100 * combined.score)
    reasons = list(missing)
    if not missing and score is not None and score < SHAKY:
        main = [x for x in combined.losses if x.share >= MAIN_SHARE] or combined.losses[:1]
        reasons = [Reason(stage=x.stage, code=x.code, text=x.text, key=x.key) for x in main]
    return IncidentQuality(
        incident_id=incident_id, about=about, stages=list(stages), score=score,
        level=None if score is None else level_of(score), reasons=reasons,
        exact=None if combined is None else round(100 * combined.exact),
        sound=None if combined is None else round(100 * combined.sound),
        losses=[] if combined is None else combined.losses, checks=list(checks), raises=list(raises),
        verdict="insufficient" if missing else "limited" if reasons else "enough")

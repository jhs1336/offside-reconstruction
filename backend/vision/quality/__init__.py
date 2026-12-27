"""How far each stage's result can be relied on, in one kind of score, and
whether there is enough to go on at all.

- ``models``: a stage's score with what it is made of (``StageQuality``), and
  an incident's (``IncidentQuality``);
- ``scores``: from what a stage's record says to a score between 0 and 1. Where
  the project has measured how often such a result was right, that share is
  the score;
- ``line``: how likely the line is at the right person;
- ``combine``: one score for the reconstruction, from its error and all that could
  be wrong with it;
- ``assess``: a stage from its factors, and the incident with its verdict.

It judges results that exist and changes none. Which saved record says what is
the API's business (``backend.api.quality``). See docs/experiments/quality.md.
"""

from .assess import GOOD, POOR, SHAKY, incident_quality, level_of, stage_quality
from .combine import Combined, ErrorPart, Measured, Risk, combine, errors_by_stage
from .line import Mistake, Someone, line_at, mistakes, nobody_missed
from .models import Check, Factor, IncidentQuality, Level, Loss, Reason, StageQuality, Verdict

__all__ = [
    "GOOD",
    "POOR",
    "SHAKY",
    "Check",
    "Combined",
    "ErrorPart",
    "Factor",
    "IncidentQuality",
    "Level",
    "Loss",
    "Measured",
    "Mistake",
    "Reason",
    "Risk",
    "Someone",
    "StageQuality",
    "Verdict",
    "combine",
    "errors_by_stage",
    "incident_quality",
    "level_of",
    "line_at",
    "mistakes",
    "nobody_missed",
    "stage_quality",
]

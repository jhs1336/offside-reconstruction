"""A stage's quality, and an incident's."""

from __future__ import annotations

from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field

#: The parts of an incident, as the pipeline names them, and its ``answer``.
Stage = Literal["moment", "pitch", "people", "teams", "feet", "camera", "tracks", "places", "ball", "landmarks",
                "bodies", "answer"]
Level = Literal["good", "fair", "poor", "insufficient"]
#: Where a factor's score comes from: ``measured``: how often such a result
#: was right on annotated footage; ``partly``: a measured error, and a choice
#: of how much of it is too much; ``assumed``: a choice.
Basis = Literal["measured", "partly", "assumed"]
#: ``enough``: the reconstruction is good enough for an answer, or to call one
#: honestly too close; ``limited``: something it rests on is weak, so only what is
#: far from the line can be told; ``insufficient``: nobody can be given a
#: meaningful answer from what there is.
Verdict = Literal["enough", "limited", "insufficient"]


class _Model(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")


class Factor(_Model):
    """One thing that decides how good a stage's result is."""

    code: str
    score: Annotated[float, Field(ge=0, le=1)]
    basis: Basis
    #: What was found, in a few words for the user, naming people by their keys.
    text: str
    #: Whom it is about (``ball`` for the ball).
    key: str | None = None


class StageQuality(_Model):
    stage: Stage
    #: 0 to 100: its weakest factor's. ``None``: the stage has not been made.
    score: Annotated[int, Field(ge=0, le=100)] | None
    level: Level | None
    #: The answer rests on it here. A ball far behind the line, or a track that
    #: only helps, can be poor without the answer being.
    matters: bool
    #: Weakest first.
    factors: list[Factor] = []


class Reason(_Model):
    """Why there is not enough to go on, or what the reconstruction is weakest in."""

    stage: Stage
    code: str
    text: str
    key: str | None = None


class Loss(_Model):
    """What the score lost to one stage."""

    stage: Stage
    #: Of everything it lost: the shares sum to 1.
    share: Annotated[float, Field(ge=0, le=1)]
    #: What took the most of it: ``error`` for what the stage adds to the ±.
    code: str
    text: str
    key: str | None = None


class Check(_Model):
    """Something in real doubt that the user can see for themselves, and that
    confirming would settle."""

    what: Literal["pitch", "ball", "person", "everyone", "unseen"]
    #: Whom it is about (``person`` only).
    key: str | None = None
    #: What they would say is so.
    text: str
    #: The ± is smaller once they have. Otherwise it only settles the question:
    #: it is not one of metres.
    narrows: bool = False
    #: At least the reconstruction's score once they have (``raises`` only).
    score: Annotated[int, Field(ge=0, le=100)] | None = None


class IncidentQuality(_Model):
    incident_id: str
    #: Whose answer the ``checks`` are about; nothing else depends on it.
    about: str | None = None
    verdict: Verdict
    #: How good the reconstruction is where it matters, near the line, whoever is
    #: asked about (``combine``): how ``exact`` it is, averaged over the attackers
    #: by how near the line they are, times how likely it is ``sound``, that nothing is wrong that no ± covers. Not how likely anyone is
    #: offside: that is their answer and its ±. ``None``: there is no line.
    score: Annotated[int, Field(ge=0, le=100)] | None
    level: Level | None
    exact: Annotated[int, Field(ge=0, le=100)] | None = None
    sound: Annotated[int, Field(ge=0, le=100)] | None = None
    #: What the score lost, and to which stage, the most first.
    losses: list[Loss] = []
    #: What could change the verdict of ``about`` and the user can see, the most
    #: doubtful first; none while it is withheld, as its doubts say what to settle.
    checks: list[Check] = []
    #: What the user could confirm to raise the score, however sure it is, what
    #: raises it most first. Not asked beside an answer: it is for whoever looks
    #: at what lowers the score.
    raises: list[Check] = []
    #: What makes it ``insufficient`` or ``limited``; empty when ``enough``.
    reasons: list[Reason] = []
    stages: list[StageQuality]

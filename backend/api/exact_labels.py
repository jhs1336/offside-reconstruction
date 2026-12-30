"""Exact contact frames marked by hand, one moment at a time
(``backend.vision.passes.exact``).

- ``GET /api/labels/exact``: the moments to mark, in order, with the answers;
- ``GET /api/labels/exact/{item}/frames/{frame}``: one frame's JPEG;
- ``PUT /api/labels/exact/{item}`` keeps an answer, ``DELETE`` takes it back.

Each takes ``?set=score`` (the moments the contact frame is scored on, the
default) or ``?set=train`` (those it is fitted on).

What an item was made from (the detector's frame, the dataset's) is not sent:
it would steer the answer.
"""

from __future__ import annotations

from typing import Annotated

from fastapi import APIRouter, Depends, HTTPException, Request, status
from fastapi.responses import FileResponse
from pydantic import BaseModel, ConfigDict

from backend.vision.passes.exact import FOLDERS, ExactAnswer, ExactLabels, ExactSet

router = APIRouter(prefix="/api/labels/exact", tags=["contact labels"])


class _Model(BaseModel):
    model_config = ConfigDict(extra="forbid")


class ExactMoment(_Model):
    id: str
    first: int
    last: int
    width: int
    height: int
    #: Where the ball is about when it is played (pixels).
    at: tuple[float, float]
    answer: ExactAnswer | None = None


class ExactMoments(_Model):
    #: How many answers are enough (``None``: all are wanted).
    goal: int | None = None
    moments: list[ExactMoment]


def _labels(request: Request, set: ExactSet = "score") -> ExactLabels:  # noqa: A002 - the address's own word
    kept = getattr(request.app.state, "exact_labels", None)
    if kept is None:
        kept = request.app.state.exact_labels = {}
    if set not in kept:
        kept[set] = ExactLabels(FOLDERS[set])
    return kept[set]


Labels = Annotated[ExactLabels, Depends(_labels)]


def _moments(labels: ExactLabels) -> ExactMoments:
    answers = labels.answers()
    return ExactMoments(goal=labels.goal(), moments=[ExactMoment(id=i.id, first=i.first, last=i.last, width=i.width, height=i.height,
                                             at=i.at, answer=answers.get(i.id)) for i in labels.queue()])


@router.get("")
def exact_moments(labels: Labels) -> ExactMoments:
    return _moments(labels)


@router.get("/{item}/frames/{frame}", response_class=FileResponse)
def exact_frame(item: str, frame: int, labels: Labels) -> FileResponse:
    try:
        path = labels.frame_path(item, frame)
    except KeyError:
        path = None
    if path is None or not path.is_file():
        raise HTTPException(status.HTTP_404_NOT_FOUND, "There is no such frame to mark.")
    return FileResponse(path, media_type="image/jpeg", headers={"Cache-Control": "max-age=86400, immutable"})


def _keep(labels: ExactLabels, item: str, answer: ExactAnswer | None) -> ExactMoments:
    try:
        labels.answer(item, answer)
    except KeyError:
        raise HTTPException(status.HTTP_404_NOT_FOUND, "There is no such moment to mark.") from None
    except ValueError as exc:
        raise HTTPException(status.HTTP_422_UNPROCESSABLE_CONTENT, str(exc)) from None
    return _moments(labels)


@router.put("/{item}")
def put_exact(item: str, body: ExactAnswer, labels: Labels) -> ExactMoments:
    return _keep(labels, item, body)


@router.delete("/{item}")
def delete_exact(item: str, labels: Labels) -> ExactMoments:
    return _keep(labels, item, None)

"""Exact contact frames, marked by hand one touch at a time.

The contact labels (``labels``) hold every touch of whole clips. Here each
**item** is one moment, ready to be marked in a few steps: a couple of dozen
frames of a match round where a touch was found or labelled, and where in the
picture it was. The labeller goes to the contact frame and takes it, says that
nobody plays the ball there, or that it cannot be told.

There are two sets, never mixed (``FOLDERS``):

- ``score``: moments of validation matches, to score and calibrate the contact
  frame (``evaluation pass-reliability``). Nothing is fitted on them.
- ``train``: moments of training matches, to fit the frame model on
  (``evaluation contact-marks``). They come in an order drawn at random in which
  any first part is spread evenly over the cameras and matches, so it can be left
  at any point; ``goal`` is how many are enough.

**Which frame**: the same rule as everywhere: the one where the foot (or head)
is on the ball; the middle one if several show it, of two the earlier; when none
does, the one nearest the contact.

**Kept fair.** An item does not say what the detector or the dataset thinks:
its frames start a random number before the contact. Some items come twice,
far apart and starting elsewhere, without saying so, to show how closely a
person agrees with themselves. What each item is made from is in the queue file
(``ExactItem.about``), which the view is never sent.

In each set's folder: ``queue.json`` and ``answers.json``, and
the pictures in ``frames/<item>/<frame>.jpg``. Most are frames of matches that
may not be shared, so they stay under ``data/``, which git ignores.
"""

from __future__ import annotations

import os
import re
import threading
from datetime import datetime, timezone
from pathlib import Path
from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field

REPO_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_EXACT = REPO_ROOT / "data" / "labels" / "contacts" / "exact"
DEFAULT_TRAIN = DEFAULT_EXACT.with_name("exact-train")
ExactSet = Literal["score", "train"]
FOLDERS: dict[ExactSet, Path] = {"score": DEFAULT_EXACT, "train": DEFAULT_TRAIN}
SCHEMA_VERSION = 1
_ITEM = re.compile(r"^[xt]\d{3,4}$")

Verdict = Literal["frame", "nobody", "unclear"]


class _Model(BaseModel):
    model_config = ConfigDict(extra="forbid")


class ExactItem(_Model):
    id: str
    match: str
    #: The match's frames shown, both included.
    first: int
    last: int
    width: int
    height: int
    #: Where the ball is about when it is played (pixels).
    at: tuple[float, float]
    #: The item this one repeats.
    repeats: str | None = None
    #: What it was made from, for scoring. Never sent to the view.
    about: dict = {}


class ExactQueue(_Model):
    schema_version: Literal[1] = SCHEMA_VERSION
    made_at: datetime
    #: How many answers are enough (``None``: all of them are wanted).
    goal: int | None = None
    items: list[ExactItem]


class ExactAnswer(_Model):
    #: ``frame``: it is ``frame``; ``nobody``: nobody plays the ball in these
    #: frames; ``unclear``: it cannot be told.
    verdict: Verdict
    frame: Annotated[int, Field(ge=0)] | None = None
    answered_at: datetime | None = None


class ExactAnswers(_Model):
    schema_version: Literal[1] = SCHEMA_VERSION
    answers: dict[str, ExactAnswer] = {}


def _write(path: Path, model: BaseModel) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(".json.tmp")
    temp.write_bytes(model.model_dump_json(indent=1).encode("utf-8"))
    os.replace(temp, path)


class ExactLabels:
    """The queue and its answers on disk."""

    def __init__(self, root: Path = DEFAULT_EXACT) -> None:
        self.root = root
        self._lock = threading.Lock()

    def _queue(self) -> ExactQueue | None:
        path = self.root / "queue.json"
        return ExactQueue.model_validate_json(path.read_text(encoding="utf-8")) if path.is_file() else None

    def queue(self) -> list[ExactItem]:
        queue = self._queue()
        return queue.items if queue is not None else []

    def goal(self) -> int | None:
        queue = self._queue()
        return queue.goal if queue is not None else None

    def answers(self) -> dict[str, ExactAnswer]:
        path = self.root / "answers.json"
        if not path.is_file():
            return {}
        return ExactAnswers.model_validate_json(path.read_text(encoding="utf-8")).answers

    def item(self, item_id: str) -> ExactItem:
        for item in self.queue():
            if item.id == item_id:
                return item
        raise KeyError(item_id)

    def frame_path(self, item_id: str, frame: int) -> Path:
        if not _ITEM.fullmatch(item_id):
            raise KeyError(item_id)
        return self.root / "frames" / item_id / f"{int(frame)}.jpg"

    def save_queue(self, items: list[ExactItem], goal: int | None = None) -> None:
        """Refuses to replace a queue that has answers: they are by item."""
        with self._lock:
            if self.answers():
                raise ValueError(f"{self.root} has answers: they belong to the queue that is there.")
            _write(self.root / "queue.json", ExactQueue(made_at=datetime.now(timezone.utc), goal=goal, items=items))

    def answer(self, item_id: str, answer: ExactAnswer | None) -> dict[str, ExactAnswer]:
        """Keep the answer to an item (``None``: take it back)."""
        item = self.item(item_id)
        if answer is not None:
            if (answer.verdict == "frame") != (answer.frame is not None):
                raise ValueError("Say which frame it is, or that there is none.")
            if answer.frame is not None and not item.first <= answer.frame <= item.last:
                raise ValueError(f"Frame {answer.frame} is not one of this item's.")
            answer = answer.model_copy(update={"answered_at": datetime.now(timezone.utc)})
        with self._lock:
            answers = self.answers()
            if answer is None:
                answers.pop(item_id, None)
            else:
                answers[item_id] = answer
            _write(self.root / "answers.json", ExactAnswers(answers=answers))
        return answers


def load_exact(root: Path = DEFAULT_EXACT) -> list[tuple[ExactItem, ExactAnswer]]:
    """Every item answered, with its answer, in the queue's order."""
    labels = ExactLabels(root)
    answers = labels.answers()
    return [(item, answers[item.id]) for item in labels.queue() if item.id in answers]


def own_agreement(answered: list[tuple[ExactItem, ExactAnswer]]) -> list[int]:
    """How many frames apart the two answers to each repeated item are."""
    frames = {i.id: a.frame for i, a in answered}
    return [abs(frames[i.repeats] - a.frame) for i, a in answered
            if i.repeats is not None and a.frame is not None and frames.get(i.repeats) is not None]


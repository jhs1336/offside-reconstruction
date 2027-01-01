"""Every answer an incident has had, so that one can be set beside another:
before a correction and after it, or before the bodies were rebuilt and since.

An answer is written down when it is given (``answers``) and says something
else than the last one: another line, margin or verdict, to the millimetre,
or other corrections. With it goes what was changed in between. What is not
written down:

- an answer measured where people stand because their bodies are not made yet,
  or are out of date. It is on its way to another. (One the user asked for
  without bodies is.)
- each of several goes at the same correction, such as moving the line
  centimetre by centimetre: within a minute, the last one counts.

With each goes everything that was set by hand for it (``corrections``), so
that the user can go back to it. That is a step forward like any other: the
answer they leave stays in the list, and can be gone back to in turn.

``GET /api/incidents/{id}/offside/history`` gives them, the newest first, and
``.../history/{number}`` one of them in full; ``POST .../history/{number}/return``
goes back to one. They are in the project database (``answer_history``), the
newest ``KEEP`` of each incident. Every database numbers them itself: a page
that has gone on with another backend, as the website's do, says with
``?made_at=`` which one it means.
"""

from __future__ import annotations

import hashlib
import json
import logging
import re
import sqlite3
import zlib
from collections.abc import Sequence
from datetime import datetime, timedelta
from typing import Literal

from fastapi import APIRouter, HTTPException, Request, status
from pydantic import BaseModel, ConfigDict

from backend.vision.offside.models import BodyApproach, Classification

from .corrections import CorrectedPart, SavedCorrections, differing, put_back, taken
from .database import ProjectDatabase
from .incident_store import (
    BALL_TRACK_NAME,
    BODIES_NAME,
    CALIBRATION_NAME,
    CAMERA_TRACK_NAME,
    DETECTIONS_NAME,
    GROUND_POSITIONS_NAME,
    PLAYER_TRACKS_NAME,
    POSE_LANDMARKS_NAME,
    TEAMS_NAME,
    TRACK_POSITIONS_NAME,
    TRACK_TEAMS_NAME,
    IncidentStore,
    now_utc,
)
from .offside_models import AppliedCorrection, OffsideStatus

router = APIRouter(tags=["offside"])
log = logging.getLogger(__name__)

#: Answers remembered for each incident.
KEEP = 100
#: Goes at the same correction this close together are one.
SAME_GO = timedelta(seconds=60)

#: What an answer is made from, in the order it is made in: the files, what
#: is said when they have changed, and the parts whose change explains that
#: this one had to be made again too.
SOURCES: tuple[tuple[str, tuple[str, ...], str, tuple[str, ...]], ...] = (
    ("pitch", (CALIBRATION_NAME,), "The pitch was changed.", ()),
    ("people", (DETECTIONS_NAME,), "Who was found, or what they are, was changed.", ()),
    ("play", (CAMERA_TRACK_NAME, PLAYER_TRACKS_NAME, TRACK_TEAMS_NAME, TRACK_POSITIONS_NAME),
     "The play was followed again.", ()),
    ("ball", (BALL_TRACK_NAME,), "The ball was followed again.", ()),
    ("teams", (TEAMS_NAME,), "The teams were changed.", ("people", "play")),
    ("feet", (GROUND_POSITIONS_NAME,), "Where everyone stands was worked out again.", ("people", "pitch")),
    ("landmarks", (POSE_LANDMARKS_NAME,), "Heads, hands and feet were found again.", ("people",)),
    ("bodies", tuple(BODIES_NAME.format(approach=a) for a in ("hybrid", "appearance", "geometric")),
     "The bodies were rebuilt.", ()),
    ("code", (), "The app was updated.", ()),
)


class _Model(BaseModel):
    model_config = ConfigDict(extra="forbid")


class PastMargin(_Model):
    key: str
    margin_m: float
    #: 95% of the time within this of it.
    range_m: float
    classification: Classification
    chance_beyond: float | None
    #: It had no verdict because something was not settled (``doubts``), and
    #: not because the margin was too small.
    unsettled: bool = False


class AnswerSummary(_Model):
    """What an answer says, in short."""

    #: The bodies measured on; ``None``: where people stand.
    approach: BodyApproach | None
    #: The line, from the goal line; ``None``: there was none.
    line_goal_distance_m: float | None
    line_set_by: str | None
    line_key: str | None
    #: Every attacker measured, the most forward first.
    margins: list[PastMargin]
    corrections: list[AppliedCorrection]


class PastAnswer(AnswerSummary):
    number: int
    #: When it was first given.
    made_at: datetime
    #: What was changed since the one before it, in words. Empty for the
    #: first, and when it is not known.
    changes: list[str]
    #: It is the answer as everything is saved now.
    current: bool = False
    #: It came of going back to the answer first given then.
    back_to: datetime | None = None
    #: What was set by hand for it, against now. ``same``: going back to it
    #: would change nothing. ``unknown``: it is from before that was kept.
    corrected: Literal["same", "other", "unknown"] = "unknown"


class ReturnedAnswer(_Model):
    """After going back to one."""

    #: What is set by hand differently now. The app reads these again.
    changed: list[CorrectedPart]
    #: Corrections about people who are not found any more.
    lost: int


class ArchivedAnswer(_Model):
    """An answer as a project's file has it (``project_archive``)."""

    made_at: datetime
    inputs: str
    sources: dict[str, str]
    changes: list[str]
    result: OffsideStatus
    corrections: SavedCorrections | None = None
    left_for: datetime | None = None


def summary_of(status: OffsideStatus) -> AnswerSummary:
    line = status.result.line
    return AnswerSummary(
        approach=status.inputs.approach, line_goal_distance_m=line.goal_distance_m if line is not None else None,
        line_set_by=line.set_by if line is not None else None, line_key=line.key if line is not None else None,
        margins=[PastMargin(key=a.key, margin_m=a.margin_m, range_m=a.uncertainty.range_m,
                            classification=a.classification, chance_beyond=a.chance_beyond, unsettled=bool(a.doubts))
                 for a in status.result.attackers],
        corrections=status.corrections)


def _says(s: AnswerSummary) -> tuple:
    """Two answers that agree in this say the same."""
    def mm(v: float | None) -> int | None:
        return None if v is None else round(v * 1000)

    return (s.approach, mm(s.line_goal_distance_m), s.line_set_by, s.line_key,
            [(m.key, mm(m.margin_m), mm(m.range_m), m.classification) for m in s.margins],
            [(c.kind, c.key, c.text) for c in s.corrections])


def sources_of(store: IncidentStore, incident_id: str, code: str) -> dict[str, str]:
    """Which version of each part an answer was made from: by what is in the
    files, so that a copy of the incident elsewhere has the same."""
    folder, out = store._folder(incident_id), {}
    for part, names, _, _ in SOURCES:
        h = hashlib.sha256()
        for name in names:
            try:
                h.update((folder / name).read_bytes().replace(incident_id.encode(), b"incident"))
            except FileNotFoundError:
                h.update(b"none")
        out[part] = code[:16] if part == "code" else h.hexdigest()[:16]
    return out


def _corrected(before: AnswerSummary, now: AnswerSummary) -> tuple[list[str], set[tuple[str, str | None]]]:
    """The corrections made, changed and undone in between: in words, and which."""
    old, new = ({(c.kind, c.key): c.text for c in s.corrections} for s in (before, now))
    words = [text for which, text in new.items() if old.get(which) != text]
    words += [f"Undone: {text}" for which, text in old.items() if which not in new]
    return words, {which for which in {*old, *new} if old.get(which) != new.get(which)}


def _made_again(before: dict[str, str], now: dict[str, str]) -> list[str]:
    changed = {part for part in now if before.get(part) not in (None, now[part])}
    return [said for part, _, said, because in SOURCES if part in changed and not changed.intersection(because)]


def renamed(text: str, moved: dict[str, str | None]) -> str:
    """``text`` with everyone's key as it is now (``workspace.new_keys``).
    Those not found again get one that nobody has."""
    keys = re.compile(r"\b(" + "|".join(map(re.escape, moved)) + r")\b")
    return keys.sub(lambda m: moved[m[1]] or f"det_9{re.sub(r'[^0-9]', '', m[1])}", text)


class AnswerHistory:
    def __init__(self, database: ProjectDatabase) -> None:
        self.database = database

    # --- writing it down ------------------------------------------------------

    def last_inputs(self, incident_id: str) -> str | None:
        """The version (``answers.inputs_version``) the last one was made
        from; ``None`` too when it does not say what was set by hand."""
        rows = self._newest(incident_id, 1)
        return rows[0]["inputs"] if rows and rows[0]["corrections"] is not None else None

    def add(self, incident_id: str, inputs: str, sources: dict[str, str], result: OffsideStatus,
            at: datetime | None = None, corrections: SavedCorrections | None = None) -> None:
        at, now = at or now_utc(), summary_of(result)
        with self.database.changing() as db:
            rows = self._newest(incident_id, 2)
            last = rows[0] if rows else None
            if last is not None and _says(_summary(last)) != _says(now) and len(rows) == 2:
                _, before_that = _corrected(_summary(rows[1]), _summary(last))
                _, since = _corrected(_summary(last), now)
                # Going back to an answer is a step of its own.
                quiet = (not json.loads(last["made_again"]) and not _made_again(json.loads(last["sources"]), sources)
                         and last["left_for"] is None and rows[1]["left_for"] is None)
                if since and since == before_that and quiet and at - datetime.fromisoformat(last["made_at"]) < SAME_GO:
                    db.execute("DELETE FROM answer_history WHERE number = ?", (last["number"],))
                    last = rows[1]
            if last is not None and _says(_summary(last)) == _says(now):
                # The same again: it is as good as made from what there is now.
                db.execute("UPDATE answer_history SET inputs = ?, sources = ?, corrections = ?, left_for = NULL "
                           "WHERE number = ?", (inputs, json.dumps(sources), _packed(corrections), last["number"]))
                return
            again = _made_again(json.loads(last["sources"]), sources) if last is not None else []
            words = _corrected(_summary(last), now)[0] if last is not None else []
            self._insert(db, incident_id, at, inputs, sources, again, [*again, *words], result, now, corrections)
            db.execute("DELETE FROM answer_history WHERE incident_id = ? AND number NOT IN (SELECT number FROM "
                       "answer_history WHERE incident_id = ? ORDER BY number DESC LIMIT ?)",
                       (incident_id, incident_id, KEEP))

    @staticmethod
    def _insert(db: sqlite3.Connection, incident_id: str, at: datetime, inputs: str, sources: dict[str, str],
                again: Sequence[str], changes: Sequence[str], result: OffsideStatus, summary: AnswerSummary,
                corrections: SavedCorrections | None, left_for: datetime | None = None) -> None:
        db.execute("INSERT INTO answer_history (incident_id, made_at, inputs, sources, made_again, changes, summary, "
                   "result, corrections, left_for) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                   (incident_id, at.isoformat(), inputs, json.dumps(sources), json.dumps(again), json.dumps(changes),
                    summary.model_dump_json(), zlib.compress(result.model_dump_json().encode()), _packed(corrections),
                    left_for.isoformat() if left_for is not None else None))

    def leave(self, incident_id: str, made_at: datetime) -> None:
        """The user goes back from the newest answer to the one given at
        ``made_at``: the next one written down says so."""
        with self.database.changing() as db:
            rows = self._newest(incident_id, 1)
            if rows:
                db.execute("UPDATE answer_history SET left_for = ? WHERE number = ?",
                           (made_at.isoformat(), rows[0]["number"]))

    def follow_people(self, incident_id: str, moved: dict[str, str | None]) -> None:
        """Everyone was looked for again and has another key (``workspace.new_keys``):
        the earlier answers are about the same people under it. Those not found
        again get a key that nobody has."""
        if not moved:
            return
        def now(text: str) -> str:
            return renamed(text, moved)

        def within(packed: bytes | None) -> bytes | None:
            return None if packed is None else zlib.compress(now(zlib.decompress(packed).decode()).encode())

        try:
            with self.database.changing() as db:
                for r in self._newest(incident_id, KEEP):
                    db.execute("UPDATE answer_history SET changes = ?, summary = ?, result = ?, corrections = ? "
                               "WHERE number = ?", (now(r["changes"]), now(r["summary"]), within(r["result"]),
                                                    within(r["corrections"]), r["number"]))
        except (sqlite3.Error, OSError) as exc:
            log.warning("The earlier answers of %s could not follow its people: %s", incident_id, exc)

    # --- reading it -----------------------------------------------------------

    def _newest(self, incident_id: str, count: int) -> list[sqlite3.Row]:
        return self.database.rows("SELECT * FROM answer_history WHERE incident_id = ? ORDER BY number DESC LIMIT ?",
                                  (incident_id, count))

    def list(self, incident_id: str, inputs: str | None = None, now: SavedCorrections | None = None) -> list[PastAnswer]:
        """The newest first; ``inputs`` and ``now``: what is saved, and set
        by hand, at present, to tell the current one and what differs."""
        rows = self._newest(incident_id, KEEP)
        out = []
        for n, r in enumerate(rows):
            then = _unpacked(r["corrections"])
            out.append(PastAnswer(
                **_summary(r).model_dump(), number=r["number"], made_at=r["made_at"], changes=json.loads(r["changes"]),
                current=n == 0 and r["inputs"] == inputs, back_to=rows[n + 1]["left_for"] if n + 1 < len(rows) else None,
                corrected="unknown" if then is None or now is None else "other" if differing(then, now) else "same"))
        return out

    def number_of(self, incident_id: str, made_at: datetime) -> int | None:
        """The number of the answer given then, which is the same wherever its project is."""
        rows = self.database.rows("SELECT number FROM answer_history WHERE incident_id = ? AND made_at = ?",
                                  (incident_id, made_at.isoformat()))
        return rows[0]["number"] if rows else None

    def corrections(self, incident_id: str, number: int) -> tuple[datetime, SavedCorrections | None] | None:
        """When an answer was given, and what was set by hand for it."""
        rows = self.database.rows("SELECT made_at, corrections FROM answer_history WHERE incident_id = ? AND "
                                  "number = ?", (incident_id, number))
        return (datetime.fromisoformat(rows[0]["made_at"]), _unpacked(rows[0]["corrections"])) if rows else None

    def get(self, incident_id: str, number: int) -> OffsideStatus | None:
        rows = self.database.rows("SELECT result FROM answer_history WHERE incident_id = ? AND number = ?",
                                  (incident_id, number))
        return OffsideStatus.model_validate_json(zlib.decompress(rows[0]["result"])) if rows else None

    # --- moving it with its project ---------------------------------------------

    def archived(self, incident_id: str) -> list[ArchivedAnswer]:
        """All of them, the oldest first."""
        return [ArchivedAnswer(made_at=r["made_at"], inputs=r["inputs"], sources=json.loads(r["sources"]),
                               changes=json.loads(r["changes"]), corrections=_unpacked(r["corrections"]),
                               left_for=r["left_for"],
                               result=OffsideStatus.model_validate_json(zlib.decompress(r["result"])))
                for r in reversed(self._newest(incident_id, KEEP))]

    def bring_in(self, incident_id: str, answers: Sequence[ArchivedAnswer]) -> None:
        with self.database.changing() as db:
            for a in answers[-KEEP:]:
                if a.result.result is not None and a.result.inputs is not None:
                    self._insert(db, incident_id, a.made_at, a.inputs, a.sources, [], a.changes, a.result,
                                 summary_of(a.result), a.corrections, a.left_for)

    def forget(self, incident_id: str) -> None:
        with self.database.changing() as db:
            db.execute("DELETE FROM answer_history WHERE incident_id = ?", (incident_id,))


def _packed(corrections: SavedCorrections | None) -> bytes | None:
    return None if corrections is None else zlib.compress(corrections.model_dump_json().encode())


def _unpacked(data: bytes | None) -> SavedCorrections | None:
    """``None`` too when this version cannot read it: the answer is still there."""
    try:
        return None if data is None else SavedCorrections.model_validate_json(zlib.decompress(data))
    except (ValueError, zlib.error) as exc:
        log.warning("What was set by hand for an earlier answer could not be read: %s", exc)
        return None


def _summary(row: sqlite3.Row) -> AnswerSummary:
    return AnswerSummary.model_validate_json(row["summary"])


@router.get("/api/incidents/{incident_id}/offside/history")
def get_history(incident_id: str, request: Request) -> list[PastAnswer]:
    """Every answer the incident has had, the newest first, with what was
    changed before each. The one it has now is given first, so that it is
    among them."""
    from . import answers
    from .offside import get_offside

    get_offside(incident_id, request)
    state = request.app.state
    return state.answer_history.list(incident_id, answers.current_version(request.app, incident_id),
                                     taken(state.incident_store, incident_id))


@router.get("/api/incidents/{incident_id}/offside/history/{number}")
def get_past_answer(incident_id: str, number: int, request: Request) -> OffsideStatus:
    """One of them, with everything it said at the time."""
    found = request.app.state.answer_history.get(incident_id, number)
    if found is None:
        raise _unknown_answer()
    return found


def _unknown_answer() -> HTTPException:
    return HTTPException(status.HTTP_404_NOT_FOUND, f"There is no such answer. Only the newest {KEEP} of an incident "
                                                    "are kept.")


@router.post("/api/incidents/{incident_id}/offside/history/{number}/return")
def go_back(incident_id: str, number: int, request: Request, made_at: datetime | None = None) -> ReturnedAnswer:
    """Set everything by hand as it was for an earlier answer. The one there
    is now is written down first, so that nothing is lost. What rests on a
    part that changed (the pitch, someone's kind) is then out of date.
    ``made_at``: when it was given, which counts instead of its number."""
    from . import answers
    from .jobs import is_left_alone

    app = request.app
    history: AnswerHistory = app.state.answer_history
    if made_at is not None:
        number = history.number_of(incident_id, made_at)
    found = history.corrections(incident_id, number) if number is not None else None
    if found is None:
        raise _unknown_answer()
    given_at, then = found
    if then is None:
        raise HTTPException(status.HTTP_409_CONFLICT, "This answer is from before your corrections were kept with "
                                                      "it, so they cannot be put back.")
    if not is_left_alone(app, incident_id):
        raise HTTPException(status.HTTP_409_CONFLICT, "Something is still being made for this incident. Wait until "
                                                      "it has ended, or stop it.")
    answers.write_down(app, incident_id)
    changed, lost = put_back(request, incident_id, then)
    if changed:
        history.leave(incident_id, given_at)
    return ReturnedAnswer(changed=changed, lost=lost)

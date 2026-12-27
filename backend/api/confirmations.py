"""Confirming what the system found: the user looked, and it is right.

They often see at a glance what the system can only give a chance of: whether
the drawn lines sit on the painted ones, or who is a player of which team.
Confirming moves nobody and no line. It makes the answer surer:

- the pitch: its part of the ± is smaller, as measured on frames whose lines do
  sit on the painted ones (``offside.uncertainty.CONFIRMED_SCALE``);
- the ball where it was found, by setting it there (``api.selection``): the ±
  no longer allows for the ball track's own doubt;
- the moment, in the workspace: the ± no longer allows for the other frame
  (``answers.other_frame``);
- a person in their team, or that everyone is marked: no error in metres, so
  no ±. It settles the question (``backend.vision.offside.doubts``,
  ``api.quality``), and with it any verdict that waited for it. So does setting
  the opponents out of view.

In the reconstruction's score (``api.quality``) what is confirmed is as good as
certain not to be wrong. It is no more exact than its ± says.

- ``PUT .../selection/confirmed`` (``{"what": "pitch"}``, ``{"what":
  "everyone"}``: nobody in the picture was missed, or ``{"what": "person",
  "key": "det_004"}``: a player, in the team they have);
- ``DELETE .../selection/confirmed/{what}?key=`` takes it back.

Each lapses with what it is about: another pitch, people looked for again,
someone put in another team. A pitch that too few or contradicting marks were
fitted to cannot be confirmed: its lines can sit on the paint in the frame while
the rest of it is far off.
"""

from __future__ import annotations

from fastapi import APIRouter, HTTPException, Request, status

from backend.vision.detection import Detection
from backend.vision.selection import ELIGIBLE_CLASSES

from . import selection as selection_api
from .incident_store import IncidentStore, now_utc
from .offside import NOT_BY_EYE, against_the_pitch
from .selection_models import Confirmable, Confirmation, ConfirmChange, SelectionRecord, SelectionStatus

router = APIRouter(tags=["selection"])


def _conflict(message: str) -> HTTPException:
    return HTTPException(status.HTTP_409_CONFLICT, message)


def _with(confirmed: list[Confirmation], new: Confirmation) -> list[Confirmation]:
    """``new`` in place of what was said of the same thing."""
    return [*(c for c in confirmed if (c.what, c.key) != (new.what, new.key)), new]


def _pitch(store: IncidentStore, incident_id: str, change) -> SelectionStatus:
    """The pitch can be confirmed before anyone is found on it.
    ``change``: from the calibration and what is confirmed, to what is then."""
    ctx = selection_api._context(store, incident_id)
    calibration = selection_api._get(store.get_calibration, incident_id)
    if calibration is None:
        raise _conflict("There is no pitch yet.")
    if not isinstance(ctx, str):
        after = change(calibration, ctx.record.confirmed)
        return selection_api._status(ctx) if after == ctx.record.confirmed else selection_api._save(store, ctx, confirmed=after)
    record = selection_api._get(store.get_selection, incident_id) or SelectionRecord(incident_id=incident_id, updated_at=now_utc())
    after = change(calibration, record.confirmed)
    if after != record.confirmed:
        store.save_selection(record.model_copy(update={"confirmed": after, "updated_at": now_utc()}))
    return selection_api.unavailable(store, incident_id, ctx)


@router.put("/api/incidents/{incident_id}/selection/confirmed")
def confirm(incident_id: str, change: ConfirmChange, request: Request) -> SelectionStatus:
    store: IncidentStore = request.app.state.incident_store
    if change.what == "pitch":
        def said(calibration, confirmed):
            if against_the_pitch(calibration) in NOT_BY_EYE:
                raise _conflict("Too little fixes this pitch for the eye to tell: add a line or a corner first.")
            return _with([c for c in confirmed if c.what != "pitch"], Confirmation(what="pitch", of=calibration.updated_at))
        return _pitch(store, incident_id, said)
    ctx = selection_api._ready(store, incident_id)
    if change.what == "everyone":
        new = Confirmation(what="everyone", of=ctx.detections.created_at)
    else:
        people = selection_api._status(ctx).selection.people
        person = next((p for p in people if p.key == change.key), None)
        if person is None:
            raise HTTPException(status.HTTP_404_NOT_FOUND, f"No person {change.key} in the selection.")
        if person.class_name not in ELIGIBLE_CLASSES:
            raise _conflict(f"{person.key} is not a player: make them one first.")
        found = selection_api._person(ctx, person.key)
        new = Confirmation(what="person", key=person.key, box=found.box if isinstance(found, Detection) else None, team=person.team)
    return selection_api._save(store, ctx, confirmed=_with(ctx.record.confirmed, new))


@router.delete("/api/incidents/{incident_id}/selection/confirmed/{what}")
def take_back(incident_id: str, what: Confirmable, request: Request, key: str | None = None) -> SelectionStatus:
    store: IncidentStore = request.app.state.incident_store
    if what == "pitch":
        return _pitch(store, incident_id, lambda _, confirmed: [c for c in confirmed if c.what != "pitch"])
    ctx = selection_api._ready(store, incident_id)
    return selection_api._save(store, ctx, confirmed=[
        c for c in ctx.record.confirmed if c.what != what or (what == "person" and c.key != key)])

"""``GET``, ``PUT`` and ``DELETE /api/incidents/{id}/verdict``: what the user
decided, once they had seen the answer. The app's answer is an estimate of a
position; this is the conclusion a person drew from it. It changes nothing
that is worked out, and nothing that is worked out changes it: when the
answer is another one later, both are given and the user is told.
"""

from __future__ import annotations

from fastapi import APIRouter, HTTPException, Request, status

from .answer_history import renamed
from .incident_store import IncidentNotFoundError, IncidentStore, now_utc
from .offside_models import OffsideStatus
from .verdict_models import DecidedOn, VerdictChange, VerdictRecord, VerdictStatus

router = APIRouter(tags=["verdict"])

#: Two answers this close say the same to a person: they are given in centimetres.
SAME_M = 0.01


def saved(store: IncidentStore, incident_id: str) -> VerdictRecord | None:
    try:
        return store.get_verdict(incident_id)
    except (IncidentNotFoundError, ValueError):
        return None


def answer_about(answer: OffsideStatus, key: str) -> DecidedOn | None:
    result = answer.result
    attacker = next((a for a in result.attackers if a.key == key), None) if result is not None else None
    if attacker is None or result.line is None:
        return None
    return DecidedOn(key=key, margin_m=attacker.margin_m, range_m=attacker.uncertainty.range_m,
                     classification=attacker.classification, line_goal_distance_m=result.line.goal_distance_m,
                     approach=answer.inputs.approach)


def _same(a: DecidedOn, b: DecidedOn | None) -> bool:
    return (b is not None and a.classification == b.classification and abs(a.margin_m - b.margin_m) < SAME_M
            and abs(a.line_goal_distance_m - b.line_goal_distance_m) < SAME_M)


def status_of(request: Request, incident_id: str) -> tuple[VerdictStatus, OffsideStatus]:
    """The verdict beside the answer there is now."""
    from .offside import get_offside

    answer = get_offside(incident_id, request)
    record = saved(request.app.state.incident_store, incident_id)
    if record is None:
        return VerdictStatus(), answer
    now = answer_about(answer, record.answer.key)
    return VerdictStatus(verdict=record, now=now, changed=not _same(record.answer, now)), answer


@router.get("/api/incidents/{incident_id}/verdict")
def get_verdict(incident_id: str, request: Request) -> VerdictStatus:
    return status_of(request, incident_id)[0]


@router.put("/api/incidents/{incident_id}/verdict")
def decide(incident_id: str, change: VerdictChange, request: Request) -> VerdictStatus:
    """Decide, or decide again, on the answer as it is now."""
    from .offside import get_offside

    now = answer_about(get_offside(incident_id, request), change.about)
    if now is None:
        raise HTTPException(status.HTTP_409_CONFLICT, "There is no answer about them to decide on.")
    record = request.app.state.incident_store.save_verdict(VerdictRecord(
        incident_id=incident_id, decided_at=now_utc(), decision=change.decision, note=change.note.strip(), answer=now))
    return VerdictStatus(verdict=record, now=now)


@router.delete("/api/incidents/{incident_id}/verdict")
def undecide(incident_id: str, request: Request) -> VerdictStatus:
    """It is open again."""
    store: IncidentStore = request.app.state.incident_store
    try:
        store.get(incident_id)
        store.delete_verdict(incident_id)
    except IncidentNotFoundError:
        raise HTTPException(status.HTTP_404_NOT_FOUND, "Unknown incident id.") from None
    return VerdictStatus()


def follow_people(store: IncidentStore, incident_id: str, moved: dict[str, str | None]) -> None:
    """Everyone was looked for again: it is about the same person under the
    key they have now (``workspace.new_keys``)."""
    record = saved(store, incident_id)
    if record is not None and record.answer.key in moved:
        store.save_verdict(record.model_copy(update={"answer": record.answer.model_copy(update={
            "key": renamed(record.answer.key, moved)})}))

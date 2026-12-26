"""``GET`` and ``PATCH /api/incidents/{id}/workspace``: the names the user gave
and how far they have got (``workspace_models``). Nothing is worked out from
them, so saving one never puts anything out of date.
"""

from __future__ import annotations

import numpy as np
from fastapi import APIRouter, HTTPException, Request, status

from backend.vision.detection import FrameDetections
from backend.vision.detection.classes import PERSON_CLASSES
from backend.vision.detection.masks import iou, match_greedy

from .detection_corrections import CARRY_OVER_IOU
from .incident_store import IncidentNotFoundError, IncidentStore, now_utc
from .workspace_models import WorkspaceChange, WorkspaceRecord

router = APIRouter(tags=["workspace"])


def saved(store: IncidentStore, incident_id: str) -> WorkspaceRecord | None:
    try:
        return store.get_workspace(incident_id)
    except (IncidentNotFoundError, ValueError):
        return None


def changed(record: WorkspaceRecord, change: WorkspaceChange) -> WorkspaceRecord:
    given = {k: v for k in change.model_fields_set if (v := getattr(change, k)) is not None}
    names = {**record.names, **given.pop("names", {})}
    return record.model_copy(update={**given, "names": {k: n for k, n in names.items() if n and n.strip()},
                                     "updated_at": now_utc()})


def _known(store: IncidentStore, incident_id: str) -> None:
    try:
        store.get(incident_id)
    except IncidentNotFoundError:
        raise HTTPException(status.HTTP_404_NOT_FOUND, "Unknown incident id.") from None


@router.get("/api/incidents/{incident_id}/workspace")
def get_workspace(incident_id: str, request: Request) -> WorkspaceRecord | None:
    """``null``: nothing has been saved yet."""
    store: IncidentStore = request.app.state.incident_store
    _known(store, incident_id)
    return saved(store, incident_id)


@router.patch("/api/incidents/{incident_id}/workspace")
def change_workspace(incident_id: str, change: WorkspaceChange, request: Request) -> WorkspaceRecord:
    store: IncidentStore = request.app.state.incident_store
    _known(store, incident_id)
    return store.change_workspace(incident_id, lambda record: changed(record, change))


def new_keys(before: FrameDetections, now: FrameDetections) -> dict[str, str | None]:
    """After detecting again: the key each person has now, for those whose key
    is another one; ``None``: they were not found again. The same person is
    the one whose box overlaps, as for the corrections
    (``detection_corrections``)."""
    old = [d for d in before.detections if d.class_name in PERSON_CLASSES]
    new = [d for d in now.detections if d.class_name in PERSON_CLASSES]
    pairs = match_greedy(iou(np.array([d.box.as_list() for d in old]), np.array([d.box.as_list() for d in new])),
                         CARRY_OVER_IOU) if old and new else []
    became = {old[r].id: new[c].id for r, c in pairs}
    return {d.id: became.get(d.id) for d in old if became.get(d.id) != d.id}


def follow_people(store: IncidentStore, incident_id: str, moved: dict[str, str | None]) -> int:
    """Everyone keeps the name they were given under their new key
    (``new_keys``). Returns how many names belong to nobody any more; those
    are dropped."""
    record = saved(store, incident_id)
    if record is None or not moved:
        return 0
    store.change_workspace(incident_id, lambda r: r.model_copy(update={
        "names": {to: name for k, name in r.names.items() if (to := moved.get(k, k)) is not None},
        "referees": [to for k in r.referees if (to := moved.get(k, k)) is not None], "updated_at": now_utc()}))
    return sum(moved.get(k, k) is None for k in record.names)

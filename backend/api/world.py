"""World scene routes: the incident's people, bodies, ball and camera in the
one world frame of the 3D scene (``backend.vision.world``).

- ``GET /api/incidents/{id}/world`` builds the scene from the saved inputs
  as they are now (like the selection, it is never stale): the offside
  selection's people and ball, the calibration's camera and, with
  ``approach`` (``appearance``, ``geometric``, ``hybrid``), that
  reconstruction's bodies when they are of the current detections and
  calibration. ``align`` (``image`` or ``ground``) says whether a body
  keeps the place its reconstruction gave it or is moved onto its ground
  position. Each object says where it was seen, the frame its estimate
  was in, how it was taken into the world, its root against its pitch
  position, the corrections made, and its final world coordinates.
- ``POST`` on the same path builds it and stores it (``world.json``), so
  later steps work from fixed coordinates; ``GET .../world/stored``
  returns the stored one.
"""

from __future__ import annotations

from fastapi import APIRouter, HTTPException, Request, status

from backend.vision.reconstruction.models import Approach
from backend.vision.world.models import AlignMode
from backend.vision.world.scene import build_scene

from . import selection as selection_api
from .bodies import _stale_reason
from .incident_store import IncidentNotFoundError, IncidentStore, now_utc
from .world_models import WorldInputs, WorldRecord, WorldStatus

router = APIRouter(tags=["world"])


def _store(request: Request) -> IncidentStore:
    return request.app.state.incident_store


def _get(read, *args):
    try:
        return read(*args)
    except (IncidentNotFoundError, ValueError):
        return None


def _build(store: IncidentStore, incident_id: str, approach: Approach | None, align: AlignMode) -> WorldStatus:
    ctx = selection_api._context(store, incident_id)
    if isinstance(ctx, str):
        return WorldStatus(state="unavailable", reason=ctx)
    sel = selection_api._status(ctx)
    warnings: list[str] = []
    record = None
    if approach is not None:
        record = _get(store.get_bodies, incident_id, approach)
        if record is None:
            warnings.append(f"No {approach} bodies yet: the people stand at their ground positions.")
        elif (reason := _stale_reason(record, ctx)) is not None:
            warnings.append(f"The {approach} bodies were left out: {reason}")
            record = None
    scene = build_scene(sel.selection, ctx.projector, record.result if record is not None else None, align, warnings)
    inputs = WorldInputs(selection=sel.inputs, selection_corrected_at=sel.corrected_at, approach=approach,
                         bodies_created_at=record.created_at if record is not None else None, align=align)
    stored = _get(store.get_world, incident_id)
    return WorldStatus(state="ready", inputs=inputs, scene=scene,
                       stored_at=stored.created_at if stored is not None else None,
                       stored_current=None if stored is None else stored.inputs == inputs)


@router.get("/api/incidents/{incident_id}/world")
def world(incident_id: str, request: Request, approach: Approach | None = None,
          align: AlignMode = "image") -> WorldStatus:
    return _build(_store(request), incident_id, approach, align)


@router.post("/api/incidents/{incident_id}/world")
def store_world(incident_id: str, request: Request, approach: Approach | None = None,
                align: AlignMode = "image") -> WorldRecord:
    store = _store(request)
    built = _build(store, incident_id, approach, align)
    if built.state != "ready":
        raise HTTPException(status.HTTP_409_CONFLICT, built.reason)
    return store.save_world(WorldRecord(incident_id=incident_id, created_at=now_utc(), inputs=built.inputs,
                                        scene=built.scene))


@router.get("/api/incidents/{incident_id}/world/stored")
def stored_world(incident_id: str, request: Request) -> WorldRecord:
    store = _store(request)
    try:
        store.get(incident_id)
    except IncidentNotFoundError:
        raise HTTPException(status.HTTP_404_NOT_FOUND, "Unknown incident id.") from None
    record = _get(store.get_world, incident_id)
    if record is None:
        raise HTTPException(status.HTTP_404_NOT_FOUND, "No world scene stored for this incident.")
    return record

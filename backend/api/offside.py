"""Offside routes: what the offside boundary is worked out from.

``GET /api/incidents/{id}/offside`` takes the incident's selection and world
scene as the saved inputs give them now and returns
(``backend.vision.offside``): the attack and its axis, every opponent in
view ranked by their most goal-side eligible body part, the second-last
opponent, and the ball at its reconstructed height. ``approach`` chooses
the bodies as for the final scene (``auto``: the first current one of
hybrid, appearance and geometric; ``none``: where people stand).

The attack and the opponents out of the frame are set through the
selection's routes (``.../selection/attack/team``, ``.../attack/direction``,
``.../selection/opponents-out-of-view``).
"""

from __future__ import annotations

from typing import Literal

from fastapi import APIRouter, Request
from pydantic import BaseModel, ConfigDict

from backend.vision.offside import ContactMoment, OffsideInputs, offside_inputs
from backend.vision.world.models import AlignMode

from . import selection as selection_api
from .incident_store import IncidentStore
from .scene import _approach, _incident
from .scene_models import SceneApproach
from .world import _meshes, place

router = APIRouter(tags=["offside"])


class OffsideStatus(BaseModel):
    """``unavailable``: ``reason`` says what is missing (detections, a
    calibration). ``ready``: ``inputs`` is the calculation, which says itself
    when the attack is not chosen."""

    model_config = ConfigDict(extra="forbid")

    state: Literal["ready", "unavailable"]
    reason: str | None = None
    inputs: OffsideInputs | None = None


def build(store: IncidentStore, incident_id: str, requested: SceneApproach = "auto",
          align: AlignMode = "image") -> OffsideStatus:
    incident = _incident(store, incident_id)
    ctx = selection_api._context(store, incident_id)
    if isinstance(ctx, str):
        return OffsideStatus(state="unavailable", reason=ctx)
    scene, sel, record = place(store, incident_id, ctx, _approach(store, incident_id, ctx, requested), align)
    loaded = _meshes(store, incident_id, scene.approach) if record is not None and scene.approach else None
    moment = ContactMoment(frame_index=incident.timing.frame_index, time_s=incident.timing.time_s)
    result = offside_inputs(sel.selection, scene, moment, loaded[0].vertices if loaded is not None else None)
    return OffsideStatus(state="ready", inputs=result)


@router.get("/api/incidents/{incident_id}/offside")
def get_offside(incident_id: str, request: Request, approach: SceneApproach = "auto",
                align: AlignMode = "image") -> OffsideStatus:
    return build(request.app.state.incident_store, incident_id, approach, align)

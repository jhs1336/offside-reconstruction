"""Offside routes: the offside boundary, and each attacker's margin to it.

``GET /api/incidents/{id}/offside`` takes the incident's selection and world
scene as the saved inputs give them now and returns
(``backend.vision.offside``): the attack and its axis, every opponent in
view ranked by their most goal-side eligible body part, the second-last
opponent, and the ball at its reconstructed height (``inputs``); then the
boundary, and for every attacker the margin of each eligible body part, its
uncertainty by source, and whether that allows calling it an offside or an
onside position (``result``). It is an estimate of a position, not of an
offence. ``approach`` chooses the bodies as for the final scene (``auto``:
the first current one of hybrid, appearance and geometric; ``none``: where
people stand).

The attack and the opponents out of the frame are set through the
selection's routes (``.../selection/attack/team``, ``.../attack/direction``,
``.../selection/opponents-out-of-view``).
"""

from __future__ import annotations

from typing import Literal

from fastapi import APIRouter, Request
from pydantic import BaseModel, ConfigDict

from backend.vision.offside import (
    ContactMoment,
    ErrorInputs,
    OffsideInputs,
    OffsideResult,
    offside_inputs,
    offside_result,
    speed_along,
)
from backend.vision.world.models import AlignMode

from . import selection as selection_api
from .incident_models import IncidentRecord
from .incident_store import IncidentStore
from .scene import _approach, _incident
from .scene_models import SceneApproach
from .world import _meshes, place

router = APIRouter(tags=["offside"])

#: Frames a second when the video's own rate was not measured.
DEFAULT_FRAME_RATE = 25.0


class OffsideStatus(BaseModel):
    """``unavailable``: ``reason`` says what is missing (detections, a
    calibration). ``ready``: ``inputs`` says what was measured, or that the
    attack is not chosen; ``result`` is then ``None``."""

    model_config = ConfigDict(extra="forbid")

    state: Literal["ready", "unavailable"]
    reason: str | None = None
    inputs: OffsideInputs | None = None
    result: OffsideResult | None = None


def _errors(incident: IncidentRecord, ctx: selection_api.Context) -> ErrorInputs:
    """What the saved records say about the calculation's errors."""
    timing, camera = incident.timing, ctx.calibration.camera
    known = camera.uncertainty if camera is not None else None
    speeds = {}
    track_of = selection_api.tracks_of_people(ctx)
    if track_of:
        paths: dict[str, list[tuple[float, float]]] = {}
        at = None
        for p in ctx.track_positions.result.positions:
            if p.track_id in track_of:
                paths.setdefault(track_of[p.track_id], []).append((p.time_s, p.position.pitch_m[0]))
                if p.frame_index == ctx.player_tracks.incident_frame_index:
                    at = p.time_s
        if at is not None:
            speeds = {key: v for key, path in paths.items() if (v := speed_along(*zip(*path), at)) is not None}
    return ErrorInputs(
        projector=ctx.projector, camera_parameters=known.parameters if known is not None else (),
        camera_covariance=known.covariance if known is not None else (),
        calibrated_automatically=ctx.calibration.method == "automatic",
        frame_interval_s=1 / (timing.measured_frame_rate or DEFAULT_FRAME_RATE),
        suggested_frame=incident.candidate is not None and incident.candidate.offset_frames == 0, speeds=speeds)


def build(store: IncidentStore, incident_id: str, requested: SceneApproach = "auto",
          align: AlignMode = "image") -> OffsideStatus:
    incident = _incident(store, incident_id)
    ctx = selection_api._context(store, incident_id)
    if isinstance(ctx, str):
        return OffsideStatus(state="unavailable", reason=ctx)
    scene, sel, record = place(store, incident_id, ctx, _approach(store, incident_id, ctx, requested), align)
    loaded = _meshes(store, incident_id, scene.approach) if record is not None and scene.approach else None
    moment = ContactMoment(frame_index=incident.timing.frame_index, time_s=incident.timing.time_s)
    meshes = loaded[0].vertices if loaded is not None else None
    inputs = offside_inputs(sel.selection, scene, moment, meshes)
    return OffsideStatus(state="ready", inputs=inputs,
                         result=offside_result(inputs, sel.selection, scene, meshes, _errors(incident, ctx)))


@router.get("/api/incidents/{incident_id}/offside")
def get_offside(incident_id: str, request: Request, approach: SceneApproach = "auto",
                align: AlignMode = "image") -> OffsideStatus:
    return build(request.app.state.incident_store, incident_id, approach, align)

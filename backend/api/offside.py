"""Offside routes: the offside boundary, and each attacker's margin to it.

``GET /api/incidents/{id}/offside`` takes the incident's selection and world
scene as the saved inputs give them now and returns
(``backend.vision.offside``): the attack and its axis, every opponent in
view ranked by their most goal-side eligible body part, the second-last
opponent, and the ball at its reconstructed height (``inputs``); then the
boundary, and for every attacker the margin of each eligible body part, its
uncertainty by source, and whether that allows calling it an offside or an
onside position (``result``). Where something it rests on is not settled, such
as which team attacks, no verdict is given and ``doubts`` say why. It is an estimate of a position, not of an
offence. ``approach`` chooses the bodies as for the final scene (``auto``:
the ones the user measures on, else the first current one of hybrid,
appearance and geometric; ``none``: where people stand).

**The system's estimate is never lost.** Whatever the user corrected
(``corrections``, here or in the selection), the calculation is also made
without it, and returned as ``automatic``. Only an attacking team or a
direction the system could not tell is taken from the user there too.
Detections, teams, tracks and the calibration are the saved ones in both.

The attack, the ball, the roles and the opponents out of the frame are
corrected through the selection's routes. The calculation itself is
corrected here; each route returns the new ``SelectionStatus``, as those do:

- ``PUT``/``DELETE .../offside/second-last`` (``{"key": "det_003"}``);
- ``PUT``/``DELETE .../offside/opponents/{key}``: whether an opponent counts
  for the line (``{"counts": false}``: off the pitch with the referee's leave;
  ``true``: they left it without, though they stand outside it);
- ``PUT``/``DELETE .../offside/bodies``: the reconstruction everyone is
  measured on (``{"bodies": "geometric"}``, or ``"none"``);
- ``PUT``/``DELETE .../offside/parts/{key}``: the body part a person is
  measured at, and where it is when marked on the frame (``{"part": "left
  foot", "image": [u, v]}``);
- ``PUT``/``DELETE .../offside/boundary``: ``{"x_m": 88.2}``, or a point of
  the pitch it goes through (``{"image": [u, v]}``).
"""

from __future__ import annotations

import math
from dataclasses import replace
from typing import Literal

import numpy as np
from fastapi import APIRouter, HTTPException, Request, status

from backend.vision.detection import Detection
from backend.vision.ground_positions.projection import GroundProjector
from backend.vision.offside import (
    ContactMoment,
    ErrorInputs,
    MeasuredPart,
    OffsideCorrections,
    Unfound,
    marked_point,
    offside_inputs,
    offside_result,
    on_the_body,
    resolve_attack,
    speed_along,
    why_opponent,
    with_doubts,
)
from backend.vision.reconstruction.models import Approach
from backend.vision.selection import AttackDirection, OffsideSelection
from backend.vision.teams.models import TEAM_LABELS
from backend.vision.world.models import AlignMode, WorldScene

from . import answers
from . import selection as selection_api
from .body_windows import CAMERA_AGREEMENT_PX, mapping_disagreement
from .calibration_models import CalibrationRecord
from .incident_models import IncidentRecord
from .incident_store import PREVIEW_APPROACH, IncidentNotFoundError, IncidentStore
from .offside_models import (
    AppliedCorrection,
    BodiesChange,
    BoundaryChange,
    CountsChange,
    OffsideChoices,
    OffsideEstimate,
    OffsideStatus,
    PartChange,
    PartChoice,
    SecondLastChange,
)
from .scene_models import SceneApproach
from .selection_models import (
    BoundaryCorrection,
    CountedCorrection,
    PartCorrection,
    SecondLastCorrection,
    SelectionRecord,
    SelectionStatus,
)
from .world import _meshes, choose_approach, current_approaches, place

router = APIRouter(tags=["offside"])

#: Frames a second when the video's own rate was not measured.
DEFAULT_FRAME_RATE = 25.0


#: Fewer markings than this do not place a pitch by themselves.
FEW_MARKINGS = 3
#: What looking at the drawn lines cannot settle (``against_the_pitch``).
NOT_BY_EYE = ("unchecked", "poor", "thin")


def against_the_pitch(calibration: CalibrationRecord) -> Literal["unchecked", "poor", "thin", "low"] | None:
    """What the fit says against itself (``backend.vision.offside.doubts``)."""
    automatic = calibration.automatic
    if automatic is not None:
        # The frames around it, or the user, may say where the pitch is all the same.
        alone = automatic.hypothesis != "track" and not automatic.corrections and not automatic.line_corrections
        if alone and automatic.quality is not None and automatic.quality.markings_seen < FEW_MARKINGS:
            return "thin"
        missed = any(not c.followed for c in (*automatic.corrections, *automatic.line_corrections))
        return "low" if automatic.confidence == "low" or missed else None
    quality = calibration.fit.quality if calibration.fit is not None else None
    return quality.rating if quality is not None and quality.rating in ("unchecked", "poor") else None


def own_lines(ctx: selection_api.Context) -> GroundProjector | None:
    """The pitch as its own lines put it, if the camera saved with it, which
    everyone is placed through, does not follow them."""
    camera, saved = ctx.projector.camera, ctx.calibration
    if camera is None or mapping_disagreement(saved.homography_pitch_to_image, saved.lens_k, camera) <= CAMERA_AGREEMENT_PX:
        return None
    return GroundProjector.of_homography(np.asarray(saved.homography_pitch_to_image), saved.lens_k, camera.width, camera.height)


def tracked_ball_px(ctx: selection_api.Context, selection: OffsideSelection) -> float | None:
    """How well (px) the ball track knows where the ball is in this frame, if
    the ball used is the one it follows and the user has not said it is there."""
    ball, track = selection.ball, ctx.ball_track
    if ball is None or ball.source == "corrected" or track is None:
        return None
    point = track.result.at(track.incident_frame_index)
    if point is None or math.dist((point.x, point.y), ball.image) > selection_api.BALL_MATCH_PX:
        return None
    return point.uncertainty_px


def _errors(store: IncidentStore, incident: IncidentRecord, ctx: selection_api.Context, selection: OffsideSelection,
            other_frame: float) -> ErrorInputs:
    """What the saved records say about the calculation's errors."""
    timing, camera = incident.timing, ctx.calibration.camera
    known = camera.uncertainty if camera is not None else None
    pitch = against_the_pitch(ctx.calibration)
    if pitch is None and selection_api.pitch_apart(store, ctx.incident_id, ctx.calibration) is not None:
        pitch = "apart"
    confirmed = pitch not in NOT_BY_EYE and selection_api.pitch_confirmed(ctx.record, ctx.calibration) is not None
    if confirmed:
        pitch = None  # it asks to compare the lines, which the user has done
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
        pitch=pitch, pitch_confirmed=confirmed, other_frame=other_frame, ball_px=tracked_ball_px(ctx, selection),
        own_lines=own_lines(ctx),
        projector=ctx.projector, camera_parameters=known.parameters if known is not None else (),
        camera_covariance=known.covariance if known is not None else (),
        calibrated_automatically=ctx.calibration.method == "automatic",
        frame_interval_s=1 / (timing.measured_frame_rate or DEFAULT_FRAME_RATE),
        suggested_frame=incident.candidate is not None and incident.candidate.offset_frames == 0, speeds=speeds)


# --- the user's corrections -------------------------------------------------------


def _in_effect(ctx: selection_api.Context, direction: AttackDirection | None) -> tuple[OffsideChoices, list[str]]:
    """The corrections of the calculation that hold for this attack and
    calibration, and what is said of the others."""
    r, warnings = ctx.record, []
    second = r.second_last if r.second_last is not None and r.second_last.direction == direction else None
    parts = [p for p in r.parts if p.direction == direction]
    boundary = r.boundary if r.boundary is not None and r.boundary.direction == direction else None
    if direction is not None and (second is not r.second_last or len(parts) < len(r.parts) or boundary is not r.boundary):
        warnings.append("Corrections you made for an attack on the other goal are not used.")
    if boundary is not None and boundary.calibration_updated_at != ctx.calibration.updated_at:
        boundary = None
        warnings.append("The boundary you placed was for an earlier calibration of this frame and is not used: place "
                        "it again.")
    return OffsideChoices(second_last=second.key if second is not None else None, bodies=r.bodies,
                          counted={c.key: c.counts for c in r.counted},
                          parts=[PartChoice(key=p.key, part=p.part, image=p.image) for p in parts],
                          boundary_x_m=boundary.x_m if boundary is not None else None), warnings


def _on_a_preview(store: IncidentStore, incident_id: str, approach: Approach | None) -> bool:
    """Whether the bodies measured on are only there to look at (``BodyRecord.preview``)."""
    if approach != PREVIEW_APPROACH:
        return False
    try:
        return store.get_bodies(incident_id, approach).preview
    except (IncidentNotFoundError, ValueError):
        return False


def _estimate(store: IncidentStore, incident: IncidentRecord, ctx: selection_api.Context, scene: WorldScene,
              selection: OffsideSelection, choices: OffsideChoices, other_frame: float) -> OffsideEstimate:
    loaded = _meshes(store, ctx.incident_id, scene.approach) if scene.approach is not None else None
    meshes = loaded[0].vertices if loaded is not None else None
    moment = ContactMoment(frame_index=incident.timing.frame_index, time_s=incident.timing.time_s)
    corrections = OffsideCorrections(
        second_last=choices.second_last, counted=choices.counted, parts={p.key: MeasuredPart(p.part, p.image) for p in choices.parts},
        boundary_x_m=choices.boundary_x_m, camera=ctx.projector.camera)
    inputs = offside_inputs(selection, scene, moment, meshes, corrections)
    errors = _errors(store, incident, ctx, selection, other_frame)
    result = offside_result(inputs, selection, scene, meshes, errors, corrections)
    if result is not None:
        unfound = [Unfound(m.id, m.pitch_m, m.team) for m in selection_api.missing_of(ctx)]
        result = with_doubts(inputs, result, selection, scene, meshes, errors, corrections, unfound,
                             preview=_on_a_preview(store, ctx.incident_id, scene.approach))
    return OffsideEstimate(inputs=inputs, result=result)


def _applied(ctx: selection_api.Context, selection: OffsideSelection, choices: OffsideChoices,
             requested: SceneApproach, out_of_view: int | None) -> list[AppliedCorrection]:
    """What the user set that differs from the system's, in words.
    ``out_of_view``: how many opponents the system takes to be."""
    out: list[AppliedCorrection] = []

    def add(kind, text, key=None):
        out.append(AppliedCorrection(kind=kind, key=key, text=text))

    attack = selection.attack
    if attack.team_source == "corrected" and attack.team != attack.automatic_team and attack.automatic_team is not None:
        add("attack_team", f"{TEAM_LABELS[attack.team]} attacks (system: {TEAM_LABELS[attack.automatic_team]}).")
    if (attack.direction_source == "corrected" and attack.direction != attack.automatic_direction
            and attack.automatic_direction is not None):
        add("attack_direction", f"The {attack.direction} goal is attacked (system: the {attack.automatic_direction}).")
    if selection.opponents_out_of_view not in (None, out_of_view):
        add("opponents_out_of_view", f"Opponents out of view, nearer the goal: {selection.opponents_out_of_view}.")
    ball = selection.ball
    own = selection.automatic_ball
    # Confirmed where it was found, nothing is corrected.
    if ball is not None and ball.source == "corrected" and not (
            own is not None and (tuple(ball.image), ball.height_m) == (tuple(own.image), own.height_m)):
        add("ball", f"The ball is where you put it, {ball.height_m:.2f} m up"
                    + ("." if selection.automatic_ball is not None else " (the system found none)."), "ball")
    for m in selection.members:
        if m.source == "corrected" and m.role != m.automatic_role:
            add("role", f"{m.key}: {m.role or 'no role'} (system: {m.automatic_role or 'no role'}).", m.key)
    for p in selection.people:
        if p.origin == "manual":
            add("added_person", f"{p.key} was added by you.", p.key)
        elif p.placement_source == "corrected":
            add("placement", f"{p.key} stands where you clicked.", p.key)
    if choices.second_last is not None:
        add("second_last", f"{choices.second_last} is the second-last opponent.", choices.second_last)
    for key, counts in choices.counted.items():
        add("counted", f"{key} {'counts' if counts else 'does not count'} for the line.", key)
    if choices.bodies is not None and requested == "auto":
        add("bodies", "People are measured where they stand, without bodies." if choices.bodies == "none"
            else f"People are measured on the {choices.bodies} bodies.")
    for p in choices.parts:
        add("body_part", f"{p.key} is measured at the {p.part}{', where you marked it' if p.image is not None else ''}.",
            p.key)
    if choices.boundary_x_m is not None:
        add("boundary", f"The boundary is at x {choices.boundary_x_m:.2f} m.")
    return out


#: The parts of the record that change who and what is in the scene, and where.
_SCENE_FIELDS = ("attack_team", "attack_direction", "opponents_out_of_view", "ball", "roles", "placements", "people")


def _automatic(store: IncidentStore, incident: IncidentRecord, ctx: selection_api.Context, placed: WorldScene,
               used: OffsideSelection, requested: SceneApproach, align: AlignMode, other_frame: float) -> OffsideEstimate:
    """The estimate without the user's corrections (``placed``, ``used``:
    the scene and the selection with them)."""
    record = SelectionRecord(incident_id=ctx.incident_id, updated_at=ctx.record.updated_at)
    approach = choose_approach(store, ctx.incident_id, replace(ctx, record=record), requested)
    if approach == placed.approach and all(getattr(ctx.record, f) == getattr(record, f) for f in _SCENE_FIELDS):
        # Only the calculation was corrected: the scene is the system's own.
        return _estimate(store, incident, ctx, placed, used, OffsideChoices(), other_frame)
    own = replace(ctx, record=record, stored=False, lost=0)
    attack, notes = selection_api._status(own).selection.attack, []
    if attack.team is None and used.attack.team is not None:
        record.attack_team = used.attack.team
        notes.append("The system could not tell the attacking team: yours is used.")
    if attack.direction is None and used.attack.direction is not None:
        record.attack_direction = used.attack.direction
        notes.append("The system could not tell the direction of the attack: yours is used.")
    scene, sel, _ = place(store, ctx.incident_id, own, approach, align)
    return _estimate(store, incident, own, scene, sel.selection, OffsideChoices(), other_frame).model_copy(update={"notes": notes})


# --- the estimate --------------------------------------------------------------------


def report(store: IncidentStore, incident: IncidentRecord, ctx: selection_api.Context, scene: WorldScene,
           selection: OffsideSelection, requested: SceneApproach, align: AlignMode, other_frame: float = 0.0) -> OffsideStatus:
    """The offside estimate over a world scene that is already built
    (``world.place``, with the bodies ``choose_approach`` gives).
    ``other_frame``: ``answers.other_frame``."""
    choices, warnings = _in_effect(ctx, selection.attack.direction)
    current: list[Approach] = current_approaches(store, ctx.incident_id, ctx)
    if choices.bodies not in (None, "none", *current):
        warnings.append(f"The {choices.bodies} bodies you chose to measure on are missing or out of date: others are "
                        "used. Reconstruct them again, or go back to automatic.")
        choices = choices.model_copy(update={"bodies": None})
    estimate = _estimate(store, incident, ctx, scene, selection, choices, other_frame)
    hidden = estimate.inputs.hidden
    corrections = _applied(ctx, selection, choices, requested, hidden.automatic_count if hidden is not None else None)
    inputs = estimate.inputs.model_copy(update={"warnings": [*warnings, *estimate.inputs.warnings]})
    return OffsideStatus(
        state="ready", inputs=inputs, result=estimate.result, corrections=corrections, choices=choices,
        automatic=_automatic(store, incident, ctx, scene, selection, requested, align, other_frame) if corrections else None,
        available_bodies=current)


def build(store: IncidentStore, incident_id: str, requested: SceneApproach = "auto",
          align: AlignMode = "image", other_frame: float = 0.0) -> OffsideStatus:
    ctx = selection_api._context(store, incident_id)
    if isinstance(ctx, str):
        return OffsideStatus(state="unavailable", reason=ctx)
    scene, sel, _ = place(store, incident_id, ctx, choose_approach(store, incident_id, ctx, requested), align)
    return report(store, store.get(incident_id), ctx, scene, sel.selection, requested, align, other_frame)


@router.get("/api/incidents/{incident_id}/offside")
def get_offside(incident_id: str, request: Request, approach: SceneApproach = "auto",
                align: AlignMode = "image") -> OffsideStatus:
    return answers.analysis(request.app, incident_id, approach, align,
                            lambda other: build(request.app.state.incident_store, incident_id, approach, align, other))


# --- correcting it --------------------------------------------------------------------


def _conflict(message: str) -> HTTPException:
    return HTTPException(status.HTTP_409_CONFLICT, message)


def _open(request: Request, incident_id: str):
    """The incident's context, its selection and its attack."""
    store = request.app.state.incident_store
    ctx = selection_api._ready(store, incident_id)
    selection = selection_api._status(ctx).selection
    attack = resolve_attack(selection)
    if attack is None:
        raise _conflict("Choose the attacking team and direction first.")
    return store, ctx, selection, attack[1]


def _scene_person(ctx: selection_api.Context, selection: OffsideSelection, key: str):
    """Someone in the scene, and the box their correction is kept with."""
    found = selection_api._person(ctx, key)
    person = next((p for p in selection.people if p.key == key), None)
    if person is None:
        raise _conflict(f"{key} is not on the pitch in this scene.")
    return person, found.box if isinstance(found, Detection) else None


@router.put("/api/incidents/{incident_id}/offside/second-last")
def set_second_last(incident_id: str, change: SecondLastChange, request: Request) -> SelectionStatus:
    store, ctx, selection, frame = _open(request, incident_id)
    person, box = _scene_person(ctx, selection, change.key)
    if why_opponent(person, selection, frame) is None:
        raise _conflict(f"{change.key} is not an opponent of the attacking team: set their team, or make them a "
                        "defender, first.")
    if not {c.key: c.counts for c in ctx.record.counted}.get(change.key, True):
        raise _conflict(f"You said that {change.key} does not count for the line.")
    return selection_api._save(store, ctx, second_last=SecondLastCorrection(key=change.key, box=box,
                                                                            direction=frame.direction))


@router.delete("/api/incidents/{incident_id}/offside/second-last")
def reset_second_last(incident_id: str, request: Request) -> SelectionStatus:
    store = request.app.state.incident_store
    return selection_api._save(store, selection_api._ready(store, incident_id), second_last=None)


@router.put("/api/incidents/{incident_id}/offside/opponents/{key}")
def set_counts(incident_id: str, key: str, change: CountsChange, request: Request) -> SelectionStatus:
    store, ctx, selection, frame = _open(request, incident_id)
    person, box = _scene_person(ctx, selection, key)
    if why_opponent(person, selection, frame) is None:
        raise _conflict(f"{key} is not an opponent of the attacking team: set their team first.")
    # Someone who does not count cannot be the one the user named.
    second = ctx.record.second_last
    return selection_api._save(
        store, ctx, second_last=None if second is not None and second.key == key and not change.counts else second,
        counted=[*(c for c in ctx.record.counted if c.key != key),
                 CountedCorrection(key=key, box=box, counts=change.counts)])


@router.delete("/api/incidents/{incident_id}/offside/opponents/{key}")
def reset_counts(incident_id: str, key: str, request: Request) -> SelectionStatus:
    store = request.app.state.incident_store
    ctx = selection_api._ready(store, incident_id)
    return selection_api._save(store, ctx, counted=[c for c in ctx.record.counted if c.key != key])


@router.put("/api/incidents/{incident_id}/offside/bodies")
def set_bodies(incident_id: str, change: BodiesChange, request: Request) -> SelectionStatus:
    store = request.app.state.incident_store
    ctx = selection_api._ready(store, incident_id)
    if change.bodies != "none" and change.bodies not in current_approaches(store, incident_id, ctx):
        raise _conflict(f"There are no current {change.bodies} bodies: reconstruct them first (3D bodies).")
    return selection_api._save(store, ctx, bodies=change.bodies)


@router.delete("/api/incidents/{incident_id}/offside/bodies")
def reset_bodies(incident_id: str, request: Request) -> SelectionStatus:
    store = request.app.state.incident_store
    return selection_api._save(store, selection_api._ready(store, incident_id), bodies=None)


@router.put("/api/incidents/{incident_id}/offside/parts/{key}")
def set_part(incident_id: str, key: str, change: PartChange, request: Request) -> SelectionStatus:
    store, ctx, selection, frame = _open(request, incident_id)
    person, box = _scene_person(ctx, selection, key)
    if change.image is not None:
        u, v = change.image
        if not (0 <= u <= ctx.width and 0 <= v <= ctx.height):
            raise HTTPException(status.HTTP_422_UNPROCESSABLE_CONTENT, "That point is outside the frame.")
        camera = ctx.projector.camera
        if camera is None:
            raise _conflict("The calibration has no full camera: a point above the pitch cannot be placed.")
        x, z = person.pitch_m
        point = marked_point(camera, change.image, (x, 0.0, z))
        if point is None or not on_the_body(point, person.pitch_m):
            raise HTTPException(status.HTTP_422_UNPROCESSABLE_CONTENT, f"That point is too far from {key} to be on "
                                                                       "their body.")
    parts = [c for c in ctx.record.parts if c.key != key]
    return selection_api._save(store, ctx, parts=[*parts, PartCorrection(key=key, box=box, part=change.part,
                                                                         image=change.image, direction=frame.direction)])


@router.delete("/api/incidents/{incident_id}/offside/parts/{key}")
def reset_part(incident_id: str, key: str, request: Request) -> SelectionStatus:
    store = request.app.state.incident_store
    ctx = selection_api._ready(store, incident_id)
    return selection_api._save(store, ctx, parts=[c for c in ctx.record.parts if c.key != key])


@router.put("/api/incidents/{incident_id}/offside/boundary")
def set_boundary(incident_id: str, change: BoundaryChange, request: Request) -> SelectionStatus:
    store, ctx, _, frame = _open(request, incident_id)
    x = change.x_m
    if change.image is not None:
        selection_api._in_frame(ctx, change.image)
        x = selection_api._pitch(ctx.projector, change.image)[0]
    if not 0 <= x <= frame.length_m:
        raise HTTPException(status.HTTP_422_UNPROCESSABLE_CONTENT, "The boundary must be on the pitch.")
    return selection_api._save(store, ctx, boundary=BoundaryCorrection(
        x_m=round(x, 4), direction=frame.direction, calibration_updated_at=ctx.calibration.updated_at))


@router.delete("/api/incidents/{incident_id}/offside/boundary")
def reset_boundary(incident_id: str, request: Request) -> SelectionStatus:
    store = request.app.state.incident_store
    return selection_api._save(store, selection_api._ready(store, incident_id), boundary=None)

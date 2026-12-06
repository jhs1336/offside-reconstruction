"""Offside selection routes: who and what of the incident frame the offside
workflow uses, suggested by the system and corrected by the user.

``GET /api/incidents/{id}/selection`` puts the incident frame's people and
ball on the pitch and returns the selection in effect
(``backend.vision.selection``): every person (a detection, or one added by
hand) with their team and pitch position, the ball, the attacking team and
direction, and each person's role (passer, attacker, potentially relevant
defender, or none), each one the system's or the user's. It needs the
saved detections and calibration; the people stand where their feet are
(``ground_positions.json``, when it is of these detections and this
calibration), else at the bottom of their boxes; teams come from the
incident frame's team classification (``teams.json``), when it is of
these detections.

Corrections (stored in ``selection.json``; each route returns the new
``SelectionStatus``):

- ``PUT``/``DELETE .../selection/attack/team`` and ``.../attack/direction``;
- ``PUT``/``DELETE .../selection/members/{key}/role`` (``{"role":
  "attacker"}``, ``"defender"``, ``"passer"`` or ``null`` for none; one
  passer at a time);
- ``PUT``/``DELETE .../selection/members/{key}/placement``: where the
  person stands, clicked in the image (``{"image": [u, v]}``);
- ``PUT``/``DELETE .../selection/ball``: the ball's centre in the image
  and its height above the pitch (``{"image": [u, v], "height_m": 0.11}``);
- ``POST .../selection/people`` adds a person the detector missed where
  the user clicked their feet; ``PUT .../people/{key}/team`` and
  ``DELETE .../people/{key}``;
- ``DELETE .../selection`` drops every correction.

A person's team is corrected through the teams routes
(``PUT .../teams/members/{detection_id}``), which the selection follows.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from fastapi import APIRouter, HTTPException, Request, status

from backend.vision.detection import Detection
from backend.vision.detection.masks import iou, match_greedy
from backend.vision.ground_positions import GroundProjector
from backend.vision.selection import (
    BALL_RADIUS_M,
    ELIGIBLE_CLASSES,
    Corrections,
    SceneBall,
    SceneCamera,
    ScenePerson,
    compose,
)

from .calibration_models import CalibrationRecord
from .detection_models import DetectionRecord
from .ground_position_models import FrameGroundRecord
from .ground_positions import projector_of
from .incident_store import IncidentNotFoundError, IncidentStore, now_utc
from .selection_models import (
    AddedPerson,
    AttackDirectionChange,
    AttackTeamChange,
    BallChange,
    BallCorrection,
    PersonInput,
    PersonTeamChange,
    PlacementChange,
    PlacementCorrection,
    RoleChange,
    RoleCorrection,
    SelectionInputs,
    SelectionRecord,
    SelectionStatus,
)
from .team_models import FrameTeamRecord

router = APIRouter(tags=["selection"])

#: People put in the scene. Referees stand on the pitch, so they are shown,
#: but take no offside role; other people (staff, spectators) are left out.
SCENE_CLASSES = ELIGIBLE_CLASSES | {"referee"}
#: The display threshold of a class with no measured one (as the app's).
DEFAULT_THRESHOLD = 0.5
CARRY_OVER_IOU = 0.5
MANUAL_PREFIX = "man_"


def _store(request: Request) -> IncidentStore:
    return request.app.state.incident_store


def _get(read, incident_id: str):
    try:
        return read(incident_id)
    except (IncidentNotFoundError, ValueError):
        return None


def is_shown(d: Detection, thresholds: dict | None) -> bool:
    """Shown in the app at the measured thresholds, or set by the user."""
    return d.source == "corrected" or d.confidence >= (thresholds or {}).get(d.class_name, DEFAULT_THRESHOLD)


def _teams_current(teams: FrameTeamRecord | None, detections: DetectionRecord) -> bool:
    return (teams is not None and teams.detections_created_at == detections.created_at
            and teams.detections_corrected_at == detections.corrected_at
            and teams.pixel_sha256 == detections.frame.pixel_sha256)


def _ground_usable(ground: FrameGroundRecord | None, detections: DetectionRecord,
                   calibration: CalibrationRecord) -> bool:
    """Of these detections (a role corrected since moves nobody) and this
    calibration."""
    return (ground is not None and ground.detections_created_at == detections.created_at
            and ground.pixel_sha256 == detections.frame.pixel_sha256
            and ground.calibration_updated_at == calibration.updated_at)


def _camera(calibration: CalibrationRecord) -> SceneCamera | None:
    camera = calibration.camera
    if camera is None or camera.status != "ok" or camera.intrinsics is None or camera.pose is None:
        return None
    r = camera.pose.rotation_world_to_camera
    return SceneCamera(position_m=tuple(camera.pose.position_m), rotation_world_to_camera=tuple(tuple(row) for row in r),
                       focal_px=camera.intrinsics.focal_px, image_width=camera.image_width,
                       image_height=camera.image_height)


def _pitch(projector: GroundProjector, image, height_m: float = 0.0) -> tuple[float, float] | None:
    x, z = projector.to_pitch(np.array([image], np.float64), height_m)[0]
    return (float(x), float(z)) if math.isfinite(x) and math.isfinite(z) else None


def _carry(boxed: list, detections: list[Detection]) -> tuple[list, int]:
    """The corrections in ``boxed`` (each with ``key`` and ``box``) on the
    detections whose boxes match theirs, and how many matched none."""
    if not boxed:
        return [], 0
    if not detections:
        return [], len(boxed)
    overlap = iou(np.array([c.box.as_list() for c in boxed]), np.array([d.box.as_list() for d in detections]))
    out = [boxed[r].model_copy(update={"key": detections[c].id, "box": detections[c].box})
           for r, c in match_greedy(overlap, CARRY_OVER_IOU)]
    return out, len(boxed) - len(out)


@dataclass
class Context:
    incident_id: str
    detections: DetectionRecord
    calibration: CalibrationRecord
    projector: GroundProjector
    teams: FrameTeamRecord | None
    ground: FrameGroundRecord | None
    #: The stored corrections, keyed by the current detections.
    record: SelectionRecord
    #: Whether anything was stored.
    stored: bool
    lost: int
    people: list[Detection]
    balls: list[Detection]

    @property
    def width(self) -> int:
        return self.calibration.frame.width

    @property
    def height(self) -> int:
        return self.calibration.frame.height


def _context(store: IncidentStore, incident_id: str) -> Context | str:
    """Everything the selection is made from, or why it cannot be made."""
    try:
        store.get(incident_id)
    except IncidentNotFoundError:
        raise HTTPException(status.HTTP_404_NOT_FOUND, "Unknown incident id.") from None
    detections = _get(store.get_detections, incident_id)
    if detections is None:
        return "Detect the people in the incident frame first."
    calibration = _get(store.get_calibration, incident_id)
    if calibration is None:
        return "Calibrate the incident frame first: the people are put on the pitch through it."
    thresholds = detections.result.detector.thresholds
    shown = [d for d in detections.result.detections if is_shown(d, thresholds)]
    people = [d for d in shown if d.class_name in SCENE_CLASSES]
    balls = sorted((d for d in shown if d.class_name == "ball"), key=lambda d: -d.confidence)
    stored = _get(store.get_selection, incident_id)
    record = stored or SelectionRecord(incident_id=incident_id, updated_at=now_utc())
    roles, lost_roles = _carry([c for c in record.roles if c.box is not None], people)
    added = {p.key for p in record.people}
    roles += [c for c in record.roles if c.box is None and c.key in added]
    placements, lost_placements = _carry(list(record.placements), people)
    record = record.model_copy(update={"roles": roles, "placements": placements})
    teams = _get(store.get_frame_teams, incident_id)
    ground = _get(store.get_ground_positions, incident_id)
    return Context(incident_id=incident_id, detections=detections, calibration=calibration,
                   projector=projector_of(calibration), teams=teams if _teams_current(teams, detections) else None,
                   ground=ground if _ground_usable(ground, detections, calibration) else None, record=record,
                   stored=stored is not None, lost=lost_roles + lost_placements, people=people, balls=balls)


def _ready(store: IncidentStore, incident_id: str) -> Context:
    ctx = _context(store, incident_id)
    if isinstance(ctx, str):
        raise HTTPException(status.HTTP_409_CONFLICT, ctx)
    return ctx


def _scene_people(ctx: Context) -> tuple[list[ScenePerson], list[str]]:
    warnings: list[str] = []
    positions = {p.id: p for p in ctx.ground.result.positions} if ctx.ground is not None else {}
    members = {m.key: m for m in ctx.teams.result.members} if ctx.teams is not None else {}
    placed = {c.key: c for c in ctx.record.placements}
    out: list[ScenePerson] = []
    for d in ctx.people:
        g = positions.get(d.id)
        if g is not None:
            image, pitch, method, sigma = g.image, g.pitch_m, g.method, g.uncertainty_m
        else:
            image, method, sigma = d.box.bottom_centre, "box", None
            pitch = _pitch(ctx.projector, image)
        auto_pitch, source = None, "automatic"
        if d.id in placed:
            auto_pitch, image, source, method, sigma = pitch, placed[d.id].image, "corrected", "clicked", None
            pitch = _pitch(ctx.projector, image)
        if pitch is None:
            warnings.append(f"{d.id} could not be put on the pitch (above the horizon); it is left out.")
            continue
        m = members.get(d.id)
        out.append(ScenePerson(
            key=d.id, origin="detection", class_name=d.class_name, score=d.confidence, box=d.box,
            team=m.team if m else None, team_source=m.source if m else "automatic",
            automatic_team=m.automatic_team if m else None, team_uncertain=bool(m and m.uncertain),
            image=tuple(image), pitch_m=pitch, method=method, placement_source=source,
            automatic_pitch_m=auto_pitch, uncertainty_m=sigma))
    for a in ctx.record.people:
        pitch = _pitch(ctx.projector, a.image)
        if pitch is None:
            warnings.append(f"{a.key} could not be put on the pitch; it is left out.")
            continue
        out.append(ScenePerson(key=a.key, origin="manual", class_name="player", team=a.team, team_source="corrected",
                               automatic_team=None, image=a.image, pitch_m=pitch, method="clicked",
                               placement_source="corrected"))
    return out, warnings


def _ball(ctx: Context, image, height_m: float, **fields) -> SceneBall | None:
    """The ball's centre seen at ``image``, ``height_m`` above the pitch."""
    world = ctx.projector.to_world(np.array([image], np.float64), height_m)[0]
    if not np.isfinite(world).all():
        return None
    x, y, z = (float(v) for v in world)
    return SceneBall(image=tuple(image), height_m=height_m, pitch_m=(x, z), world_m=(x, y, z), **fields)


def _automatic_ball(ctx: Context) -> SceneBall | None:
    if not ctx.balls:
        return None
    d = ctx.balls[0]
    centre = ((d.box.x_min + d.box.x_max) / 2, (d.box.y_min + d.box.y_max) / 2)
    return _ball(ctx, centre, BALL_RADIUS_M, origin="detection", detection_id=d.id, score=d.confidence)


def _status(ctx: Context) -> SelectionStatus:
    people, warnings = _scene_people(ctx)
    if ctx.teams is None:
        warnings.append("No teams of these detections yet: classify the teams (Player detection) to get suggestions.")
    if ctx.ground is None:
        warnings.append("The people stand at the bottoms of their boxes; find where they stand from their feet "
                        "(ground positions) for better positions.")
    automatic = _automatic_ball(ctx)
    ball = automatic
    if ctx.record.ball is not None:
        ball = _ball(ctx, ctx.record.ball.image, ctx.record.ball.height_m, origin="clicked", source="corrected")
        if ball is None:
            warnings.append("The ball you put could not be put on the pitch.")
    corrections = Corrections(team=ctx.record.attack_team, direction=ctx.record.attack_direction,
                              roles={c.key: c.role for c in ctx.record.roles})
    selection = compose(people, ctx.calibration.dimensions, ball=ball,
                        automatic_ball=automatic if ctx.record.ball is not None else None,
                        camera=_camera(ctx.calibration), kits=ctx.teams.result.teams if ctx.teams else (),
                        corrections=corrections, warnings=warnings)
    inputs = SelectionInputs(
        detections_created_at=ctx.detections.created_at, detections_corrected_at=ctx.detections.corrected_at,
        teams_created_at=ctx.teams.created_at if ctx.teams else None,
        calibration_updated_at=ctx.calibration.updated_at,
        placement="ground_positions" if ctx.ground is not None else "boxes",
        ground_positions_created_at=ctx.ground.created_at if ctx.ground else None)
    return SelectionStatus(state="ready", inputs=inputs, corrected_at=ctx.record.updated_at if ctx.stored else None,
                           lost=ctx.lost, selection=selection)


def _save(store: IncidentStore, ctx: Context, **update) -> SelectionStatus:
    record = ctx.record.model_copy(update={**update, "updated_at": now_utc()})
    SelectionRecord.model_validate(record.model_dump())
    store.save_selection(record)
    ctx.record, ctx.stored, ctx.lost = record, True, 0
    return _status(ctx)


def _in_frame(ctx: Context, image) -> None:
    u, v = image
    if not (0 <= u <= ctx.width and 0 <= v <= ctx.height):
        raise HTTPException(status.HTTP_422_UNPROCESSABLE_CONTENT, "That point is outside the frame.")
    if _pitch(ctx.projector, image) is None:
        raise HTTPException(status.HTTP_422_UNPROCESSABLE_CONTENT, "That point is above the horizon.")


def _person(ctx: Context, key: str) -> Detection | AddedPerson:
    found = next((d for d in ctx.people if d.id == key), None) or next(
        (p for p in ctx.record.people if p.key == key), None)
    if found is None:
        raise HTTPException(status.HTTP_404_NOT_FOUND, f"No person {key} in the selection.")
    return found


# --- routes ------------------------------------------------------------------


@router.get("/api/incidents/{incident_id}/selection")
def get_selection(incident_id: str, request: Request) -> SelectionStatus:
    ctx = _context(_store(request), incident_id)
    if isinstance(ctx, str):
        return SelectionStatus(state="unavailable", reason=ctx)
    return _status(ctx)


@router.delete("/api/incidents/{incident_id}/selection")
def reset_selection(incident_id: str, request: Request) -> SelectionStatus:
    """Drop every correction: back to the system's selection."""
    store = _store(request)
    ctx = _ready(store, incident_id)
    store.delete_selection(incident_id)
    ctx.record = SelectionRecord(incident_id=incident_id, updated_at=now_utc())
    ctx.stored, ctx.lost = False, 0
    return _status(ctx)


@router.put("/api/incidents/{incident_id}/selection/attack/team")
def set_attack_team(incident_id: str, change: AttackTeamChange, request: Request) -> SelectionStatus:
    store = _store(request)
    return _save(store, _ready(store, incident_id), attack_team=change.team)


@router.delete("/api/incidents/{incident_id}/selection/attack/team")
def reset_attack_team(incident_id: str, request: Request) -> SelectionStatus:
    store = _store(request)
    return _save(store, _ready(store, incident_id), attack_team=None)


@router.put("/api/incidents/{incident_id}/selection/attack/direction")
def set_attack_direction(incident_id: str, change: AttackDirectionChange, request: Request) -> SelectionStatus:
    store = _store(request)
    return _save(store, _ready(store, incident_id), attack_direction=change.direction)


@router.delete("/api/incidents/{incident_id}/selection/attack/direction")
def reset_attack_direction(incident_id: str, request: Request) -> SelectionStatus:
    store = _store(request)
    return _save(store, _ready(store, incident_id), attack_direction=None)


def _with_role(ctx: Context, key: str, role) -> list[RoleCorrection]:
    person = _person(ctx, key)
    if isinstance(person, Detection) and role is not None and person.class_name not in ELIGIBLE_CLASSES:
        raise HTTPException(status.HTTP_409_CONFLICT,
                            f"{key} is a {person.class_name.replace('_', ' ')}; make them a player first "
                            "(Player detection).")
    # One passer: a new one replaces the user's earlier choice.
    roles = [c for c in ctx.record.roles if c.key != key and not (role == "passer" and c.role == "passer")]
    box = person.box if isinstance(person, Detection) else None
    return roles + [RoleCorrection(key=key, box=box, role=role)]


@router.put("/api/incidents/{incident_id}/selection/members/{key}/role")
def set_role(incident_id: str, key: str, change: RoleChange, request: Request) -> SelectionStatus:
    store = _store(request)
    ctx = _ready(store, incident_id)
    return _save(store, ctx, roles=_with_role(ctx, key, change.role))


@router.delete("/api/incidents/{incident_id}/selection/members/{key}/role")
def reset_role(incident_id: str, key: str, request: Request) -> SelectionStatus:
    """Back to the system's role."""
    store = _store(request)
    ctx = _ready(store, incident_id)
    _person(ctx, key)
    return _save(store, ctx, roles=[c for c in ctx.record.roles if c.key != key])


@router.put("/api/incidents/{incident_id}/selection/members/{key}/placement")
def set_placement(incident_id: str, key: str, change: PlacementChange, request: Request) -> SelectionStatus:
    """Put a person where the user clicked they stand."""
    store = _store(request)
    ctx = _ready(store, incident_id)
    person = _person(ctx, key)
    _in_frame(ctx, change.image)
    if isinstance(person, AddedPerson):
        people = [p.model_copy(update={"image": change.image}) if p.key == key else p for p in ctx.record.people]
        return _save(store, ctx, people=people)
    placements = [c for c in ctx.record.placements if c.key != key]
    placements.append(PlacementCorrection(key=key, box=person.box, image=change.image))
    return _save(store, ctx, placements=placements)


@router.delete("/api/incidents/{incident_id}/selection/members/{key}/placement")
def reset_placement(incident_id: str, key: str, request: Request) -> SelectionStatus:
    """Back to where the system put a detected person."""
    store = _store(request)
    ctx = _ready(store, incident_id)
    if isinstance(_person(ctx, key), AddedPerson):
        raise HTTPException(status.HTTP_409_CONFLICT, f"{key} was added by hand; move or remove them instead.")
    return _save(store, ctx, placements=[c for c in ctx.record.placements if c.key != key])


@router.put("/api/incidents/{incident_id}/selection/ball")
def set_ball(incident_id: str, change: BallChange, request: Request) -> SelectionStatus:
    store = _store(request)
    ctx = _ready(store, incident_id)
    current = ctx.record.ball
    if current is None:
        automatic = _automatic_ball(ctx)
        current = BallCorrection(image=automatic.image, height_m=automatic.height_m) if automatic else None
    image = change.image if change.image is not None else (current.image if current else None)
    if image is None:
        raise HTTPException(status.HTTP_409_CONFLICT, "No ball was found; click where the ball is first.")
    height = change.height_m if change.height_m is not None else (current.height_m if current else BALL_RADIUS_M)
    u, v = image
    if not (0 <= u <= ctx.width and 0 <= v <= ctx.height):
        raise HTTPException(status.HTTP_422_UNPROCESSABLE_CONTENT, "That point is outside the frame.")
    if _pitch(ctx.projector, image, height) is None:
        raise HTTPException(status.HTTP_422_UNPROCESSABLE_CONTENT,
                            "The ball cannot be there at that height: its ray does not reach that height in front "
                            "of the camera.")
    return _save(store, ctx, ball=BallCorrection(image=image, height_m=height))


@router.delete("/api/incidents/{incident_id}/selection/ball")
def reset_ball(incident_id: str, request: Request) -> SelectionStatus:
    store = _store(request)
    return _save(store, _ready(store, incident_id), ball=None)


@router.post("/api/incidents/{incident_id}/selection/people")
def add_person(incident_id: str, person: PersonInput, request: Request) -> SelectionStatus:
    """A person the detector missed, standing where the user clicked."""
    store = _store(request)
    ctx = _ready(store, incident_id)
    _in_frame(ctx, person.image)
    used = {int(p.key[len(MANUAL_PREFIX):]) for p in ctx.record.people if p.key[len(MANUAL_PREFIX):].isdigit()}
    key = f"{MANUAL_PREFIX}{(max(used) + 1) if used else 0:03d}"
    added = AddedPerson(key=key, image=person.image, team=person.team, created_at=now_utc())
    ctx.record = ctx.record.model_copy(update={"people": [*ctx.record.people, added]})
    roles = _with_role(ctx, key, person.role) if person.role is not None else ctx.record.roles
    return _save(store, ctx, people=ctx.record.people, roles=roles)


@router.put("/api/incidents/{incident_id}/selection/people/{key}/team")
def set_person_team(incident_id: str, key: str, change: PersonTeamChange, request: Request) -> SelectionStatus:
    store = _store(request)
    ctx = _ready(store, incident_id)
    if not any(p.key == key for p in ctx.record.people):
        raise HTTPException(status.HTTP_404_NOT_FOUND, f"No person {key} added by hand.")
    people = [p.model_copy(update={"team": change.team}) if p.key == key else p for p in ctx.record.people]
    return _save(store, ctx, people=people)


@router.delete("/api/incidents/{incident_id}/selection/people/{key}")
def remove_person(incident_id: str, key: str, request: Request) -> SelectionStatus:
    store = _store(request)
    ctx = _ready(store, incident_id)
    if not any(p.key == key for p in ctx.record.people):
        raise HTTPException(status.HTTP_404_NOT_FOUND, f"No person {key} added by hand.")
    return _save(store, ctx, people=[p for p in ctx.record.people if p.key != key],
                 roles=[c for c in ctx.record.roles if c.key != key])

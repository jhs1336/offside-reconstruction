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
- ``PUT``/``DELETE .../selection/opponents-out-of-view``: how many opponents
  are out of the frame, nearer the goal than anyone in view (``{"count":
  1}``), for the second-last opponent (``backend.vision.offside``);
- ``PUT``/``DELETE .../selection/members/{key}/role`` (``{"role":
  "attacker"}``, ``"defender"``, ``"passer"`` or ``null`` for none; one
  passer at a time);
- ``PUT``/``DELETE .../selection/members/{key}/placement``: where the
  person stands, clicked in the image (``{"image": [u, v]}``);
- ``PUT``/``DELETE .../selection/ball``: the ball's centre in the image,
  and its height above the pitch (``{"image": [u, v], "height_m": 2.1}``)
  or the pitch point under it clicked in the image (``"under_image"``);
  ``DELETE .../selection/ball/height`` goes back to the system's height;
- ``PUT``/``DELETE .../selection/receiver``: whom the pass was for (``{"key":
  "det_004"}``), in place of the system's suggestion (``api.receivers``);
- ``POST .../selection/people`` adds a person the detector missed where
  the user clicked their feet; ``PUT .../people/{key}/team`` and
  ``DELETE .../people/{key}``;
- ``POST .../selection/missing/{id}`` adds someone the frames around show and
  this one does not (``api.missing``), and ``DELETE`` on it says that nobody is
  there; ``DELETE .../selection/not-there`` asks about those again;
- ``DELETE .../selection`` drops every correction.

The corrections of the offside calculation itself (the second-last
opponent, the bodies and body parts measured, the boundary) are stored with
these; their routes are in ``api.offside``. So is what the user confirmed to be
right as it is (``api.confirmations``).

A person's team is corrected through the teams routes
(``PUT .../teams/members/{detection_id}``), which the selection follows.

When the people have been tracked, a team that is a close call in the incident
frame, or that a sure track contradicts, is the one the person's track has
around it (``backend.vision.teams.along``).

With the tracks around the incident (all of the same shot as the
calibration: their camera within ``CAMERA_AGREEMENT_PX`` of it at the
incident frame), a person their tracked ground positions have in the air
is put under their body from the track, with the height of their feet,
and the ball's height is read from its path through the neighbouring
frames (``backend.vision.world.ball``).
"""

from __future__ import annotations

import math
from collections.abc import Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, field, replace
from typing import Literal

import numpy as np
from fastapi import APIRouter, HTTPException, Request, status

from backend.vision.calibration.camera_tracking.models import camera_at
from backend.vision.detection import Detection
from backend.vision.detection.classes import PERSON_CLASSES
from backend.vision.detection.masks import iou, match_greedy
from backend.vision.ground_positions import GroundProjector
from backend.vision.ground_positions.models import GroundPosition
from backend.vision.selection import (
    ELIGIBLE_CLASSES,
    ConfirmedHow,
    Corrections,
    OffsideSelection,
    ReceiverSuggestion,
    SceneBall,
    SceneCamera,
    ScenePerson,
    compose,
)
from backend.vision.teams import TeamClassification, TrackTeam, numbered_otherwise, settle_teams
from backend.vision.world.ball import BallContact, BallInputs, contact_from, observations_from_track, path_of, reconstruct_ball
from backend.vision.world.ball_path import PathReading
from backend.vision.world.models import BALL_RADIUS_M, BallReconstruction

from .ball_meetings import along_tracks, at_incident
from .ball_tracking_models import BallTrackRecord
from .body_windows import CAMERA_AGREEMENT_PX, MATCH_IOU, camera_disagreement, mapping_disagreement, track_mismatch
from .calibration_models import CalibrationRecord
from .camera_tracking_models import CameraTrackRecord
from .detection_corrections import is_shown
from .detection_models import DetectionRecord
from .ground_position_models import FrameGroundRecord, TrackGroundRecord, TrackPoseRecord
from .ground_positions import projector_of
from .incident_models import CandidateRecord
from .incident_store import (
    BALL_TRACK_NAME,
    CAMERA_TRACK_NAME,
    PLAYER_TRACKS_NAME,
    TRACK_POSES_NAME,
    TRACK_POSITIONS_NAME,
    TRACK_TEAMS_NAME,
    IncidentNotFoundError,
    IncidentStore,
    now_utc,
)
from .missing import added_on_tracks, missing_people, sure_team
from .put_back import suggested
from .selection_models import (
    AddedPerson,
    AttackDirectionChange,
    AttackTeamChange,
    BallChange,
    BallCorrection,
    Confirmation,
    HiddenOpponentsChange,
    MissingChange,
    MissingPerson,
    NotThere,
    PersonInput,
    PersonTeamChange,
    PlacementChange,
    PlacementCorrection,
    ReceiverChange,
    ReceiverCorrection,
    RoleChange,
    RoleCorrection,
    SelectionInputs,
    SelectionRecord,
    SelectionStatus,
)
from .player_tracking_models import PlayerTrackRecord
from .receivers import PlacedPerson, from_the_scan, predict, suggestion
from .team_models import FrameTeamRecord, TrackTeamRecord

router = APIRouter(tags=["selection"])

#: People put in the scene. Referees stand on the pitch, so they are shown,
#: but take no offside role; other people (staff, spectators) are left out.
SCENE_CLASSES = ELIGIBLE_CLASSES | {"referee"}
CARRY_OVER_IOU = 0.5
MANUAL_PREFIX = "man_"
#: The ball track's point at the incident frame within this (px) of the
#: selection's ball (or three of its sigmas) is the same ball.
BALL_MATCH_PX = 20.0
#: A ball the scan saw only faintly is taken when the detector scores it at
#: least this in the incident frame too. On 15 annotated clips the ten like
#: that were all within 30 px of the ball, against 76% of all 25 faint ones
#: (docs/experiments/pass-receiver.md).
FAINT_BALL_SCORE = 0.2
#: How often someone put back was on their own track where that was clear
#: (34 of 39 on GSR, docs/experiments/missed-players.md).
RIGHT_TRACK = 0.87


def _store(request: Request) -> IncidentStore:
    return request.app.state.incident_store


def _get(read, incident_id: str):
    try:
        return read(incident_id)
    except (IncidentNotFoundError, ValueError):
        return None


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
    #: The suggestion the frame was chosen from, if it was.
    candidate: CandidateRecord | None = None
    #: The tracks around the incident, when they are of this shot (``None``:
    #: none, or not usable: ``track_note`` says why).
    camera_track: CameraTrackRecord | None = None
    player_tracks: PlayerTrackRecord | None = None
    track_positions: TrackGroundRecord | None = None
    ball_track: BallTrackRecord | None = None
    #: The people whose team the tracks settle, or put right.
    #: It needs no camera, so not that the tracks are of this shot's pitch.
    settled_teams: dict[str, TrackTeam] = field(default_factory=dict)
    track_teams: TrackTeamRecord | None = None
    #: Those put back from behind someone whose shirt and track do not both say
    #: the team they are in.
    unsure_teams: set[str] = field(default_factory=set)
    #: The tracks' teams whether or not they settled anyone's, and whether they
    #: are numbered the other way round (``None``: it cannot be told).
    teams_along: TeamClassification | None = None
    teams_flipped: bool | None = None
    #: The player tracks, whatever pitch their camera is of, and their
    #: keypoints: whom the pass was for is read in the image.
    tracks: PlayerTrackRecord | None = None
    track_poses: TrackPoseRecord | None = None
    track_note: str | None = None
    #: What ``track_note`` is about (``pipeline`` says what to do about it):
    #: the calibration has no full camera; the track does not reach the
    #: incident frame; the track's camera is not the calibration's there; or
    #: the calibration's camera does not follow its own pitch.
    track_problem: Literal["no_camera", "unreached", "camera_off", "pitch_off"] | None = None
    #: Why tracks that exist are not used (said in the selection's warnings).
    track_warnings: list[str] = field(default_factory=list)

    @property
    def width(self) -> int:
        return self.calibration.frame.width

    @property
    def height(self) -> int:
        return self.calibration.frame.height


def _context(store: IncidentStore, incident_id: str) -> Context | str:
    """Everything the selection is made from, or why it cannot be made."""
    try:
        incident = store.get(incident_id)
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
    parts, lost_parts = _carry([c for c in record.parts if c.box is not None], people)
    parts += [c for c in record.parts if c.box is None and c.key in added]
    second, lost_second = record.second_last, 0
    if second is not None and second.box is not None:
        found, lost_second = _carry([second], people)
        second = found[0] if found else None
    elif second is not None and second.key not in added:
        second = None
    counted, lost_counted = _carry([c for c in record.counted if c.box is not None], people)
    counted += [c for c in record.counted if c.box is None and c.key in added]
    receiver, lost_receiver = record.receiver, 0
    if receiver is not None and receiver.box is not None:
        found, lost_receiver = _carry([receiver], people)
        receiver = found[0] if found else None
    elif receiver is not None and receiver.key not in added:
        receiver = None
    record = record.model_copy(update={"roles": roles, "placements": placements, "parts": parts, "second_last": second,
                                       "counted": counted, "receiver": receiver,
                                       "confirmed": _still_confirmed(record.confirmed, people, added, detections, calibration)})
    teams = _get(store.get_frame_teams, incident_id)
    ground = _get(store.get_ground_positions, incident_id)
    ctx = Context(incident_id=incident_id, detections=detections, calibration=calibration,
                  projector=projector_of(calibration), teams=teams if _teams_current(teams, detections) else None,
                  ground=ground if _ground_usable(ground, detections, calibration) else None, record=record,
                  stored=stored is not None, lost=lost_roles + lost_placements + lost_parts + lost_second + lost_counted
                  + lost_receiver, people=people, balls=balls, candidate=incident.candidate)
    _add_tracks(store, ctx)
    return ctx


_TRACK_RECORDS: dict[tuple, object] = {}


def _still_confirmed(confirmed: list[Confirmation], people: list[Detection], added: set[str], detections: DetectionRecord,
                     calibration: CalibrationRecord) -> list[Confirmation]:
    """Those about what there is now: this pitch, these detections, someone
    who is still there. Of a person, their team is compared where it is known."""
    now = {"pitch": calibration.updated_at, "everyone": detections.created_at}
    persons, _ = _carry([c for c in confirmed if c.what == "person" and c.box is not None], people)
    return [*(c for c in confirmed if c.what != "person" and c.of == now[c.what]), *persons,
            *(c for c in confirmed if c.what == "person" and c.box is None and c.key in added)]


def pitch_confirmed(record: SelectionRecord | None, calibration: CalibrationRecord | None) -> ConfirmedHow | None:
    """How the user confirmed the pitch there is now, if they did."""
    if record is None or calibration is None:
        return None
    return next((c.how for c in record.confirmed if c.what == "pitch" and c.of == calibration.updated_at), None)


#: An automatic pitch with some marking further than this (px at 960 wide) from
#: where the frames around it put it is asked about. Measured on 1,761 frames
#: rated high or medium: this asks about 4% of the pitches that are right, and
#: finds 28% of those that are off, but nearly all of them in one of the two
#: sets (docs/experiments/second-opinion.md). No more than a hint.
PITCH_APART_PX = 10.0


def pitch_apart(store: IncidentStore, incident_id: str, calibration: CalibrationRecord | None) -> float | None:
    """How far the frames around it disagree with an automatic pitch, when it
    is more than they should. Nothing is said of one that rests on them, or on
    the user's marks."""
    automatic = calibration.automatic if calibration is not None else None
    if automatic is None or automatic.hypothesis == "track" or automatic.corrections or automatic.line_corrections:
        return None
    record = _track_record(store, incident_id, CAMERA_TRACK_NAME, store.get_camera_track)
    if record is None or record.calibration_updated_at != calibration.updated_at:
        return None
    apart = record.track.saved_apart_px
    return apart if apart is not None and apart > PITCH_APART_PX else None


def _track_record(store: IncidentStore, incident_id: str, name: str, read):
    """A tracking record, parsed once per version of its file: they are
    megabytes, and the selection is made again on every request."""
    try:
        stat = (store._folder(incident_id) / name).stat()
    except (OSError, IncidentNotFoundError):
        return None
    key = (str(store.root), incident_id, name, stat.st_mtime_ns, stat.st_size)
    if key not in _TRACK_RECORDS:
        if len(_TRACK_RECORDS) > 32:
            _TRACK_RECORDS.clear()
        _TRACK_RECORDS[key] = _get(read, incident_id)
    return _TRACK_RECORDS[key]


def _add_tracks(store: IncidentStore, ctx: Context) -> None:
    """The tracks around the incident, when their camera is the calibration's
    at the incident frame (the same shot, the same pitch coordinates)."""
    frame_index = ctx.calibration.frame.frame_index
    # The ball track's point stands in for a ball the detector missed, with
    # or without a camera track; its path needs the camera track.
    ball = _track_record(store, ctx.incident_id, BALL_TRACK_NAME, store.get_ball_track)
    if ball is not None and ball.incident_frame_index == frame_index:
        ctx.ball_track = ball
    tracks = _track_record(store, ctx.incident_id, PLAYER_TRACKS_NAME, store.get_player_tracks)
    if tracks is not None and tracks.incident_frame_index == frame_index:
        _settle_teams(store, ctx, tracks)
        ctx.tracks = tracks
        ctx.track_poses = _track_record(store, ctx.incident_id, TRACK_POSES_NAME, store.get_track_poses)
    camera = _track_record(store, ctx.incident_id, CAMERA_TRACK_NAME, store.get_camera_track)
    if camera is None or camera.track.status != "ok" or camera.track.position_m is None:
        return
    if ctx.projector.camera is None:
        ctx.track_note = "The calibration has no full camera: the tracks around the incident are not used."
        ctx.track_problem = "no_camera"
        return
    frame = camera.track.frame(frame_index) if frame_index is not None else None
    if frame is None:
        ctx.track_note = "The camera track does not reach the incident frame: the tracks around it are not used."
        ctx.track_problem = "unreached"
        return
    track = camera_at(camera.track, frame)
    gap = camera_disagreement(ctx.projector.camera, track)
    if gap > CAMERA_AGREEMENT_PX:
        mapping_gap = mapping_disagreement(ctx.calibration.homography_pitch_to_image, ctx.calibration.lens_k, track)
        ctx.track_note = track_mismatch(gap, mapping_gap, "the tracks around it are not used (track the camera "
                                                          "again from this calibration).")
        if mapping_gap <= CAMERA_AGREEMENT_PX:
            ctx.track_note += " The tracks around it are not used until then."
        ctx.track_problem = "pitch_off" if mapping_gap <= CAMERA_AGREEMENT_PX else "camera_off"
        ctx.track_warnings.append(ctx.track_note)
        return
    ctx.camera_track = camera
    positions = _track_record(store, ctx.incident_id, TRACK_POSITIONS_NAME, store.get_track_positions)
    if tracks is None:
        return
    if positions is None:
        ctx.track_warnings.append("The player tracks have no ground positions yet, so nobody is known to be in the "
                                  "air: make them (Player tracking, ground positions).")
    elif positions.tracks_created_at != tracks.created_at or positions.camera_track_created_at != camera.created_at:
        ctx.track_warnings.append("The tracked ground positions were made with other player or camera tracks, so "
                                  "nobody is known to be in the air: make them again (Player tracking, ground "
                                  "positions).")
    else:
        ctx.player_tracks, ctx.track_positions = tracks, positions


def _settle_teams(store: IncidentStore, ctx: Context, tracks: PlayerTrackRecord) -> None:
    """The frame's teams, as the tracks see them."""
    if ctx.teams is None:
        return
    record = _track_record(store, ctx.incident_id, TRACK_TEAMS_NAME, store.get_track_teams)
    if record is None or record.tracks_created_at != tracks.created_at:
        return
    result: TeamClassification = record.result
    track_of = {key: track for track, key in _tracks_at(tracks, ctx.people).items()}
    ctx.settled_teams = settle_teams(ctx.teams.result, result, track_of, tracks.incident_frame_index)
    if ctx.settled_teams:
        ctx.track_teams = record
    ctx.teams_along, ctx.teams_flipped = result, numbered_otherwise(ctx.teams.result, result, track_of, tracks.incident_frame_index)
    for d in ctx.people:
        track, member = track_of.get(d.id), ctx.teams.result.member(d.id)
        if d.put_back is None or (member is not None and member.source == "corrected"):
            continue
        # Little is seen of their shirt, and of two in much the same box it is a little less sure which is on
        # which track. One of the two is not enough: both have to say the same team.
        told = sure_team(track, tracks.incident_frame_index, result, ctx.teams_flipped) if track is not None else None
        if told is not None and member is not None and member.team == told:
            continue
        ctx.unsure_teams.add(d.id)
        if (settled := ctx.settled_teams.get(d.id)) is not None:
            ctx.settled_teams[d.id] = replace(settled, sure=False, chance=min(settled.chance or 1.0, RIGHT_TRACK))


def tracks_of_people(ctx: Context) -> dict[int, str]:
    """The track of each detection it can be told for: track ID to detection
    ID. Empty without tracked ground positions."""
    if ctx.player_tracks is None or ctx.track_positions is None:
        return {}
    return _tracks_at(ctx.player_tracks, ctx.people)


def _tracks_at(tracks: PlayerTrackRecord, people: list[Detection]) -> dict[int, str]:
    """Track ID to detection ID, for the tracks whose observation at the
    incident frame has the detection's box."""
    fi = tracks.incident_frame_index
    boxes = {d.id: d.box for d in people}
    track_of = {}
    for o in tracks.result.observations:
        box = boxes.get(o.detection.id)
        if o.frame_index == fi and box is not None:
            overlap = iou(np.array([box.as_list()]), np.array([o.detection.box.as_list()]))[0, 0]
            if overlap >= MATCH_IOU:
                track_of[o.track_id] = o.detection.id
    return track_of


def _tracked_ground(ctx: Context) -> dict[str, GroundPosition]:
    """Each detection's tracked ground position at the incident frame."""
    track_of = tracks_of_people(ctx)
    if not track_of:
        return {}
    fi = ctx.player_tracks.incident_frame_index
    return {track_of[p.track_id]: p.position for p in ctx.track_positions.result.positions
            if p.frame_index == fi and p.track_id in track_of}


def grounds_of(ctx: Context) -> dict[str, GroundPosition]:
    """Where each detection stands by the frame's feet. Of someone put back from
    behind another (``api.put_back``) the frame shows little below the shoulders,
    so where their track has them is taken, when there is one."""
    out = {p.id: p for p in ctx.ground.result.positions} if ctx.ground is not None else {}
    tracked = _tracked_ground(ctx) if any(d.put_back for d in ctx.people) else {}
    return {**out, **{d.id: tracked[d.id] for d in ctx.people if d.put_back and d.id in tracked}}


def _ready(store: IncidentStore, incident_id: str) -> Context:
    ctx = _context(store, incident_id)
    if isinstance(ctx, str):
        raise HTTPException(status.HTTP_409_CONFLICT, ctx)
    return ctx


def maybe_in_the_air(covariance, tracked: GroundPosition) -> tuple[tuple, float]:
    """A ground position's covariance and worst error with the chance that its
    person is off the pitch, and stands nearer than their feet look."""
    p, v = tracked.airborne_probability, np.asarray(tracked.airborne_shift_m, np.float64)
    c = np.asarray(covariance, np.float64) + p * (1 - p) * np.outer(v, v)
    return tuple(tuple(float(x) for x in row) for row in c), float(np.sqrt(np.linalg.eigvalsh(c).max()))


def _scene_people(ctx: Context) -> tuple[list[ScenePerson], list[str]]:
    warnings: list[str] = []
    positions = grounds_of(ctx)
    tracked = _tracked_ground(ctx)
    members = {m.key: m for m in ctx.teams.result.members} if ctx.teams is not None else {}
    placed = {c.key: c for c in ctx.record.placements}
    confirmed = {c.key: c for c in ctx.record.confirmed if c.what == "person"}
    out: list[ScenePerson] = []
    for d in ctx.people:
        g = positions.get(d.id)
        t = tracked.get(d.id)
        airborne = t.airborne if t is not None else None
        lifted = t.airborne_height_m if t is not None and t.airborne else None
        if t is not None and t.airborne:
            # In the air: one frame's feet would put them on the pitch beyond
            # where they are; the track has the point under their body.
            g = t
        feet = list(g.feet) if g is not None and g.method == "feet" else []
        if g is not None:
            image, pitch, method, sigma = g.image, g.pitch_m, g.method, g.uncertainty_m
            covariance = g.covariance_m2
            if t is not None and t is not g and not t.airborne and t.airborne_probability is not None and covariance is not None:
                # Not taken to be in the air, but they may be: the frame's feet cannot tell.
                covariance, sigma = maybe_in_the_air(covariance, t)
        else:
            covariance = None
            image, method, sigma = d.box.bottom_centre, "box", None
            pitch = _pitch(ctx.projector, image)
        auto_pitch, source = None, "automatic"
        if d.id in placed:
            auto_pitch, image, source, method, sigma = pitch, placed[d.id].image, "corrected", "clicked", None
            pitch = _pitch(ctx.projector, image)
            feet, covariance = [], None
        if pitch is None:
            warnings.append(f"{d.id} could not be put on the pitch (above the horizon); it is left out.")
            continue
        m = members.get(d.id)
        team, automatic_team = (m.team, m.automatic_team) if m else (None, None)
        settled = ctx.settled_teams.get(d.id)
        if settled is not None:
            team = automatic_team = settled.team
        said = confirmed.get(d.id)
        out.append(ScenePerson(
            key=d.id, origin="detection", class_name=d.class_name, score=d.confidence, box=d.box,
            team=team, team_source=m.source if m else "automatic", automatic_team=automatic_team,
            team_uncertain=not settled.sure if settled is not None else bool(m and (m.uncertain or d.id in ctx.unsure_teams)),
            team_from="tracks" if settled is not None else "frame",
            confirmed=said.how if said is not None and said.team == team and d.class_name in ELIGIBLE_CLASSES else None,
            image=tuple(image), pitch_m=pitch, method=method, placement_source=source,
            automatic_pitch_m=auto_pitch, uncertainty_m=sigma, covariance_m2=covariance, feet=feet, airborne=airborne,
            airborne_height_m=lifted))
    for a in ctx.record.people:
        pitch = _pitch(ctx.projector, a.image)
        if pitch is None:
            warnings.append(f"{a.key} could not be put on the pitch; it is left out.")
            continue
        out.append(ScenePerson(key=a.key, origin="manual", class_name="player", team=a.team, team_source="corrected",
                               automatic_team=None, image=a.image, pitch_m=pitch,
                               method="clicked" if a.uncertainty_m is None else "temporal",
                               placement_source="corrected", uncertainty_m=a.uncertainty_m))
    return out, warnings


def missing_of(ctx: Context) -> list[MissingPerson]:
    """Who seems to have no label in the frame (``api.missing``)."""
    if any(c.what == "everyone" for c in ctx.record.confirmed):
        return []
    result = ctx.detections.result
    people = [d for d in result.detections if d.class_name in PERSON_CLASSES]
    return missing_people(
        ctx.tracks, [d for d in people if is_shown(d, result.detector.thresholds)], people, ctx.projector,
        ctx.calibration.dimensions, ctx.width, ctx.height,
        ctx.track_positions.result.positions if ctx.track_positions is not None else (),
        ctx.teams_along, ctx.teams_flipped, ctx.record.people, ctx.record.not_there,
        {k: p.pitch_m for k, p in grounds_of(ctx).items()}, result.closer,
        {t: f.person for f in suggested(result, ctx.tracks) for t in (f.merged.track_id, f.merged.other_id)
         if t is not None} if ctx.tracks is not None and result.merged else {})


def _added_people(ctx: Context) -> dict[str, PlacedPerson]:
    """The people added by hand whom the tracks follow, by their key."""
    result = ctx.detections.result
    shown = [d for d in result.detections if d.class_name in PERSON_CLASSES and is_shown(d, result.detector.thresholds)]
    found = added_on_tracks(
        ctx.tracks, shown, ctx.record.people, ctx.projector, ctx.width, ctx.height,
        ctx.track_positions.result.positions if ctx.track_positions is not None else (),
        {k: p.pitch_m for k, p in grounds_of(ctx).items()})
    return {key: PlacedPerson(m.track_id, m.box, *((m.rival.track_id, shown[m.rival.shown].id) if m.rival is not None
                                                  and m.rival.shown < len(shown) else (None, None)))
            for key, m in found.items()}


_RECONSTRUCTIONS: dict[tuple, BallReconstruction] = {}
#: The ball's path by what it is read from: the user's height does not change it.
_PATHS: dict[tuple, PathReading | str] = {}


def _ball_reconstruction(ctx: Context, image, size_px: float | None, height_m: float | None = None,
                         under_image=None) -> BallReconstruction | None:
    """The ball's 3D reading at ``image`` (``world.ball``): from its path
    when the ball track has this ball at the incident frame, tied to the
    person it is on (the incident frame is when it is played), with the
    user's height or point under it when set. ``None`` without a full camera."""
    camera = ctx.projector.camera
    if camera is None:
        return None
    under = None
    if under_image is not None:
        under = _pitch(ctx.projector, under_image)
    obs, notes = (), []
    bt = ctx.ball_track
    if bt is not None:
        point = bt.result.at(bt.incident_frame_index)
        if point is None:
            notes.append("The ball track has no ball at the incident frame: its path is not used.")
        elif math.hypot(point.x - image[0], point.y - image[1]) > max(BALL_MATCH_PX, 3 * point.uncertainty_px):
            notes.append("The ball track follows another ball (or another spot) at the incident frame: its path is "
                         "not used.")
        elif ctx.camera_track is None:
            notes.append(ctx.track_note or "No camera track around the incident (Camera tracking): the ball's path "
                         "cannot be read.")
        else:
            obs = tuple(observations_from_track(bt.result, ctx.camera_track.track, bt.incident_frame_index))
    elif ctx.track_note is not None:
        notes.append(ctx.track_note)
    else:
        notes.append("No ball track around the incident (Ball tracking): its path is not used.")
    people = _scene_people(ctx)[0]
    contact = contact_from(image, people)
    # Which of their parts it is on says more than their box.
    meetings = at_incident(camera, image, people, ctx.ground.result if ctx.ground is not None else None)
    on = next((m for m in meetings if contact is not None and m.key == contact.key), meetings[0] if meetings else None)
    if on is not None:
        person = next(p for p in people if p.key == on.key)
        contact = BallContact(key=on.key, pitch_m=tuple(person.pitch_m), sigma_m=person.uncertainty_m, part=on.part)
    if obs and ctx.tracks is not None and ctx.track_poses is not None and ctx.track_positions is not None:
        meetings += along_tracks(list(obs), ctx.tracks, ctx.track_poses, ctx.track_positions.result, tracks_of_people(ctx))
    key = (ctx.incident_id, ctx.calibration.updated_at, bt.created_at if bt else None,
           ctx.camera_track.created_at if ctx.camera_track else None, tuple(image), size_px, height_m, under,
           contact, tuple(meetings))
    if key not in _RECONSTRUCTIONS:
        if len(_RECONSTRUCTIONS) > 64:
            _RECONSTRUCTIONS.clear()
        inputs = BallInputs(
            image=tuple(image), camera=camera, size_px=size_px, observations=obs, manual_height_m=height_m,
            manual_under_pitch_m=under, notes=tuple(notes), contact=contact, meetings=tuple(meetings))
        if obs:
            of = (*key[:6], contact, tuple(meetings))
            if of not in _PATHS:
                if len(_PATHS) > 64:
                    _PATHS.clear()
                _PATHS[of] = path_of(inputs)
            inputs = replace(inputs, path=_PATHS[of])
        _RECONSTRUCTIONS[key] = reconstruct_ball(inputs)
    return _RECONSTRUCTIONS[key]


def _ball(ctx: Context, image, size_px: float | None = None, height_m: float | None = None, under_image=None,
          **fields) -> SceneBall | None:
    """The ball's centre seen at ``image``, at the height its 3D reading
    gives (or ``height_m``; on the pitch without a full camera)."""
    reconstruction = _ball_reconstruction(ctx, image, size_px, height_m, under_image)
    height = (reconstruction.height_m if reconstruction is not None
              else height_m if height_m is not None else BALL_RADIUS_M)
    world = ctx.projector.to_world(np.array([image], np.float64), height)[0]
    if not np.isfinite(world).all():
        return None
    x, y, z = (float(v) for v in world)
    return SceneBall(image=tuple(image), height_m=height, pitch_m=(x, z), world_m=(x, y, z), size_px=size_px,
                     reconstruction=reconstruction, **fields)


def _automatic_ball(ctx: Context) -> SceneBall | None:
    """The detector's ball in the incident frame; when it found none, the
    ball track's point there (its detector looks at three frames and sees
    small, moving balls the person detector misses); when that has none either,
    where the scan that suggested the frame saw it."""
    if not ctx.balls:
        bt = ctx.ball_track
        point = bt.result.at(bt.incident_frame_index) if bt is not None else None
        if point is None or point.source == "predicted":
            return _scan_ball(ctx)
        size = point.detection.size if point.detection is not None else point.size
        return _ball(ctx, (point.x, point.y), size, origin="track", score=point.reliability)
    d = ctx.balls[0]
    centre = ((d.box.x_min + d.box.x_max) / 2, (d.box.y_min + d.box.y_max) / 2)
    size = ((d.box.x_max - d.box.x_min) + (d.box.y_max - d.box.y_min)) / 2
    return _ball(ctx, centre, size, origin="detection", detection_id=d.id, score=d.confidence)


def _scan_ball(ctx: Context) -> SceneBall | None:
    c, bt = ctx.candidate, ctx.ball_track
    if c is None or c.ball is None:
        return None
    if c.ball_source == "detected":
        return _ball(ctx, c.ball, origin="scan")
    frame = next((f for f in bt.result.frames if f.frame_index == bt.incident_frame_index), None) if bt is not None else None
    here = min(frame.detections if frame is not None else (), default=None,
               key=lambda d: math.hypot(d.x - c.ball[0], d.y - c.ball[1]))
    if here is None or math.hypot(here.x - c.ball[0], here.y - c.ball[1]) > here.size or here.confidence < FAINT_BALL_SCORE:
        return None
    return _ball(ctx, c.ball, here.size, origin="scan", score=here.confidence, faint=True)


def _can_receive(selection: OffsideSelection, key: str) -> bool:
    """Whether the pass can have been for them: a team-mate of the passer."""
    person = next((p for p in selection.people if p.key == key), None)
    return (person is not None and key not in selection.keys("passer") and selection.attack.team is not None
            and person.team == selection.attack.team)


def _receiver(ctx: Context, selection: OffsideSelection) -> ReceiverSuggestion | None:
    """Whom the pass was for: the user's choice while it still fits the
    attack, beside what the play around the frame says, or, when that names
    nobody, the scan the frame was suggested by."""
    chosen = ctx.record.receiver.key if ctx.record.receiver is not None else None
    if chosen is not None and not _can_receive(selection, chosen):
        chosen = None
    passer, found = next(iter(selection.keys("passer")), None), None
    added = _added_people(ctx) if ctx.tracks is not None and ctx.record.people else {}
    if passer is not None and ctx.tracks is not None and ctx.ball_track is not None:
        found = predict(selection, passer, ctx.tracks, _tracks_at(ctx.tracks, ctx.people), ctx.ball_track, ctx.track_poses, added)
    fps = ctx.ball_track.result.fps if ctx.ball_track is not None else 25.0
    out = suggestion(selection, found, 1 / fps, chosen)
    if passer is None or chosen is not None or ctx.candidate is None:
        return out
    return from_the_scan(ctx.candidate, selection, out, {k: p.box for k, p in added.items()}, lambda key: _can_receive(selection, key))


#: While nothing is saved (``nothing_changes``): the selections worked out so far.
_MADE: ContextVar[dict[tuple, SelectionStatus] | None] = ContextVar("selections made", default=None)


@contextmanager
def nothing_changes() -> Iterator[None]:
    """Work each selection out once, for whoever asks many things of the same
    records (``snapshot``) and sees to it that those stay as they are: half a
    second for each thing asked, most of it for the ball's path."""
    before = _MADE.set({})
    try:
        yield
    finally:
        _MADE.reset(before)


def _status(ctx: Context) -> SelectionStatus:
    made = _MADE.get()
    if made is None:
        return _worked_out(ctx)
    # All of a context is read from the records, but for the corrections: others can be tried on it.
    key = (ctx.incident_id, ctx.record.model_dump_json(), ctx.stored, ctx.lost)
    if key not in made:
        made[key] = _worked_out(ctx)
    return made[key]


def _worked_out(ctx: Context) -> SelectionStatus:
    people, warnings = _scene_people(ctx)
    warnings += ctx.track_warnings
    if ctx.teams is None and ctx.people:
        warnings.append("No teams of these detections yet: classify the teams (Player detection) to get suggestions.")
    # With nobody found there are no feet to find: whoever was added stands where the user clicked.
    from_feet = ctx.ground is not None or not ctx.people
    if not from_feet:
        warnings.append("The people stand at the bottoms of their boxes; find where they stand from their feet "
                        "(ground positions) for better positions.")
    automatic = _automatic_ball(ctx)
    ball = automatic
    if ctx.record.ball is not None:
        c = ctx.record.ball
        same = automatic is not None and tuple(c.image) == tuple(automatic.image)
        ball = _ball(ctx, c.image, automatic.size_px if same else None, c.height_m, c.under_image,
                     origin=automatic.origin if same else "clicked", faint=same and automatic.faint,
                     detection_id=automatic.detection_id if same else None,
                     score=automatic.score if same else None, source="corrected")
        if ball is None:
            warnings.append("The ball you put could not be put on the pitch.")
    corrections = Corrections(team=ctx.record.attack_team, direction=ctx.record.attack_direction,
                              roles={c.key: c.role for c in ctx.record.roles},
                              opponents_out_of_view=ctx.record.opponents_out_of_view)
    selection = compose(people, ctx.calibration.dimensions, ball=ball,
                        automatic_ball=automatic if ctx.record.ball is not None else None,
                        camera=_camera(ctx.calibration), kits=ctx.teams.result.teams if ctx.teams else (),
                        corrections=corrections, warnings=warnings, pitch=ctx.calibration.pitch)
    selection = selection.model_copy(update={"receiver": _receiver(ctx, selection)})
    inputs = SelectionInputs(
        detections_created_at=ctx.detections.created_at, detections_corrected_at=ctx.detections.corrected_at,
        teams_created_at=ctx.teams.created_at if ctx.teams else None,
        calibration_updated_at=ctx.calibration.updated_at,
        placement="ground_positions" if from_feet else "boxes",
        ground_positions_created_at=ctx.ground.created_at if ctx.ground else None,
        track_positions_created_at=ctx.track_positions.created_at if ctx.track_positions else None,
        ball_track_created_at=ctx.ball_track.created_at if ctx.ball_track else None,
        camera_track_created_at=ctx.camera_track.created_at if ctx.camera_track else None,
        track_teams_created_at=ctx.track_teams.created_at if ctx.track_teams else None)
    return SelectionStatus(state="ready", inputs=inputs, corrected_at=ctx.record.updated_at if ctx.stored else None,
                           lost=ctx.lost, selection=selection, missing=missing_of(ctx),
                           confirmed={c.what: c.how for c in ctx.record.confirmed if c.what != "person"})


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


def unavailable(store: IncidentStore, incident_id: str, why: str) -> SelectionStatus:
    pitch = pitch_confirmed(_get(store.get_selection, incident_id), _get(store.get_calibration, incident_id))
    return SelectionStatus(state="unavailable", reason=why, confirmed={"pitch": pitch} if pitch is not None else {})


# --- routes ------------------------------------------------------------------


@router.get("/api/incidents/{incident_id}/selection")
def get_selection(incident_id: str, request: Request) -> SelectionStatus:
    ctx = _context(_store(request), incident_id)
    if isinstance(ctx, str):
        return unavailable(_store(request), incident_id, ctx)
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


@router.put("/api/incidents/{incident_id}/selection/opponents-out-of-view")
def set_opponents_out_of_view(incident_id: str, change: HiddenOpponentsChange, request: Request) -> SelectionStatus:
    store = _store(request)
    return _save(store, _ready(store, incident_id), opponents_out_of_view=change.count)


@router.delete("/api/incidents/{incident_id}/selection/opponents-out-of-view")
def reset_opponents_out_of_view(incident_id: str, request: Request) -> SelectionStatus:
    store = _store(request)
    return _save(store, _ready(store, incident_id), opponents_out_of_view=None)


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
        people = [p.model_copy(update={"image": change.image, "uncertainty_m": None}) if p.key == key else p
                  for p in ctx.record.people]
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
    """Where the ball is: its centre in the image, and its height (or the
    pitch point under it); what is not given is kept."""
    store = _store(request)
    ctx = _ready(store, incident_id)
    current = ctx.record.ball
    if current is None:
        automatic = _automatic_ball(ctx)
        current = BallCorrection(image=automatic.image) if automatic else None
    image = change.image if change.image is not None else (current.image if current else None)
    if image is None:
        raise HTTPException(status.HTTP_409_CONFLICT, "No ball was found; click where the ball is first.")
    height = current.height_m if current else None
    under = current.under_image if current else None
    if change.height_m is not None:
        height, under = change.height_m, None
    if change.under_image is not None:
        if ctx.projector.camera is None:
            raise HTTPException(status.HTTP_409_CONFLICT,
                                "The calibration has no full camera: set the ball's height instead.")
        _in_frame(ctx, change.under_image)
        under, height = change.under_image, None
    u, v = image
    if not (0 <= u <= ctx.width and 0 <= v <= ctx.height):
        raise HTTPException(status.HTTP_422_UNPROCESSABLE_CONTENT, "That point is outside the frame.")
    if height is not None and _pitch(ctx.projector, image, height) is None:
        raise HTTPException(status.HTTP_422_UNPROCESSABLE_CONTENT,
                            "The ball cannot be there at that height: its ray does not reach that height in front "
                            "of the camera.")
    if under is not None:
        r = _ball_reconstruction(ctx, image, None, None, under)
        if r is None or r.method != "manual_point_under":
            raise HTTPException(status.HTTP_422_UNPROCESSABLE_CONTENT,
                                "The ball cannot be over that point: its ray passes over it below the pitch.")
    return _save(store, ctx, ball=BallCorrection(image=image, height_m=height, under_image=under))


@router.delete("/api/incidents/{incident_id}/selection/ball")
def reset_ball(incident_id: str, request: Request) -> SelectionStatus:
    store = _store(request)
    return _save(store, _ready(store, incident_id), ball=None)


@router.delete("/api/incidents/{incident_id}/selection/ball/height")
def reset_ball_height(incident_id: str, request: Request) -> SelectionStatus:
    """Back to the system's height for the ball (its place is kept)."""
    store = _store(request)
    ctx = _ready(store, incident_id)
    c = ctx.record.ball
    if c is None:
        return _status(ctx)
    automatic = _automatic_ball(ctx)
    if automatic is not None and tuple(c.image) == tuple(automatic.image):
        return _save(store, ctx, ball=None)
    return _save(store, ctx, ball=c.model_copy(update={"height_m": None, "under_image": None}))


@router.put("/api/incidents/{incident_id}/selection/receiver")
def set_receiver(incident_id: str, change: ReceiverChange, request: Request) -> SelectionStatus:
    store = _store(request)
    ctx = _ready(store, incident_id)
    person = _person(ctx, change.key)
    if not _can_receive(_status(ctx).selection, change.key):
        raise HTTPException(status.HTTP_409_CONFLICT, f"{change.key} is not a team-mate of the passer: set their team, "
                                                      "or who attacks, first.")
    return _save(store, ctx, receiver=ReceiverCorrection(
        key=change.key, box=person.box if isinstance(person, Detection) else None))


@router.delete("/api/incidents/{incident_id}/selection/receiver")
def reset_receiver(incident_id: str, request: Request) -> SelectionStatus:
    """Back to the system's suggestion."""
    store = _store(request)
    return _save(store, _ready(store, incident_id), receiver=None)


def _next_key(ctx: Context) -> str:
    used = {int(p.key[len(MANUAL_PREFIX):]) for p in ctx.record.people if p.key[len(MANUAL_PREFIX):].isdigit()}
    return f"{MANUAL_PREFIX}{(max(used) + 1) if used else 0:03d}"


def _missing(ctx: Context, missing_id: str) -> MissingPerson:
    found = next((m for m in missing_of(ctx) if m.id == missing_id), None)
    if found is None:
        raise HTTPException(status.HTTP_404_NOT_FOUND, f"Nobody is missing as {missing_id}.")
    return found


@router.post("/api/incidents/{incident_id}/selection/missing/{missing_id}")
def add_missing(incident_id: str, missing_id: str, request: Request, change: MissingChange | None = None) -> SelectionStatus:
    """Add someone the frames around show, where they have them."""
    store = _store(request)
    ctx = _ready(store, incident_id)
    m = _missing(ctx, missing_id)
    if m.detection_id is not None:
        raise HTTPException(status.HTTP_409_CONFLICT, f"They were found as {m.detection_id}: set their role instead.")
    added = AddedPerson(key=_next_key(ctx), image=m.image, team=change.team if change is not None and change.team is not None else m.team,
                        created_at=now_utc(), uncertainty_m=m.uncertainty_m)
    return _save(store, ctx, people=[*ctx.record.people, added])


@router.delete("/api/incidents/{incident_id}/selection/missing/{missing_id}")
def nobody_there(incident_id: str, missing_id: str, request: Request) -> SelectionStatus:
    """The user looked, and nobody is there."""
    store = _store(request)
    ctx = _ready(store, incident_id)
    return _save(store, ctx, not_there=[*ctx.record.not_there, NotThere(box=_missing(ctx, missing_id).box)])


@router.delete("/api/incidents/{incident_id}/selection/not-there")
def ask_again(incident_id: str, request: Request) -> SelectionStatus:
    store = _store(request)
    return _save(store, _ready(store, incident_id), not_there=[])


@router.post("/api/incidents/{incident_id}/selection/people")
def add_person(incident_id: str, person: PersonInput, request: Request) -> SelectionStatus:
    """A person the detector missed, standing where the user clicked."""
    store = _store(request)
    ctx = _ready(store, incident_id)
    _in_frame(ctx, person.image)
    key = _next_key(ctx)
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
    second, receiver = ctx.record.second_last, ctx.record.receiver
    return _save(store, ctx, people=[p for p in ctx.record.people if p.key != key],
                 roles=[c for c in ctx.record.roles if c.key != key],
                 parts=[c for c in ctx.record.parts if c.key != key],
                 counted=[c for c in ctx.record.counted if c.key != key],
                 receiver=None if receiver is not None and receiver.key == key else receiver,
                 second_last=None if second is not None and second.key == key else second)

"""How far an incident has got, stage by stage, and what would make it better.

Every stage rests on others. ``GET /api/incidents/{id}/pipeline`` reads the
saved records and says, for each stage in the order they are best made in,
whether it is there, whether something it was made from changed since, and
whether something found since would better it. It makes nothing itself: the
app starts what is missing, one stage after another, and asks before it
does again what the user has already checked.

| Stage | Cannot do without | Is bettered by |
|---|---|---|
| ``moment`` | | a pass scan round the chosen frame |
| ``pitch`` | | ``camera``, when the frame alone leaves it in doubt |
| ``people`` | | |
| ``teams`` | ``people`` | ``tracks`` (close calls) |
| ``feet`` | ``people``, ``pitch`` | |
| ``camera`` | | ``pitch`` (its first keyframe) |
| ``tracks`` | | ``camera`` (its cuts) |
| ``places`` | ``camera``, ``tracks`` | |
| ``ball`` | | ``camera`` (cuts, and its height), ``tracks`` |
| ``landmarks`` | ``people`` | |
| ``bodies`` | ``people``, ``pitch`` | ``landmarks``, ``feet``, ``places`` (who is in the air) |

``people`` does not list ``pitch``: only the first role detector's kit check
used pitch positions, and it is off for the retrained one
(docs/experiments/player-detection.md), so calibrating again does not call
for detecting again.

States: ``missing``; ``outdated``: made from something that has changed;
``improvable``: usable, but something known now would better it; ``failed``:
tried on the current inputs and not found, so trying again gives the same;
``done``. ``reason`` says why in one sentence, naming people by their keys.

``models_state`` says whether the models that made a stage are still the ones
in use (``model_versions``). It does not change the state: what an earlier
model found is not wrong, and is made again only when the user asks for it.
"""

from __future__ import annotations

from datetime import datetime
from typing import Literal

from fastapi import APIRouter, HTTPException, Request, status
from pydantic import BaseModel, ConfigDict

from backend.vision.passes.models import TouchRecord

from . import model_versions
from . import selection as selection_api
from .bodies import _stale_reason
from .calibration import TRACK_TRIED_NOTE
from .calibration_models import CalibrationRecord
from .camera_tracking import _stale as camera_stale
from .incident_models import IncidentRecord
from .incident_store import (
    BALL_TRACK_NAME,
    CAMERA_TRACK_NAME,
    PLAYER_TRACKS_NAME,
    TRACK_POSES_NAME,
    TRACK_POSITIONS_NAME,
    IncidentNotFoundError,
    IncidentStore,
)
from .model_use import ModelUse
from .player_tracking import _cuts
from .pose_landmarks import is_current as landmarks_current
from .stage_cache import NO_CACHE, StageCache
from .video_store import VideoStore
from .world import choose_approach

router = APIRouter(tags=["pipeline"])

StageId = Literal["moment", "pitch", "people", "teams", "feet", "camera", "tracks", "places", "ball", "landmarks",
                  "bodies"]
StageState = Literal["done", "missing", "outdated", "improvable", "failed"]

NEEDS: dict[StageId, tuple[StageId, ...]] = {
    "teams": ("people",), "feet": ("people", "pitch"), "places": ("camera", "tracks"), "landmarks": ("people",),
    "bodies": ("people", "pitch"),
}
#: A body was made knowing how high its feet are when its lowest point is
#: within this of the height the tracks give now (m). On the saved incidents
#: the two agree within 0.03 m; a foot counts as on the pitch up to 0.15 m
#: (``world.people.FOOT_CONTACT_M``).
LIFT_TOLERANCE_M = 0.15
#: A scan counts for a frame when it reaches this many frames past it, either
#: side: the ball's path is read from the frames around a touch.
SCAN_MARGIN = 12
#: A touch this near the chosen frame is taken for the one that was meant,
#: however unlikely the scan thought it: the user says a pass is here. (On
#: the saved incidents the next touch, by someone else, was 11 frames away.)
SAME_TOUCH = 6
#: The detector's best frame is within one of the labelled contact 97% of the
#: time (docs/experiments/pass-detection.md): two or more is worth a look.
FRAMES_OFF = 2


class _Model(BaseModel):
    model_config = ConfigDict(extra="forbid")


class PipelineStage(_Model):
    id: StageId
    state: StageState
    #: Why it is not ``done``, or what is worth knowing when it is.
    reason: str | None = None
    #: Stages it cannot be made without that are not there yet.
    needs: list[StageId] = []
    #: The people the reason is about.
    people: list[str] = []
    made_at: datetime | None = None
    #: Its record's warnings, of the parts that the user can correct
    #: (``pitch``, ``people``, ``teams`` and ``feet``).
    warnings: list[str] = []
    #: The models that made it, and whether they are still the ones in use;
    #: ``None``: no model did, or that was not asked.
    models: list[ModelUse] = []
    models_state: model_versions.ModelsState | None = None


class SuggestedMoment(_Model):
    """The touch found nearest the chosen frame, when it is another frame."""

    scan_id: str
    touch_id: str
    frame_index: int
    #: Frames from the chosen one: negative is earlier.
    offset: int
    confidence: float


class Pipeline(_Model):
    incident_id: str
    stages: list[PipelineStage]
    suggested_moment: SuggestedMoment | None = None


def _get(read, *args):
    try:
        return read(*args)
    except (IncidentNotFoundError, ValueError):
        return None


# --- the stages, one by one ------------------------------------------------------


def _best_frame(touch: TouchRecord) -> int:
    refined = touch.refinement
    return refined.candidates[0] if refined is not None and refined.candidates else touch.frame_index


def _moment(videos: VideoStore, incident: IncidentRecord) -> tuple[PipelineStage, SuggestedMoment | None]:
    """The chosen frame against the touches found round it."""
    if incident.candidate is not None:
        return PipelineStage(id="moment", state="done", made_at=incident.created_at), None
    at, video = incident.timing.frame_index, incident.video.video_id
    last = incident.timing.frame_count - 1
    first_needed, last_needed = max(0, at - SCAN_MARGIN), min(last, at + SCAN_MARGIN)
    for scan in videos.list_scans(video):  # the newest first
        if scan.finished_at is None or scan.first_frame_index > first_needed or scan.last_frame_index < last_needed:
            continue
        near = [t for c in videos.chunks(video, scan.id) for t in c.touches
                if abs(_best_frame(t) - at) <= SAME_TOUCH]
        if not near:
            return PipelineStage(id="moment", state="done", made_at=scan.finished_at,
                                 reason="No touch of the ball was recognised near this frame."), None
        touch = min(near, key=lambda t: (abs(_best_frame(t) - at), -t.confidence))
        offset = _best_frame(touch) - at
        if abs(offset) < FRAMES_OFF:
            return PipelineStage(id="moment", state="done", made_at=scan.finished_at), None
        reason = f"The nearest touch of the ball is {abs(offset)} frames {'earlier' if offset < 0 else 'later'}."
        return PipelineStage(id="moment", state="improvable", reason=reason, made_at=scan.finished_at), SuggestedMoment(
            scan_id=scan.id, touch_id=touch.id, frame_index=at + offset, offset=offset, confidence=touch.confidence)
    return PipelineStage(id="moment", state="missing"), None


def _pitch(calibration: CalibrationRecord | None, problem: str | None, confirmed: bool = False) -> PipelineStage:
    if calibration is None:
        return PipelineStage(id="pitch", state="missing")
    out = PipelineStage(id="pitch", state="done", made_at=calibration.updated_at)
    automatic = calibration.automatic
    if problem == "pitch_off":
        return out.model_copy(update={"state": "improvable", "reason":
                                      "Its camera does not follow its own lines: fitting it again puts that right."})
    if calibration.camera is None:
        return out.model_copy(update={"state": "improvable", "reason":
                                      "It was saved without a camera, which heights and bodies need."})
    if calibration.camera.status != "ok":
        return out.model_copy(update={"reason": "No camera could be worked out from it, so there are no heights and "
                                                "no bodies."})
    if (calibration.method == "automatic" and automatic is not None and automatic.confidence == "low"
            and not confirmed and automatic.hypothesis != "track" and TRACK_TRIED_NOTE not in automatic.warnings):
        return out.model_copy(update={"state": "improvable", "reason":
                                      "This frame alone left some doubt, and the frames around it have not been used."})
    return out


def _camera(store: IncidentStore, incident_id: str, ctx: selection_api.Context | str) -> PipelineStage:
    record = selection_api._track_record(store, incident_id, CAMERA_TRACK_NAME, store.get_camera_track)
    if record is None:
        return PipelineStage(id="camera", state="missing")
    out = PipelineStage(id="camera", state="done", made_at=record.created_at)
    stale = camera_stale(store, record)
    if record.track.status != "ok" or record.track.position_m is None:
        why = "The camera could not be followed."
        return out.model_copy(update={"state": "outdated" if stale else "failed", "reason": why})
    if isinstance(ctx, str) or ctx.track_problem in (None, "no_camera", "pitch_off"):
        # Followed before the pitch was saved, but the two agree at this
        # frame: the track is as good as one anchored on it.
        return out
    if ctx.track_problem == "camera_off" and (stale or not record.request.use_saved):
        return out.model_copy(update={"state": "outdated",
                                      "reason": "The pitch changed since the camera was followed."})
    return out.model_copy(update={"state": "failed", "reason": ctx.track_note})


def _cut_since(store: IncidentStore, incident_id: str, frames: list[int], cuts: list[int] | None) -> bool:
    """Whether the camera track has other cuts in this stretch than a track
    was split at (none known and none found are the same)."""
    if not frames:
        return False
    return (_cuts(store, incident_id, min(frames), max(frames)) or []) != (cuts or [])


def _tracks(store: IncidentStore, incident_id: str) -> PipelineStage:
    record = selection_api._track_record(store, incident_id, PLAYER_TRACKS_NAME, store.get_player_tracks)
    if record is None:
        return PipelineStage(id="tracks", state="missing")
    out = PipelineStage(id="tracks", state="done", made_at=record.created_at)
    if _cut_since(store, incident_id, [f.frame_index for f in record.result.frames], record.cuts):
        return out.model_copy(update={"state": "outdated", "reason":
                                      "The players were followed before the camera's cuts were known."})
    poses = selection_api._track_record(store, incident_id, TRACK_POSES_NAME, store.get_track_poses)
    if poses is None or poses.tracks_created_at != record.created_at:
        return out.model_copy(update={"state": "outdated", "reason": "The players were followed without their feet."})
    return out


def _places(store: IncidentStore, incident_id: str, camera: PipelineStage, tracks: PipelineStage) -> PipelineStage:
    record = selection_api._track_record(store, incident_id, TRACK_POSITIONS_NAME, store.get_track_positions)
    if record is None:
        return PipelineStage(id="places", state="missing")
    current = record.tracks_created_at == tracks.made_at and record.camera_track_created_at == camera.made_at
    if current and not record.jumps_by_gravity:
        return PipelineStage(id="places", state="outdated", made_at=record.created_at,
                             reason="Players in the air are found better now.")
    return PipelineStage(id="places", state="done" if current else "outdated", made_at=record.created_at,
                         reason=None if current else "The players or the camera were followed again since.")


def _ball(store: IncidentStore, incident_id: str) -> PipelineStage:
    record = selection_api._track_record(store, incident_id, BALL_TRACK_NAME, store.get_ball_track)
    if record is None:
        return PipelineStage(id="ball", state="missing")
    out = PipelineStage(id="ball", state="done", made_at=record.created_at)
    if _cut_since(store, incident_id, [f.frame_index for f in record.result.frames], record.cuts):
        return out.model_copy(update={"state": "outdated", "reason":
                                      "The ball was followed before the camera's cuts were known."})
    if record.result.at(record.incident_frame_index) is None:
        return out.model_copy(update={"reason": "The ball was not seen round this frame."})
    return out


def _names(keys: list[str]) -> str:
    return keys[0] if len(keys) == 1 else f"{', '.join(keys[:-1])} and {keys[-1]}"


def _bodies(store: IncidentStore, incident_id: str, ctx: selection_api.Context) -> PipelineStage:
    """The bodies the answer is measured on."""
    approach = choose_approach(store, incident_id, ctx, "auto")
    if approach is None:
        made = [r for a in ("hybrid", "appearance", "geometric")
                if (r := _get(store.get_bodies, incident_id, a)) is not None and not r.preview]
        if not made:
            return PipelineStage(id="bodies", state="missing")
        reason = _stale_reason(made[0], ctx)
        if reason is None:  # there are bodies: the user measures without them
            return PipelineStage(id="bodies", state="done", made_at=made[0].created_at)
        return PipelineStage(id="bodies", state="outdated", reason=reason, made_at=made[0].created_at)
    record = _get(store.get_bodies, incident_id, approach)
    if record.preview:  # something to look at until they are made
        return PipelineStage(id="bodies", state="missing")
    out = PipelineStage(id="bodies", state="done", made_at=record.created_at)
    lowest = {p.key: p.placement.lowest_m for p in record.result.people}
    selection = selection_api._status(ctx).selection
    # Someone in the air is put where their ray meets the height of their
    # feet: made as if they stood, their body is metres too far away.
    lifted = [p.key for p in selection.people
              if p.key in lowest and p.airborne is not None and not (p.airborne and p.airborne_height_m is None)
              and abs(lowest[p.key] - (p.airborne_height_m or 0.0 if p.airborne else 0.0)) > LIFT_TOLERANCE_M]
    if lifted:
        up = [p.key for p in selection.people if p.key in lifted and p.airborne]
        said = (f"{_names(up)} {'are' if len(up) > 1 else 'is'} in the air" if up
                else f"{_names(lifted)} {'are' if len(lifted) > 1 else 'is'} on the ground")
        return out.model_copy(update={"state": "improvable", "people": lifted, "reason":
                                      f"{said}, which was not known when the bodies were made."})
    if record.landmarks_created_at is None:
        return out.model_copy(update={"state": "improvable", "reason":
                                      "The bodies were made before anyone's head, hands and feet were found."})
    behind = {d.id for d in ctx.people if d.put_back is not None}
    alike = [p.key for p in record.result.people if p.key in behind and getattr(p, "hidden", None) is None]
    if approach == "hybrid" and alike:
        return out.model_copy(update={"state": "improvable", "people": alike, "reason":
                                      f"{_names(alike)} {'are' if len(alike) > 1 else 'is'} partly hidden behind another player, which the "
                                      "bodies were made without allowing for."})
    skipped = {s.key for s in record.result.skipped}
    roles = {m.key for m in selection.members if m.role is not None}
    without = [p.key for p in selection.people
               if p.origin == "detection" and p.key in roles and p.key not in lowest and p.key not in skipped]
    if without:
        return out.model_copy(update={"state": "improvable", "people": without, "reason":
                                      f"{_names(without)} {'take' if len(without) > 1 else 'takes'} part in this but "
                                      f"{'have' if len(without) > 1 else 'has'} no body."})
    return out


# --- all of them --------------------------------------------------------------------


def build(store: IncidentStore, videos: VideoStore, incident_id: str,
          models: dict[str, list[ModelUse]] | None = None, cache: StageCache = NO_CACHE) -> Pipeline:
    """``models``: the ones in use now (``model_versions.now``), to compare with."""
    try:
        incident = store.get(incident_id)
    except IncidentNotFoundError:
        raise HTTPException(status.HTTP_404_NOT_FOUND, "Unknown incident id.") from None
    ctx = selection_api._context(store, incident_id)
    ready = None if isinstance(ctx, str) else ctx
    calibration = _get(store.get_calibration, incident_id)
    detections = _get(store.get_detections, incident_id)

    moment, suggested = _moment(videos, incident)
    pitch = _pitch(calibration, ready.track_problem if ready is not None else None,
                   selection_api.pitch_confirmed(_get(store.get_selection, incident_id), calibration) == "said")
    people = PipelineStage(id="people", state="missing" if detections is None else "done",
                           made_at=detections.created_at if detections is not None else None)

    teams_record = _get(store.get_frame_teams, incident_id)
    teams = PipelineStage(id="teams", state="missing")
    if teams_record is not None:
        current = detections is not None and selection_api._teams_current(teams_record, detections)
        teams = PipelineStage(id="teams", state="done" if current else "outdated", made_at=teams_record.created_at,
                              reason=None if current else "The people changed since.")
    ground_record = _get(store.get_ground_positions, incident_id)
    feet = PipelineStage(id="feet", state="missing")
    if ground_record is not None:
        current = ready is not None and ready.ground is not None
        feet = PipelineStage(id="feet", state="done" if current else "outdated", made_at=ground_record.created_at,
                             reason=None if current else "The people or the pitch changed since.")
    if ready is not None and not ready.people:
        # Everyone was added by hand, or nobody: there are no feet to find.
        feet = PipelineStage(id="feet", state="done", made_at=feet.made_at)

    camera = _camera(store, incident_id, ctx)
    tracks = _tracks(store, incident_id)
    places = _places(store, incident_id, camera, tracks)
    ball = _ball(store, incident_id)

    landmark_record = _get(store.get_pose_landmarks, incident_id)
    landmarks = PipelineStage(id="landmarks", state="missing")
    if landmark_record is not None:
        current = detections is not None and landmarks_current(landmark_record, detections)
        landmarks = PipelineStage(id="landmarks", state="done" if current else "outdated",
                                  made_at=landmark_record.created_at,
                                  reason=None if current else "The people changed since.")
    bodies = PipelineStage(id="bodies", state="missing") if ready is None else _bodies(store, incident_id, ready)

    stages = [moment, pitch, people, teams, feet, camera, tracks, places, ball, landmarks, bodies]
    usable = {s.id for s in stages if s.state in ("done", "improvable")}
    fit = calibration and (calibration.automatic or calibration.fit)
    warnings = {stage: list(dict.fromkeys(made.warnings)) for stage, made in (
        ("pitch", fit), ("people", detections and detections.result), ("teams", teams_record and teams_record.result),
        ("feet", ground_record and ground_record.result)) if made}
    if models is not None:
        approach = choose_approach(store, incident_id, ready, "auto") if ready is not None else None
        made = model_versions.made_with(store, incident_id, approach, cache)
        stages = [s if s.id not in made else s.model_copy(update={
            "models": made[s.id], "models_state": model_versions.compare(made[s.id], models.get(s.id, []))})
            for s in stages]
    return Pipeline(incident_id=incident_id, suggested_moment=suggested,
                    stages=[s.model_copy(update={"needs": [n for n in NEEDS.get(s.id, ()) if n not in usable],
                                                  "warnings": warnings.get(s.id, [])}) for s in stages])


@router.get("/api/incidents/{incident_id}/pipeline")
def pipeline(incident_id: str, request: Request) -> Pipeline:
    """What the incident has, what is out of date and what would better it."""
    state = request.app.state
    return build(state.incident_store, state.video_store, incident_id, model_versions.now(state), state.stage_cache)

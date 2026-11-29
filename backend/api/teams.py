"""Team routes: which team each detected or tracked player is on.

Incident frame (``teams.json``, from the saved detections):

- ``POST /api/incidents/{id}/teams`` classifies the saved detections of
  the incident frame by clothing colour (``backend.vision.teams``) and
  saves the result. Classifying again (after detecting again, or after a
  role correction) keeps the user's team corrections on the people they
  still match, and keeps team A as team A;
- ``GET`` on the same path reports whether there is a classification and
  whether it is of the current detections (``FrameTeamStatus``);
- ``PUT .../teams/members/{detection_id}`` sets a person's team by hand
  (``{"team": 0}``, ``1``, or ``null`` for neither team); ``DELETE``
  goes back to the automatic team. The kits are fitted again with every
  hand-set player fixed in their team, so a correction can also move
  others whose colours were a close call.

Tracks (``player_track_teams.json``): the tracking job classifies the
tracks it made (``player_tracking``); ``GET
/api/incidents/{id}/player-tracks/teams`` returns them and ``PUT``/
``DELETE .../player-tracks/teams/tracks/{track_id}`` set or undo a track's
team in every frame of it (the kits, fitted on thousands of observations,
are kept).
"""

from __future__ import annotations

import cv2
from fastapi import APIRouter, HTTPException, Request, status

from backend.vision.teams import TeamClassification, classify_frame, corrections_of, refit, with_corrections

from .automatic_calibration import read_frame
from .detection_models import DetectionRecord
from .incident_store import IncidentNotFoundError, IncidentStore, now_utc
from .team_corrections import carry_frame
from .team_models import FrameTeamRecord, FrameTeamStatus, TeamChange, TrackTeamRecord

router = APIRouter(tags=["teams"])


def _store(request: Request) -> IncidentStore:
    return request.app.state.incident_store


def _detections(store: IncidentStore, incident_id: str) -> DetectionRecord:
    try:
        store.get(incident_id)
    except IncidentNotFoundError:
        raise HTTPException(status.HTTP_404_NOT_FOUND, "Unknown incident id.") from None
    try:
        return store.get_detections(incident_id)
    except (IncidentNotFoundError, ValueError):
        raise HTTPException(status.HTTP_409_CONFLICT, "Detect the people in the incident frame first.") from None


def _frame_teams(store: IncidentStore, incident_id: str) -> FrameTeamRecord | None:
    try:
        return store.get_frame_teams(incident_id)
    except (IncidentNotFoundError, ValueError):
        return None


def is_current(record: FrameTeamRecord, detections: DetectionRecord) -> bool:
    return (record.detections_created_at == detections.created_at
            and record.detections_corrected_at == detections.corrected_at
            and record.pixel_sha256 == detections.frame.pixel_sha256)


@router.post("/api/incidents/{incident_id}/teams")
def classify_incident_teams(incident_id: str, request: Request) -> FrameTeamRecord:
    """Put each detected player of the incident frame in a team."""
    store = _store(request)
    detections = _detections(store, incident_id)
    image = cv2.cvtColor(read_frame(store.frame_path(incident_id)), cv2.COLOR_BGR2RGB)
    previous = _frame_teams(store, incident_id)
    corrections: dict = {}
    teams: dict = {}
    lost = 0
    if previous is not None:
        if previous.detections_created_at == detections.created_at:
            keys = {d.id for d in detections.result.detections}
            corrections = {k: v for k, v in corrections_of(previous.result).items() if k in keys}
            teams = previous.result.teams_of()
            lost = len(corrections_of(previous.result)) - len(corrections)
        else:
            corrections, teams, lost = carry_frame(previous.result, detections.result.detections)
    result = classify_frame(image, detections.result.detections, corrections, teams)
    if lost:
        note = (f"{lost} earlier team correction{'s' if lost > 1 else ''} could not be matched to the new "
                f"detections and {'were' if lost > 1 else 'was'} dropped.")
        result = result.model_copy(update={"warnings": [*result.warnings, note]})
    record = FrameTeamRecord(
        incident_id=incident_id, created_at=now_utc(), detections_created_at=detections.created_at,
        detections_corrected_at=detections.corrected_at, pixel_sha256=detections.frame.pixel_sha256,
        corrected_at=previous.corrected_at if previous is not None and corrections else None, result=result)
    return store.save_frame_teams(record)


@router.get("/api/incidents/{incident_id}/teams")
def incident_teams(incident_id: str, request: Request) -> FrameTeamStatus:
    store = _store(request)
    try:
        store.get(incident_id)
    except IncidentNotFoundError:
        raise HTTPException(status.HTTP_404_NOT_FOUND, "Unknown incident id.") from None
    record = _frame_teams(store, incident_id)
    if record is None:
        return FrameTeamStatus(state="none")
    try:
        detections = store.get_detections(incident_id)
    except (IncidentNotFoundError, ValueError):
        return FrameTeamStatus(state="stale", record=record)
    return FrameTeamStatus(state="current" if is_current(record, detections) else "stale", record=record)


def _changed(result: TeamClassification, key: str, team, clear: bool, fit_again: bool = True) -> TeamClassification:
    if result.member(key) is None:
        raise HTTPException(status.HTTP_404_NOT_FOUND, "No such person in the team classification.")
    corrections = corrections_of(result)
    if clear:
        corrections.pop(key, None)
    else:
        corrections[key] = team
    return refit(result, corrections) if fit_again else with_corrections(result, corrections)


def _change_frame(incident_id: str, detection_id: str, team, clear: bool, request: Request) -> FrameTeamRecord:
    store = _store(request)
    record = _frame_teams(store, incident_id)
    if record is None:
        raise HTTPException(status.HTTP_404_NOT_FOUND, "The teams have not been classified for this incident.")
    result = _changed(record.result, detection_id, team, clear)
    corrected = any(m.source == "corrected" for m in result.members)
    return store.save_frame_teams(record.model_copy(update={
        "result": result, "created_at": now_utc(), "corrected_at": now_utc() if corrected else None}))


@router.put("/api/incidents/{incident_id}/teams/members/{detection_id}")
def set_member_team(incident_id: str, detection_id: str, body: TeamChange, request: Request) -> FrameTeamRecord:
    """Set a detected person's team by hand (``null``: in neither team)."""
    return _change_frame(incident_id, detection_id, body.team, False, request)


@router.delete("/api/incidents/{incident_id}/teams/members/{detection_id}")
def reset_member_team(incident_id: str, detection_id: str, request: Request) -> FrameTeamRecord:
    """Undo a hand-set team: back to the automatic one."""
    return _change_frame(incident_id, detection_id, None, True, request)


# --- tracks ------------------------------------------------------------------


def _track_teams(request: Request, incident_id: str) -> TrackTeamRecord:
    store = _store(request)
    try:
        store.get(incident_id)
    except IncidentNotFoundError:
        raise HTTPException(status.HTTP_404_NOT_FOUND, "Unknown incident id.") from None
    try:
        return store.get_track_teams(incident_id)
    except (IncidentNotFoundError, ValueError):
        raise HTTPException(status.HTTP_404_NOT_FOUND, "The tracks have no teams yet; track the people.") from None


@router.get("/api/incidents/{incident_id}/player-tracks/teams")
def track_teams(incident_id: str, request: Request) -> TrackTeamRecord:
    return _track_teams(request, incident_id)


def _change_track(incident_id: str, track_id: int, team, clear: bool, request: Request) -> TrackTeamRecord:
    record = _track_teams(request, incident_id)
    result = _changed(record.result, str(track_id), team, clear, fit_again=False)
    corrected = any(m.source == "corrected" for m in result.members)
    return _store(request).save_track_teams(record.model_copy(update={
        "result": result, "created_at": now_utc(), "corrected_at": now_utc() if corrected else None}))


@router.put("/api/incidents/{incident_id}/player-tracks/teams/tracks/{track_id}")
def set_track_team(incident_id: str, track_id: int, body: TeamChange, request: Request) -> TrackTeamRecord:
    """Set a tracked person's team by hand, for every frame of the track."""
    return _change_track(incident_id, track_id, body.team, False, request)


@router.delete("/api/incidents/{incident_id}/player-tracks/teams/tracks/{track_id}")
def reset_track_team(incident_id: str, track_id: int, request: Request) -> TrackTeamRecord:
    return _change_track(incident_id, track_id, None, True, request)

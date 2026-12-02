"""Track correction routes: put a detection on the right track by hand.

``POST /api/incidents/{id}/player-tracks/corrections`` puts one detection
(tracked or not) on a track: ``assign`` to an existing track, a ``new``
track, or ``remove`` from its track, in that frame only or from that frame
on (``backend.vision.tracking.corrections`` says exactly what each does).
``DELETE .../corrections/last`` undoes the latest correction and ``DELETE
.../corrections`` all of them. Each returns the saved tracks.

The record keeps the tracker's own assignment and the corrections in
order, so undoing replays the rest on the tracker's output. Whatever is
keyed by track ID follows the detections: the tracks' teams
(``team_corrections.rekey_tracks``), the tracked people's keypoints (now
also kept by detection) and their ground positions (worked out again).

Tracking again carries the corrections over (``carry_corrections``): each
is made again on the detection whose box overlaps the old one most (IoU
0.5 or more) in the same frame, with the old tracker's track IDs mapped to
the new tracker's tracks that follow the same people
(``team_corrections.match_tracks``). A correction whose detection or track
cannot be found is dropped, with a warning.
"""

from __future__ import annotations

import threading

import numpy as np
from fastapi import APIRouter, HTTPException, Request, status

from backend.vision.detection.masks import iou
from backend.vision.tracking import PlayerTracking
from backend.vision.tracking.corrections import CorrectionError, Key, apply, assignment, next_track_id, rebuild

from .ground_position_models import DetectionPose, TrackPose, TrackPoseRecord
from .incident_store import IncidentNotFoundError, IncidentStore, now_utc
from .player_tracking_models import PlayerTrackRecord, TrackCorrection, TrackCorrectionRequest
from .team_corrections import CARRY_OVER_IOU, match_tracks, rekey_tracks

router = APIRouter(tags=["player tracking"])

#: One correction at a time: each reads, changes and saves several files.
_LOCK = threading.Lock()


def tracker_assignment(record: PlayerTrackRecord) -> dict[Key, int]:
    """The tracker's own assignment of ``record`` (before any correction)."""
    if record.tracker_assignment is None:
        return assignment(record.result)
    return {(f, d): t for f, d, t in record.tracker_assignment}


def replay(original: dict[Key, int], corrections: list[TrackCorrection]) -> dict[Key, int]:
    out = dict(original)
    for c in corrections:
        out = apply(out, (c.frame_index, c.detection_id), c.action, c.track_id, c.scope)
    return out


def _listed(assign: dict[Key, int]) -> list[tuple[int, str, int]]:
    return [(f, d, t) for (f, d), t in sorted(assign.items())]


# --- what follows the tracks ---------------------------------------------------


def rekey_poses(record: TrackPoseRecord, old: PlayerTracking, new: PlayerTracking) -> TrackPoseRecord:
    """The keypoints of ``old``'s tracks on ``new``'s: each detection's
    keypoints follow it to its new track, or to the untracked list."""
    detection_of = {(o.track_id, o.frame_index): o.detection.id for o in old.observations}
    points = {}
    for p in record.poses:
        d = p.detection_id or detection_of.get((p.track_id, p.frame_index))
        if d is not None:
            points[(p.frame_index, d)] = p.points
    for u in record.untracked:
        points[(u.frame_index, u.detection_id)] = u.points
    assign = assignment(new)
    poses = [TrackPose(track_id=t, frame_index=f, detection_id=d, points=points[(f, d)])
             for (f, d), t in sorted(assign.items(), key=lambda kv: (kv[0][0], kv[1])) if (f, d) in points]
    untracked = [DetectionPose(frame_index=f, detection_id=d, points=p)
                 for (f, d), p in sorted(points.items()) if (f, d) not in assign]
    return record.model_copy(update={"created_at": now_utc(), "poses": poses, "untracked": untracked})


def _follow(store: IncidentStore, record: PlayerTrackRecord, old: PlayerTracking) -> list[str]:
    """Re-key the teams and keypoints of ``old``'s tracks to ``record``'s,
    and work out the ground positions again. Returns what could not be
    done, for the user."""
    problems = []
    try:
        teams = store.get_track_teams(record.incident_id)
    except (IncidentNotFoundError, ValueError):
        teams = None
    if teams is not None and teams.tracks_created_at == record.created_at:
        try:
            result = rekey_tracks(teams.result, old, record.result)
            corrected = any(m.source == "corrected" for m in result.members)
            store.save_track_teams(teams.model_copy(update={
                "result": result, "created_at": now_utc(),
                "corrected_at": (teams.corrected_at or now_utc()) if corrected else None}))
        except Exception as exc:  # the tracks are saved; say what is missing
            problems.append(f"the teams could not follow the correction ({exc})")
    try:
        poses = store.get_track_poses(record.incident_id)
    except (IncidentNotFoundError, ValueError):
        poses = None
    if poses is not None and poses.tracks_created_at == record.created_at:
        store.save_track_poses(rekey_poses(poses, old, record.result))
        from .ground_positions import compute_track_positions

        try:
            compute_track_positions(store, record.incident_id)
        except LookupError:
            pass  # no camera track: worked out when asked for
        except Exception as exc:
            problems.append(f"the ground positions could not be worked out again ({exc})")
    return problems


# --- carried over to a new run ------------------------------------------------


def carry_corrections(earlier: PlayerTrackRecord | None, new: PlayerTracking
                      ) -> tuple[PlayerTracking, list[TrackCorrection], list[tuple[int, str, int]] | None, int]:
    """``new`` (a new run's tracks) with ``earlier``'s corrections made
    again; the corrections as made, the new tracker's own assignment (or
    ``None`` with no corrections) and how many were dropped."""
    if earlier is None or not earlier.corrections:
        return new, [], None, 0
    old_raw = rebuild(earlier.result, tracker_assignment(earlier))
    ids = dict(match_tracks(old_raw, new))
    original = assignment(new)
    assign = dict(original)
    fresh = next_track_id(original.values())
    people: dict[int, list] = {}
    for o in new.observations:
        people.setdefault(o.frame_index, []).append(o.detection)
    for u in new.untracked:
        people.setdefault(u.frame_index, []).append(u.detection)
    carried: list[TrackCorrection] = []
    lost = 0
    for c in earlier.corrections:
        here = people.get(c.frame_index, [])
        if not here:
            lost += 1
            continue
        overlap = iou(np.array([c.box.as_list()]), np.array([d.box.as_list() for d in here]))[0]
        best = int(np.argmax(overlap))
        if overlap[best] < CARRY_OVER_IOU:
            lost += 1
            continue
        detection = here[best]
        if c.action == "new":
            target = ids[c.track_id] = fresh
            fresh += 1
        elif c.action == "assign":
            target = ids.get(c.track_id)
            if target is None:
                lost += 1
                continue
        else:
            target = None
        key = (c.frame_index, detection.id)
        try:
            changed = apply(assign, key, c.action, target, c.scope)
        except CorrectionError:
            lost += 1
            continue
        carried.append(c.model_copy(update={"detection_id": detection.id, "box": detection.box,
                                            "track_id": target, "from_track_id": assign.get(key)}))
        assign = changed
    result = rebuild(new, assign)
    if lost:
        note = (f"{lost} earlier track correction{'s' if lost > 1 else ''} could not be matched to the new "
                f"tracks and {'were' if lost > 1 else 'was'} dropped.")
        result = result.model_copy(update={"warnings": [*result.warnings, note]})
    return result, carried, _listed(original), lost


# --- routes -------------------------------------------------------------------


def _store(request: Request) -> IncidentStore:
    return request.app.state.incident_store


def _record(request: Request, incident_id: str) -> PlayerTrackRecord:
    store = _store(request)
    try:
        store.get(incident_id)
    except IncidentNotFoundError:
        raise HTTPException(status.HTTP_404_NOT_FOUND, "Unknown incident id.") from None
    job = request.app.state.player_tracking.job(incident_id)
    if job is not None and job.running:
        raise HTTPException(status.HTTP_409_CONFLICT, "The people are being tracked; wait until it is done.")
    try:
        return store.get_player_tracks(incident_id)
    except (IncidentNotFoundError, ValueError):
        raise HTTPException(status.HTTP_404_NOT_FOUND,
                            "The people have not been tracked for this incident.") from None


def _save(store: IncidentStore, record: PlayerTrackRecord, assign: dict[Key, int], original: dict[Key, int],
          corrections: list[TrackCorrection]) -> PlayerTrackRecord:
    old = record.result
    new = rebuild(old, assign)
    saved = store.save_player_tracks(record.model_copy(update={
        "result": new, "corrections": corrections, "corrected_at": now_utc(),
        "tracker_assignment": _listed(original) if corrections else None}))
    problems = _follow(store, saved, old)
    if problems:
        note = "The tracks were corrected, but " + "; ".join(problems) + "."
        saved = saved.model_copy(update={"result": saved.result.model_copy(update={
            "warnings": [*saved.result.warnings, note]})})
    return saved


@router.post("/api/incidents/{incident_id}/player-tracks/corrections")
def correct_track(incident_id: str, body: TrackCorrectionRequest, request: Request) -> PlayerTrackRecord:
    """Put one detection on a track (see the module doc)."""
    with _LOCK:
        record = _record(request, incident_id)
        store = _store(request)
        original = tracker_assignment(record)
        current = assignment(record.result)
        key = (body.frame_index, body.detection_id)
        detection = next((o.detection for o in record.result.observations
                          if (o.frame_index, o.detection.id) == key), None)
        if detection is None:
            detection = next((u.detection for u in record.result.untracked
                              if (u.frame_index, u.detection.id) == key), None)
        if detection is None:
            raise HTTPException(status.HTTP_404_NOT_FOUND, "No such detection in that frame of the tracks.")
        target = body.track_id
        if body.action == "new":
            target = next_track_id(original.values(), current.values(),
                                   (c.track_id for c in record.corrections if c.track_id is not None))
        elif body.action == "assign" and target is None:
            raise HTTPException(status.HTTP_422_UNPROCESSABLE_ENTITY, "Say which track to put it on.")
        try:
            changed = apply(current, key, body.action, target, body.scope)
        except CorrectionError as exc:
            raise HTTPException(status.HTTP_409_CONFLICT, str(exc)) from None
        if changed == current:
            raise HTTPException(status.HTTP_409_CONFLICT, "That changes nothing: the detection is already there.")
        correction = TrackCorrection(frame_index=body.frame_index, detection_id=body.detection_id,
                                     box=detection.box, action=body.action, track_id=target, scope=body.scope,
                                     from_track_id=current.get(key), created_at=now_utc())
        return _save(store, record, changed, original, [*record.corrections, correction])


def _undo(request: Request, incident_id: str, keep: int | None) -> PlayerTrackRecord:
    with _LOCK:
        record = _record(request, incident_id)
        if not record.corrections:
            raise HTTPException(status.HTTP_409_CONFLICT, "The tracks have not been corrected.")
        corrections = record.corrections[:keep] if keep is not None else []
        original = tracker_assignment(record)
        try:
            assign = replay(original, corrections)
        except CorrectionError as exc:
            raise HTTPException(status.HTTP_409_CONFLICT, f"The corrections could not be made again: {exc}") from None
        return _save(_store(request), record, assign, original, corrections)


@router.delete("/api/incidents/{incident_id}/player-tracks/corrections/last")
def undo_last_correction(incident_id: str, request: Request) -> PlayerTrackRecord:
    return _undo(request, incident_id, -1)


@router.delete("/api/incidents/{incident_id}/player-tracks/corrections")
def undo_all_corrections(incident_id: str, request: Request) -> PlayerTrackRecord:
    return _undo(request, incident_id, None)

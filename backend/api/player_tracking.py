"""Player tracking routes: follow every person through the frames around an incident.

``POST /api/incidents/{id}/player-tracks`` starts detecting and tracking in
the background over ``before_s`` seconds before the incident frame to
``after_s`` after it, and returns at once; ``GET`` on the same path reports
progress, then the saved tracks (``player_tracks.json``). ``GET
.../player-tracks/record`` returns the saved tracks whatever the job's
state, and ``GET .../player-tracks/frames/{frame_index}`` one frame's
tracked people. The incident's source video must be open (``POST
/api/incidents/{id}/open``, then probed), since every frame is read from it.

When the incident has a camera track, its shot boundaries inside the window
are cuts: tracking starts afresh there, with new IDs, since a person cannot
be followed across a cut by motion alone.

While tracking, every other frame's people are described by clothing
colour, and at the end the tracks are put in two teams, with the help of
the second pass's embeddings (``backend.vision.teams.TrackColours``, saved as
``player_track_teams.json``; see ``teams`` for reading and correcting
them). Team corrections of an earlier run are carried over to the new
tracks that follow the same people, and so are the user's corrections of
which track a detection is on (``track_corrections``).

The finished tracks get a second pass by appearance
(``backend.vision.tracking.refine``): a re-identification network embeds
every other frame's people, and tracks broken where players overlapped are
joined (docs/experiments/tracking-occlusion.md). Without the trained head
(``models/reid/reid-head.npz``) the tracks are kept as the tracker made
them, with a warning.

The tracks also show who the incident's frame has besides those found in it: a
player merged into whoever they stand behind is put back (``put_back``).

Every tracked person's keypoints are estimated too
(``backend.vision.ground_positions``, saved as ``player_track_poses.json``)
and, when the incident has a camera track, their ground positions along
each track (``player_track_positions.json``; see ``ground_positions``).
"""

from __future__ import annotations

import threading
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, replace

from fastapi import APIRouter, Depends, HTTPException, Request, status

from backend.vision.calibration.camera_tracking import ReaderFrames
from backend.vision.detection import PlayerDetector
from backend.vision.ground_positions.observe import TrackPoses, both
from backend.vision.teams import TrackColours
from backend.vision.tracking import PlayerTracking, settings_for, source_frames, track_frames
from backend.vision.tracking.refine import APP_EMBED_EVERY, APP_REFINE
from backend.vision.video import FrameNotFoundError

from .detection_service import DetectionUnavailable
from .cached_models import CachedPeople, cached_looks, embedder_key, people_detector_key
from .gpu import bodies_aside, give_back
from .ground_position_models import DetectionPose, TrackPose, TrackPoseRecord
from .incident_models import IncidentRecord
from .incident_store import IncidentNotFoundError, IncidentStore, now_utc
from .jobs import JobCancelled
from .model_use import ModelUse
from .model_versions import of_looks, of_people
from .put_back import after_tracking
from .player_tracking_models import (
    PlayerTrackProgress,
    PlayerTrackRecord,
    PlayerTrackRequest,
    PlayerTrackStatus,
    TrackedFrameObservations,
)
from .stage_cache import NO_CACHE, StageCache
from .team_corrections import carry_tracks
from .track_corrections import carry_corrections
from .team_models import TrackTeamRecord
from .video_registry import VideoEntry, VideoNotFoundError, VideoRegistry

router = APIRouter(tags=["player tracking"])

#: Describe the people's clothing colours in every Nth tracked frame.
TEAM_COLOUR_EVERY = 2


def _detector_settings():
    """The app's detector without masks (tracking needs boxes only, and
    masks would double the time per frame) and without the closer look, which
    would make it five times as long."""
    from backend.vision.detection import default_settings

    return replace(default_settings(), masks=False, closer=None)


def _default_detector() -> PlayerDetector:
    from backend.vision.detection import RFDetrDetector

    return RFDetrDetector(_detector_settings())


def default_embedder():
    """The appearance embedder of the second pass: DINOv2 with the trained
    re-identification head."""
    from backend.vision.tracking.appearance import DEFAULT_HEAD, AppearanceSettings, Embedder

    if not DEFAULT_HEAD.is_file():
        raise FileNotFoundError(f"there is no re-identification head at {DEFAULT_HEAD} (train one with "
                                "python -m backend.vision.evaluation reid-train --build)")
    return Embedder(AppearanceSettings(head=DEFAULT_HEAD))


@dataclass
class _Job:
    progress: PlayerTrackProgress
    error: str | None = None
    running: bool = True
    #: Set to stop it at the next frame.
    stop: bool = False


class PlayerTrackingService:
    """Runs one tracking job at a time in the background and remembers each
    incident's latest job. ``detector`` makes the detector, loaded on the
    first job and kept."""

    def __init__(self, detector: Callable[[], PlayerDetector] | None = None, poses=None,
                 embedder: Callable | None = None, cache: StageCache = NO_CACHE) -> None:
        """``poses``: a ``ground_positions.PoseService`` to estimate the
        tracked people's keypoints with; ``None``: none are estimated.
        ``embedder`` makes the ``tracking.appearance.Embedder`` of the
        second pass, loaded on the first job and kept; ``None``: the tracks
        are not refined. ``cache`` keeps what the app's own models find in
        each frame: following the same seconds again, after a cut was found
        or a job was stopped, looks only at the frames not seen yet."""
        self._cache = cache
        self._factory = detector or _default_detector
        self._poses = poses
        self._detector: PlayerDetector | None = None
        self._embedder_factory = embedder
        self._embedder = None
        self._jobs: dict[str, _Job] = {}
        self._lock = threading.Lock()
        self._executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="player-track")

    def close(self) -> None:
        self._executor.shutdown(wait=False, cancel_futures=True)

    def release_models(self) -> list[str]:
        """Drop the loaded detector and appearance embedder when no tracking job is running, so another model can use
        the GPU memory; it is loaded again on next use. Returns what was
        dropped."""
        with self._lock:
            if any(j.running for j in self._jobs.values()):
                return []
            out = [n for n, m in (("tracking detector", self._detector), ("appearance embedder", self._embedder))
                   if m is not None]
            self._detector = None
            self._embedder = None
            return out

    def models(self) -> list[ModelUse]:
        return [*(of_people(_detector_settings()) if self._factory is _default_detector else []), *self._looks()]

    def _looks(self) -> list[ModelUse]:
        """The model the second pass tells people apart by."""
        from backend.vision.tracking.appearance import DEFAULT_HEAD

        return of_looks(DEFAULT_HEAD) if self._embedder_factory is default_embedder and DEFAULT_HEAD.is_file() else []

    def busy(self) -> str | None:
        """The incident one is running for."""
        with self._lock:
            return next((k for k, j in self._jobs.items() if j.running), None)

    def job(self, incident_id: str) -> _Job | None:
        with self._lock:
            return self._jobs.get(incident_id)

    def start(self, store: IncidentStore, incident: IncidentRecord, entry: VideoEntry,
              body: PlayerTrackRequest) -> _Job:
        with self._lock:
            job = self._jobs.get(incident.id)
            if job is not None and job.running:
                return job
            job = _Job(PlayerTrackProgress(done=0, total=1))
            self._jobs[incident.id] = job
        self._executor.submit(self._run, job, store, incident, entry, body)
        return job

    def _track_poses(self) -> tuple[TrackPoses | None, str | None]:
        if self._poses is None:
            return None, None
        from .ground_positions import PoseUnavailable

        try:
            self._poses.load()  # now: without keypoints there are tracks all the same
        except PoseUnavailable as exc:
            return None, str(exc)
        return TrackPoses(_Locked(self._poses)), None

    def _appearance(self) -> tuple[Callable | None, str | None]:
        """The second pass's embedding function, or why there is none."""
        if self._embedder_factory is None:
            return None, None
        if self._embedder is None:
            try:
                embedder = self._embedder_factory()
                embedder.load()
            except Exception as exc:  # missing head, package or download
                return None, f"The tracks were not refined by appearance: {exc}."
            self._embedder = embedder
            self._looks()  # which it is, while its file is the one loaded
        if self._cache.on and self._embedder_factory is default_embedder:
            key = embedder_key(self._embedder.settings)
            if key is not None:
                return cached_looks(self._cache, key, self._embedder.embed), None
        return self._embedder.embed, None

    def _remembering(self) -> PlayerDetector:
        """The detector, behind the cache when there is one."""
        if self._cache.on and self._factory is _default_detector:
            settings = _detector_settings()
            key = people_detector_key(settings)
            if key is not None:
                return CachedPeople(self._cache, key, self._load, uses_pitch=settings.kit_check is not None)
        return self._load()

    def detector(self) -> PlayerDetector:
        """The people detector (loaded on first use); shared with the pass
        scans."""
        return self._load()

    def _load(self) -> PlayerDetector:
        if self._detector is None:
            try:
                detector = self._factory()
                load = getattr(detector, "load", None)
                if load is not None:
                    load()
            except Exception as exc:  # missing package, download or checkpoint
                raise DetectionUnavailable(f"The detector could not be loaded: {exc}") from exc
            self._detector = detector
        return self._detector

    def _run(self, job: _Job, store: IncidentStore, incident: IncidentRecord, entry: VideoEntry,
             body: PlayerTrackRequest) -> None:
        try:
            source = ReaderFrames(entry.reader)
            centre = source.index.position_of(incident.timing.pts)
            fps = source.frame_rate or 25.0
            first = max(0, centre - int(round(body.before_s * fps)))
            last = min(len(source) - 1, centre + int(round(body.after_s * fps)))
            cuts = _cuts(store, incident.id, first, last)
            job.progress = PlayerTrackProgress(done=0, total=last - first + 1)

            def progress(done: int, total: int) -> None:
                if job.stop:
                    raise JobCancelled
                job.progress = PlayerTrackProgress(done=done, total=total)

            earlier = _stored(store, incident.id)
            colours = TrackColours(every=TEAM_COLOUR_EVERY)
            poses, pose_error = self._track_poses()
            embed, refine_note = self._appearance()
            result = track_frames(source_frames(source, first, last), self._remembering(), settings_for(body.tracker),
                                  fps, cuts=cuts or (), total=last - first + 1, progress=progress,
                                  observe=both(colours.observe, poses.observe if poses else None),
                                  refine=APP_REFINE if embed is not None else None, embed=embed,
                                  embed_every=APP_EMBED_EVERY, looked=colours.look)
            if refine_note:
                result = result.model_copy(update={"warnings": [*result.warnings, refine_note]})
            with store.people:
                result = after_tracking(store, incident.id, result, centre)
                result, carried, tracker_ids, _ = carry_corrections(earlier, result)
                record = store.save_player_tracks(PlayerTrackRecord(
                    incident_id=incident.id, created_at=now_utc(), video_id=entry.id, request=body,
                    incident_frame_index=centre, cuts=cuts, result=result, corrections=carried,
                    corrected_at=now_utc() if carried else None, tracker_assignment=tracker_ids,
                    models=self._looks() if embed is not None else []))
            try:
                store.save_track_teams(_track_teams(store, incident.id, colours, result, record.created_at,
                                                    earlier, fps))
            except Exception as exc:  # the tracks are saved; say what is missing
                job.error = f"The people were tracked, but their teams could not be found: {exc}"
            if poses is not None:
                try:
                    _save_poses(store, incident.id, poses, result, record.created_at,
                                self._poses.estimator().info)
                except Exception as exc:  # the tracks are saved; say what is missing
                    job.error = f"The people were tracked, but their keypoints could not be saved: {exc}"
            elif pose_error:
                job.error = f"The people were tracked, but not their keypoints: {pose_error}"
        except JobCancelled:
            job.error = "It was stopped."
        except DetectionUnavailable as exc:
            job.error = str(exc)
        except FrameNotFoundError:
            job.error = "The incident's frame is not in the opened video."
        except Exception as exc:  # report, never leave a job running forever
            job.error = f"Tracking failed: {exc}"
        finally:
            give_back()
            job.running = False


class _Locked:
    """The shared pose network, used under its service's lock."""

    def __init__(self, service) -> None:
        self._service = service

    def estimate(self, image_rgb, boxes):
        with self._service.lock:
            return self._service.estimator().estimate(image_rgb, boxes)


def _save_poses(store: IncidentStore, incident_id: str, poses: TrackPoses, tracking: PlayerTracking,
                created_at, pose_model) -> None:
    """Save the keypoints, then the ground positions if the camera is tracked."""
    from .ground_positions import compute_track_positions

    def rounded(p):
        return [(round(float(u), 2), round(float(v), 2), round(float(c), 3)) for u, v, c in p]

    store.save_track_poses(TrackPoseRecord(
        incident_id=incident_id, created_at=now_utc(), tracks_created_at=created_at,
        pose_model=pose_model, every=poses.every,
        poses=[TrackPose(track_id=t, frame_index=f, detection_id=d, points=rounded(p))
               for t, f, d, p in poses.of_observations(tracking)],
        untracked=[DetectionPose(frame_index=f, detection_id=d, points=rounded(p))
                   for f, d, p in poses.of_untracked(tracking)]))
    try:
        compute_track_positions(store, incident_id)
    except LookupError:
        pass  # no camera track yet: computed when asked for


def _track_teams(store: IncidentStore, incident_id: str, colours: TrackColours, tracking: PlayerTracking,
                 created_at, earlier: PlayerTrackRecord | None, fps: float = 25.0) -> TrackTeamRecord:
    """The new tracks in two teams, with the corrections of the earlier
    run's teams carried over to the tracks that follow the same people."""
    corrections: dict = {}
    teams: dict = {}
    lost = 0
    corrected_at = None
    if earlier is not None:
        try:
            before = store.get_track_teams(incident_id)
        except (IncidentNotFoundError, ValueError):
            before = None
        if before is not None and before.tracks_created_at == earlier.created_at:
            corrections, teams, lost = carry_tracks(before.result, earlier.result, tracking)
            corrected_at = before.corrected_at if corrections else None
    result = colours.classify_tracks(tracking, corrections, teams, fps)
    if lost:
        note = (f"{lost} earlier team correction{'s' if lost > 1 else ''} could not be matched to the new "
                f"tracks and {'were' if lost > 1 else 'was'} dropped.")
        result = result.model_copy(update={"warnings": [*result.warnings, note]})
    return TrackTeamRecord(incident_id=incident_id, created_at=now_utc(), tracks_created_at=created_at,
                           corrected_at=corrected_at, result=result)


def _cuts(store: IncidentStore, incident_id: str, first: int, last: int) -> list[int] | None:
    """First frames of new shots within ``first..last``, from the incident's
    camera track; ``None`` without one. A transition's frames belong to
    neither shot, so both its first frame and the next shot's start one."""
    try:
        track = store.get_camera_track(incident_id).track
    except (IncidentNotFoundError, ValueError):
        return None
    out = set()
    for b in track.boundaries:
        for frame in (b.last_frame + 1, b.first_frame):
            if first < frame <= last:
                out.add(frame)
    return sorted(out)


def _service(request: Request) -> PlayerTrackingService:
    return request.app.state.player_tracking


def _store(request: Request) -> IncidentStore:
    return request.app.state.incident_store


def _registry(request: Request) -> VideoRegistry:
    return request.app.state.video_registry


def _incident(request: Request, incident_id: str) -> IncidentRecord:
    try:
        return _store(request).get(incident_id)
    except IncidentNotFoundError:
        raise HTTPException(status.HTTP_404_NOT_FOUND, "Unknown incident id.") from None


def _stored(store: IncidentStore, incident_id: str) -> PlayerTrackRecord | None:
    try:
        return store.get_player_tracks(incident_id)
    except (IncidentNotFoundError, ValueError):
        return None


@router.post("/api/incidents/{incident_id}/player-tracks", status_code=status.HTTP_202_ACCEPTED,
             dependencies=[Depends(bodies_aside)])
def start_player_tracks(incident_id: str, body: PlayerTrackRequest, request: Request) -> PlayerTrackStatus:
    """Start detecting and tracking the people around the incident frame.
    Poll ``GET`` on the same path until it is done."""
    incident = _incident(request, incident_id)
    try:
        entry = _registry(request).get(body.video_id)
    except VideoNotFoundError:
        raise HTTPException(status.HTTP_409_CONFLICT, "Open the incident's video first.") from None
    if entry.status != "ready" or entry.reader is None:
        raise HTTPException(status.HTTP_409_CONFLICT, f"The video is {entry.status}; wait until it is ready.")
    if entry.id != incident.video.video_id:
        raise HTTPException(status.HTTP_409_CONFLICT, "That video is not the one the incident was taken from.")
    detection = request.app.state.detection.status()
    service = _service(request)
    if service._factory is _default_detector and not detection.available:
        raise HTTPException(status.HTTP_503_SERVICE_UNAVAILABLE, detection.message or "Detection is unavailable.")
    job = service.start(_store(request), incident, entry, body)
    return PlayerTrackStatus(state="running" if job.running else "failed", progress=job.progress, error=job.error)


@router.get("/api/incidents/{incident_id}/player-tracks")
def player_tracks_status(incident_id: str, request: Request) -> PlayerTrackStatus:
    _incident(request, incident_id)
    job = _service(request).job(incident_id)
    if job is not None and job.running:
        return PlayerTrackStatus(state="running", progress=job.progress)
    record = _stored(_store(request), incident_id)
    if job is not None and job.error is not None:
        return PlayerTrackStatus(state="failed", error=job.error, record=record)
    if record is None:
        return PlayerTrackStatus(state="none")
    return PlayerTrackStatus(state="done", record=record)


@router.get("/api/incidents/{incident_id}/player-tracks/record")
def player_tracks_record(incident_id: str, request: Request) -> PlayerTrackRecord:
    _incident(request, incident_id)
    record = _stored(_store(request), incident_id)
    if record is None:
        raise HTTPException(status.HTTP_404_NOT_FOUND, "The people have not been tracked for this incident.")
    return record


@router.get("/api/incidents/{incident_id}/player-tracks/frames/{frame_index}")
def player_tracks_frame(incident_id: str, frame_index: int, request: Request) -> TrackedFrameObservations:
    """The tracked people in one frame, with their tracks."""
    _incident(request, incident_id)
    record = _stored(_store(request), incident_id)
    if record is None:
        raise HTTPException(status.HTTP_404_NOT_FOUND, "The people have not been tracked for this incident.")
    frame = next((f for f in record.result.frames if f.frame_index == frame_index), None)
    if frame is None:
        raise HTTPException(status.HTTP_404_NOT_FOUND, "This frame is outside the tracked window.")
    observations = record.result.at(frame_index)
    ids = {o.track_id for o in observations}
    return TrackedFrameObservations(frame_index=frame.frame_index, pts=frame.pts, time_s=frame.time_s,
                                    observations=observations,
                                    tracks=[t for t in record.result.tracks if t.track_id in ids])

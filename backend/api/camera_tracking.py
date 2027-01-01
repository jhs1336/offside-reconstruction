"""Camera tracking routes: follow the camera through the incident's shot.

``POST /api/incidents/{id}/camera-track`` starts tracking in the background
and returns at once; ``GET`` on the same path reports progress, then the
saved track. The incident's source video must be open (``POST
/api/incidents/{id}/open``, then probed), since every frame around the
incident is read from it. ``GET .../camera-track/frames/{pts}`` draws the
pitch through one tracked frame's camera.

Tracking needs the automatic calibration's model for its keyframes. When
the incident has a saved calibration, it is the first keyframe and is never
overruled, unless ``use_saved`` is off: the track then rests on the frames
around it alone, and can start a new calibration of the incident frame
(``incident_track_start``). Only the continuous shot around the incident is tracked for
now; frames across a cut are reported but not tracked.
"""

from __future__ import annotations

import threading
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING

import numpy as np
from fastapi import APIRouter, Depends, HTTPException, Request, status

from backend.vision.calibration import PitchDimensions
from backend.vision.calibration.camera_tracking import (
    KeyframeCalibration,
    KeyframeSettings,
    ReaderFrames,
    TrackingSettings,
    camera_at,
    ground_start,
    holds_firmly,
    keyframe_from_mapping,
    track_incident,
)
from backend.vision.calibration.camera_tracking.draw import frame_overlay
from backend.vision.calibration.camera_tracking.keyframes import KeyframeCalibrator
from backend.vision.calibration.camera_tracking.models import CameraTrack, TrackedFrame
from backend.vision.video import FrameNotFoundError

from .automatic_calibration import AutomaticCalibrationUnavailable
from .cached_models import cached_motion
from .calibration_models import CalibrationRecord
from .camera_tracking_models import (
    CameraTrackProgress,
    CameraTrackRecord,
    CameraTrackRequest,
    CameraTrackStatus,
    TrackedFrameView,
)
from .field_settings import line_filter_for, pitch_for
from .gpu import bodies_aside, give_back
from .incident_models import IncidentRecord
from .incident_store import IncidentNotFoundError, IncidentStore, now_utc
from .jobs import JobCancelled
from .model_use import ModelUse
from .stage_cache import NO_CACHE, StageCache
from .video_registry import VideoEntry, VideoNotFoundError, VideoRegistry

if TYPE_CHECKING:
    from backend.vision.calibration.hybrid_calibration.calibrator import ShotView

router = APIRouter(tags=["camera tracking"])


def saved_keyframe(record: CalibrationRecord) -> KeyframeCalibration:
    """The incident's saved calibration as the track's first keyframe."""
    return keyframe_from_mapping(record.homography_pitch_to_image, record.lens_k, record.frame.width,
                                 record.frame.height, record.dimensions, record.camera,
                                 lens_measured=record.method == "automatic")


@dataclass
class _Job:
    progress: CameraTrackProgress
    error: str | None = None
    running: bool = True
    #: Set to stop it at the next frame.
    stop: bool = False


class CameraTrackingService:
    """Runs one track at a time in the background and remembers each
    incident's latest job. ``calibrator`` makes the keyframe calibrator
    (default: the automatic calibration service's)."""

    def __init__(self, calibrator: Callable[[], KeyframeCalibrator] | None = None, cache: StageCache = NO_CACHE) -> None:
        """``cache`` keeps how the camera moved: following it again from
        another pitch does not measure that again."""
        self._cache = cache
        self._calibrator = calibrator
        self._jobs: dict[str, _Job] = {}
        self._lock = threading.Lock()
        self._executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="camera-track")

    def close(self) -> None:
        self._executor.shutdown(wait=False, cancel_futures=True)

    def busy(self) -> str | None:
        """The incident one is running for."""
        with self._lock:
            return next((k for k, j in self._jobs.items() if j.running), None)

    def job(self, incident_id: str) -> _Job | None:
        with self._lock:
            return self._jobs.get(incident_id)

    def start(self, store: IncidentStore, incident: IncidentRecord, entry: VideoEntry, body: CameraTrackRequest,
              calibrator: Callable[[], KeyframeCalibrator], models: list[ModelUse] | None = None) -> _Job:
        with self._lock:
            job = self._jobs.get(incident.id)
            if job is not None and job.running:
                return job
            job = _Job(CameraTrackProgress(stage="queued", done=0, total=1))
            self._jobs[incident.id] = job
        self._executor.submit(self._run, job, store, incident, entry, body, self._calibrator or calibrator,
                              models or [])
        return job

    def _run(self, job: _Job, store: IncidentStore, incident: IncidentRecord, entry: VideoEntry,
             body: CameraTrackRequest, calibrator: Callable[[], KeyframeCalibrator], models: list[ModelUse]) -> None:
        def progress(stage: str, done: int, total: int) -> None:
            if job.stop:
                raise JobCancelled
            job.progress = CameraTrackProgress(stage=stage, done=done, total=total)

        try:
            try:
                saved_record = store.get_calibration(incident.id)
            except (IncidentNotFoundError, ValueError):
                saved_record = None
            saved = None if saved_record is None or not body.use_saved else saved_keyframe(saved_record)
            source = ReaderFrames(entry.reader)
            frame = source.index.position_of(incident.timing.pts)
            settings = TrackingSettings(before_s=body.before_s, after_s=body.after_s,
                                        keyframes=replace(KeyframeSettings(), interval_s=body.keyframe_interval_s))
            scan = cached_motion(self._cache, entry.id, entry.path.stat().st_mtime_ns) if self._cache.on else None
            track = track_incident(source, frame, calibrator(), settings, saved, progress, scan)
            store.save_camera_track(CameraTrackRecord(
                incident_id=incident.id, created_at=now_utc(), video_id=entry.id, request=body,
                calibration_updated_at=None if saved_record is None else saved_record.updated_at, track=track,
                models=models))
        except JobCancelled:
            job.error = "It was stopped."
        except AutomaticCalibrationUnavailable as exc:
            job.error = str(exc)
        except FrameNotFoundError:
            job.error = "The incident's frame is not in the opened video."
        except Exception as exc:  # report, never leave a job running forever
            job.error = f"Tracking failed: {exc}"
        finally:
            give_back()
            job.running = False


def _service(request: Request) -> CameraTrackingService:
    return request.app.state.camera_tracking


def _store(request: Request) -> IncidentStore:
    return request.app.state.incident_store


def _registry(request: Request) -> VideoRegistry:
    return request.app.state.video_registry


def _incident(request: Request, incident_id: str) -> IncidentRecord:
    try:
        return _store(request).get(incident_id)
    except IncidentNotFoundError:
        raise HTTPException(status.HTTP_404_NOT_FOUND, "Unknown incident id.") from None


def _stored(store: IncidentStore, incident_id: str) -> CameraTrackRecord | None:
    try:
        return store.get_camera_track(incident_id)
    except (IncidentNotFoundError, ValueError):
        return None


def _stale(store: IncidentStore, record: CameraTrackRecord) -> bool:
    try:
        calibration = store.get_calibration(record.incident_id)
    except (IncidentNotFoundError, ValueError):
        return record.calibration_updated_at is not None
    return calibration.updated_at != record.calibration_updated_at


def _independent_track(store: IncidentStore, incident: IncidentRecord) -> tuple[CameraTrack, TrackedFrame] | None:
    """The incident's camera track and its incident frame; ``None`` unless
    the track can be trusted there as evidence of its own:

    - it is the latest track of this incident's video, and not stale (the
      saved calibration has not changed since);
    - it found a camera, and the incident frame is in it;
    - the incident frame was not anchored by the saved calibration, since
      the track would then only repeat it rather than add other frames'
      evidence.
    """
    record = _stored(store, incident.id)
    if record is None or record.video_id != incident.video.video_id or _stale(store, record):
        return None
    track = record.track
    if track.status != "ok" or track.position_m is None or track.incident_frame is None:
        return None
    frame = track.frame(track.incident_frame)
    if frame is None:
        return None
    anchor = next((k for k in track.keyframes if k.index == track.incident_frame), None)
    if anchor is not None and anchor.source == "saved":
        return None
    return track, frame


def incident_track_start(store: IncidentStore, incident: IncidentRecord, dims: PitchDimensions
                         ) -> np.ndarray | None:
    """Where the incident's camera track puts the pitch in the incident
    frame (pitch to undistorted image, for ``dims``), as a start for
    calibrating that frame; ``None`` without a track to trust there
    (``_independent_track``)."""
    found = _independent_track(store, incident)
    return None if found is None else ground_start(*found, dims)


def incident_shot_view(store: IncidentStore, incident: IncidentRecord) -> ShotView | None:
    """Where the camera fitted to the painted lines of the whole shot sees
    the pitch in the incident frame; ``None`` without such a track, or when
    it was not fitted to lines (one from before that was done)."""
    from backend.vision.calibration.hybrid_calibration.calibrator import ShotView

    found = _independent_track(store, incident)
    if found is None or found[0].lines is None or found[0].dimensions is None:
        return None
    track, frame = found
    camera = camera_at(track, frame)
    spread = float(np.linalg.norm(track.position_sigma_m)) if track.position_sigma_m is not None else 1.0
    return ShotView(camera.ground_homography(), camera.lens_k, track.dimensions, track.position_m, max(spread, 0.1),
                    firm=holds_firmly(track, frame))


@router.post("/api/incidents/{incident_id}/camera-track", status_code=status.HTTP_202_ACCEPTED,
             dependencies=[Depends(bodies_aside)])
def start_camera_track(incident_id: str, body: CameraTrackRequest, request: Request) -> CameraTrackStatus:
    """Start tracking the camera through the incident's shot. Poll ``GET``
    on the same path until it is done."""
    incident = _incident(request, incident_id)
    try:
        entry = _registry(request).get(body.video_id)
    except VideoNotFoundError:
        raise HTTPException(status.HTTP_409_CONFLICT, "Open the incident's video first.") from None
    if entry.status != "ready" or entry.reader is None:
        raise HTTPException(status.HTTP_409_CONFLICT, f"The video is {entry.status}; wait until it is ready.")
    if entry.id != incident.video.video_id:
        raise HTTPException(status.HTTP_409_CONFLICT,
                            "That video is not the one the incident was taken from.")
    automatic = request.app.state.automatic_calibration
    service = _service(request)
    if service._calibrator is None and not automatic.status().available:
        raise HTTPException(status.HTTP_503_SERVICE_UNAVAILABLE,
                            automatic.status().message or "Automatic calibration is unavailable.")
    # The video's settings: line colours, and a known pitch size (held in
    # every keyframe).
    line_filter = line_filter_for(request, incident)
    known, size = pitch_for(request, incident, PitchDimensions())
    known_size = (not size.length, not size.width)
    job = service.start(_store(request), incident, entry, body,
                        lambda: automatic.keyframe_calibrator(line_filter, known, known_size),
                        getattr(automatic, "models", list)())
    return CameraTrackStatus(state="running" if job.running else "failed", progress=job.progress, error=job.error,
                             record=_stored(_store(request), incident_id))


@router.get("/api/incidents/{incident_id}/camera-track")
def camera_track_status(incident_id: str, request: Request) -> CameraTrackStatus:
    _incident(request, incident_id)
    store = _store(request)
    job = _service(request).job(incident_id)
    record = _stored(store, incident_id)
    stale = record is not None and _stale(store, record)
    if job is not None and job.running:
        return CameraTrackStatus(state="running", progress=job.progress, record=record, stale=stale)
    if job is not None and job.error is not None:
        return CameraTrackStatus(state="failed", error=job.error, record=record, stale=stale)
    if record is None:
        return CameraTrackStatus(state="none")
    return CameraTrackStatus(state="done", record=record, stale=stale)


@router.get("/api/incidents/{incident_id}/camera-track/frames/{pts}")
def camera_track_frame(incident_id: str, pts: int, request: Request) -> TrackedFrameView:
    """One tracked frame, with the pitch drawn through its camera."""
    _incident(request, incident_id)
    record = _stored(_store(request), incident_id)
    if record is None or record.track.status != "ok":
        raise HTTPException(status.HTTP_404_NOT_FOUND, "The camera has not been tracked for this incident.")
    frame = next((f for f in record.track.frames if f.pts == pts), None)
    if frame is None:
        raise HTTPException(status.HTTP_404_NOT_FOUND, "This frame is outside the tracked shot.")
    markings, landmarks, goals = frame_overlay(record.track, frame)
    return TrackedFrameView(frame=frame, markings=markings, landmarks=landmarks, goal_frames=goals)

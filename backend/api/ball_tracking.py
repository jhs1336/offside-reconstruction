"""Ball tracking routes: follow the ball through the frames around an incident.

``POST /api/incidents/{id}/ball-track`` starts detecting and tracking the
ball in the background over ``before_s`` seconds before the incident frame
to ``after_s`` after it, and returns at once; ``GET`` on the same path
reports progress, then the saved track (``ball_track.json``). ``GET
.../ball-track/record`` returns the saved track whatever the job's state,
and ``GET .../ball-track/frames/{frame_index}`` one frame's ball: the
tracker's point (detected, flow, interpolated or predicted) and the
detector's candidates. The incident's source video must be open.

The ball detector is the ball heatmap network (``backend.vision.ball.heatmap``)
when its weights are installed, else the role detector's ball class, with
a warning (docs/experiments/ball-detection.md). When the incident has a
camera track its cuts end the ball's segments, and when the people have
been tracked their boxes are left out of the camera-motion estimate.

Where the ball is not clearly seen at the incident, the role detector looks for
it too in the frames nearest it, on tiles (``ball.pipeline.SecondLook``): it
finds more of the balls at someone's feet. It takes about 0.2 s a frame, and
loading, so only there and only then.
"""

from __future__ import annotations

import logging
import threading
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass

import numpy as np
from fastapi import APIRouter, Depends, HTTPException, Request, status

from backend.vision.ball.detector import BallDetector
from backend.vision.ball.pipeline import SecondLook, track_ball
from backend.vision.calibration.camera_tracking import ReaderFrames
from backend.vision.tracking import source_frames
from backend.vision.video import FrameNotFoundError

from .ball_tracking_models import BallFrame, BallTrackProgress, BallTrackRecord, BallTrackRequest, BallTrackStatus
from .cached_models import CachedBall, ball_detector_key
from .gpu import bodies_aside, give_back
from .incident_models import IncidentRecord
from .incident_store import IncidentNotFoundError, IncidentStore, now_utc
from .jobs import JobCancelled
from .model_use import ModelUse
from .model_versions import ball_installed, of_ball
from .player_tracking import _cuts
from .stage_cache import NO_CACHE, StageCache
from .video_registry import VideoEntry, VideoNotFoundError, VideoRegistry

router = APIRouter(tags=["ball tracking"])

FALLBACK_WARNING = ("The ball detector's weights are not installed (models/ball/ball-heatmap.pt), so the role "
                    "detector's ball class was used; it finds fewer balls (docs/experiments/ball-detection.md).")


log = logging.getLogger(__name__)


class BallDetectorUnavailable(RuntimeError):
    pass


def default_ball_detector() -> tuple[BallDetector, float | None, str | None]:
    """The ball heatmap network when installed, else the role detector's
    ball class: the detector, its display threshold and a warning."""
    from backend.vision.ball.heatmap import DEFAULT_CHECKPOINT, HeatmapBallDetector

    if DEFAULT_CHECKPOINT.is_file():
        detector = HeatmapBallDetector(DEFAULT_CHECKPOINT)
        detector.load()
        return detector, detector.record.get("threshold"), None
    from backend.vision.ball.detector import RFDetrBallDetector, RFDetrBallSettings
    from backend.vision.detection.detector import role_checkpoint

    checkpoint = role_checkpoint()
    if checkpoint is None:
        raise BallDetectorUnavailable("No ball detector is installed.")
    import json

    record = json.loads(checkpoint.with_suffix(".json").read_text(encoding="utf-8"))
    detector = RFDetrBallDetector(RFDetrBallSettings(variant=record["variant"], weights=str(checkpoint),
                                                     shape=tuple(record["shape"]) if record.get("shape") else None))
    detector.load()
    return detector, (record.get("thresholds") or {}).get("ball"), FALLBACK_WARNING


def second_ball_detector() -> BallDetector | None:
    """The role detector's ball class on tiles; ``None`` when it is not
    installed. The ball is followed without it when it cannot be loaded."""
    import json

    from backend.vision.ball.detector import RFDetrBallDetector, RFDetrBallSettings
    from backend.vision.detection.detector import role_checkpoint

    checkpoint = role_checkpoint()
    if checkpoint is None:
        return None
    try:
        record = json.loads(checkpoint.with_suffix(".json").read_text(encoding="utf-8"))
        detector = RFDetrBallDetector(RFDetrBallSettings(
            variant=record["variant"], weights=str(checkpoint),
            shape=tuple(record["shape"]) if record.get("shape") else None, tiles=(2, 2)))
        detector.load()
        return detector
    except Exception as exc:  # missing package, unreadable weights
        log.warning("The second look for the ball is left out: %s", exc)
        return None


@dataclass
class _Job:
    progress: BallTrackProgress
    running: bool = True
    error: str | None = None
    #: Set to stop it at the next frame.
    stop: bool = False


class BallTrackingService:
    """One ball-tracking job at a time in the background; the detector is
    made on the first job and kept."""

    def __init__(self, detector: Callable[[], tuple[BallDetector, float | None, str | None]] | None = None,
                 cache: StageCache = NO_CACHE) -> None:
        """``cache`` keeps what the app's own detector finds in each frame."""
        self._cache = cache
        self._factory = detector or default_ball_detector
        self._detector: tuple[BallDetector, float | None, str | None] | None = None
        self._second: BallDetector | None = None
        self._jobs: dict[str, _Job] = {}
        self._lock = threading.Lock()
        self._executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="ball-track")

    def close(self) -> None:
        self._executor.shutdown(wait=False, cancel_futures=True)

    def release_models(self) -> list[str]:
        """Drop the loaded ball detector when no ball-tracking job is running, so another model can use
        the GPU memory; it is loaded again on next use. Returns what was
        dropped."""
        with self._lock:
            if self._detector is None or any(j.running for j in self._jobs.values()):
                return []
            self._detector = self._second = None
            return ["ball detector"]

    def models(self) -> list[ModelUse]:
        return ball_installed() if self._factory is default_ball_detector else []

    def busy(self) -> str | None:
        """The incident one is running for."""
        with self._lock:
            return next((k for k, j in self._jobs.items() if j.running), None)

    def job(self, incident_id: str) -> _Job | None:
        with self._lock:
            return self._jobs.get(incident_id)

    def start(self, store: IncidentStore, incident: IncidentRecord, entry: VideoEntry,
              body: BallTrackRequest) -> _Job:
        with self._lock:
            job = self._jobs.get(incident.id)
            if job is not None and job.running:
                return job
            job = _Job(BallTrackProgress(done=0, total=1))
            self._jobs[incident.id] = job
        self._executor.submit(self._run, job, store, incident, entry, body)
        return job

    def detector(self) -> tuple[BallDetector, float | None, str | None]:
        """The ball detector (loaded on first use), its display threshold
        and a warning; shared with the pass scans."""
        return self._load()

    def _load(self) -> tuple[BallDetector, float | None, str | None]:
        if self._detector is None:
            try:
                self._detector = self._factory()
            except Exception as exc:  # missing package or weights
                raise BallDetectorUnavailable(f"The ball detector could not be loaded: {exc}") from exc
            of_ball(self._detector[0])  # which it is, while its file is the one loaded
        return self._detector

    def _looks_twice(self, first: BallDetector) -> bool:
        """Beside the app's own ball network only: without that one, the role
        detector is the first already."""
        from backend.vision.ball.heatmap import HeatmapBallDetector

        return self._factory is default_ball_detector and isinstance(first, HeatmapBallDetector)

    def _second_look(self) -> BallDetector | None:
        if self._second is None:
            self._second = second_ball_detector()
        if self._second is None or not self._cache.on:
            return self._second
        key = ball_detector_key(self._second)
        return self._second if key is None else CachedBall(self._cache, key, self._second)

    def _run(self, job: _Job, store: IncidentStore, incident: IncidentRecord, entry: VideoEntry,
             body: BallTrackRequest) -> None:
        try:
            source = ReaderFrames(entry.reader)
            centre = source.index.position_of(incident.timing.pts)
            fps = source.frame_rate or 25.0
            first = max(0, centre - int(round(body.before_s * fps)))
            last = min(len(source) - 1, centre + int(round(body.after_s * fps)))
            cuts = _cuts(store, incident.id, first, last)
            people = _people(store, incident.id)
            job.progress = BallTrackProgress(done=0, total=last - first + 1)

            def progress(done: int, total: int) -> None:
                if job.stop:
                    raise JobCancelled
                job.progress = BallTrackProgress(done=done, total=total)

            detector, threshold, warning = self._load()
            models = of_ball(detector)
            looks_twice = self._looks_twice(detector)
            if self._cache.on and self._factory is default_ball_detector:
                key = ball_detector_key(detector)
                if key is not None:
                    detector = CachedBall(self._cache, key, detector)
            result = track_ball(source_frames(source, first, last), detector, fps=fps, cuts=cuts or (),
                                people=people, total=last - first + 1, progress=progress, threshold=threshold,
                                second=SecondLook(self._second_look, centre, source.image) if looks_twice else None)
            if warning:
                result = result.model_copy(update={"warnings": [warning, *result.warnings]})
            store.save_ball_track(BallTrackRecord(
                incident_id=incident.id, created_at=now_utc(), video_id=entry.id, request=body,
                incident_frame_index=centre, cuts=cuts, people_masked=people is not None, result=result,
                models=models))
        except JobCancelled:
            job.error = "It was stopped."
        except BallDetectorUnavailable as exc:
            job.error = str(exc)
        except FrameNotFoundError:
            job.error = "The incident's frame is not in the opened video."
        except Exception as exc:  # report, never leave a job running forever
            job.error = f"Ball tracking failed: {exc}"
        finally:
            give_back()
            job.running = False


def _people(store: IncidentStore, incident_id: str) -> dict[int, np.ndarray] | None:
    """Each tracked frame's people boxes, from the player tracks if any."""
    try:
        record = store.get_player_tracks(incident_id)
    except (IncidentNotFoundError, ValueError):
        return None
    out: dict[int, list[list[float]]] = {}
    for o in record.result.observations:
        out.setdefault(o.frame_index, []).append(o.detection.box.as_list())
    for u in record.result.untracked:
        out.setdefault(u.frame_index, []).append(u.detection.box.as_list())
    return {k: np.array(v, float) for k, v in out.items()}


def _service(request: Request) -> BallTrackingService:
    return request.app.state.ball_tracking


def _store(request: Request) -> IncidentStore:
    return request.app.state.incident_store


def _registry(request: Request) -> VideoRegistry:
    return request.app.state.video_registry


def _incident(request: Request, incident_id: str) -> IncidentRecord:
    try:
        return _store(request).get(incident_id)
    except IncidentNotFoundError:
        raise HTTPException(status.HTTP_404_NOT_FOUND, "Unknown incident id.") from None


def _stored(store: IncidentStore, incident_id: str) -> BallTrackRecord | None:
    try:
        return store.get_ball_track(incident_id)
    except (IncidentNotFoundError, ValueError):
        return None


@router.post("/api/incidents/{incident_id}/ball-track", status_code=status.HTTP_202_ACCEPTED,
             dependencies=[Depends(bodies_aside)])
def start_ball_track(incident_id: str, body: BallTrackRequest, request: Request) -> BallTrackStatus:
    """Start detecting and tracking the ball around the incident frame.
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
    job = _service(request).start(_store(request), incident, entry, body)
    return BallTrackStatus(state="running" if job.running else "failed", progress=job.progress, error=job.error)


@router.get("/api/incidents/{incident_id}/ball-track")
def ball_track_status(incident_id: str, request: Request) -> BallTrackStatus:
    _incident(request, incident_id)
    job = _service(request).job(incident_id)
    if job is not None and job.running:
        return BallTrackStatus(state="running", progress=job.progress)
    record = _stored(_store(request), incident_id)
    if job is not None and job.error is not None:
        return BallTrackStatus(state="failed", error=job.error, record=record)
    if record is None:
        return BallTrackStatus(state="none")
    return BallTrackStatus(state="done", record=record)


@router.get("/api/incidents/{incident_id}/ball-track/record")
def ball_track_record(incident_id: str, request: Request) -> BallTrackRecord:
    _incident(request, incident_id)
    record = _stored(_store(request), incident_id)
    if record is None:
        raise HTTPException(status.HTTP_404_NOT_FOUND, "The ball has not been tracked for this incident.")
    return record


@router.get("/api/incidents/{incident_id}/ball-track/frames/{frame_index}")
def ball_track_frame(incident_id: str, frame_index: int, request: Request) -> BallFrame:
    """The ball in one frame: the tracker's point and the candidates."""
    _incident(request, incident_id)
    record = _stored(_store(request), incident_id)
    if record is None:
        raise HTTPException(status.HTTP_404_NOT_FOUND, "The ball has not been tracked for this incident.")
    result = record.result
    if not result.first_frame_index <= frame_index <= result.last_frame_index:
        raise HTTPException(status.HTTP_404_NOT_FOUND, "This frame is outside the tracked window.")
    candidates = next((f for f in result.frames if f.frame_index == frame_index), None)
    return BallFrame(frame_index=frame_index, point=result.at(frame_index), candidates=candidates)

"""Pass-scan routes: find every touch of the ball in a whole video, or in a
stretch of it, before any incident exists (``backend.vision.passes``), and
which of them are passes: who played each, whom it was likely for, and the
ball's way there.

- ``POST /api/videos/{video_id}/pass-scans`` starts a scan of the stretch
  between ``start_pts`` and ``end_pts`` (both omitted: the whole video) in
  the background and returns at once;
- ``GET /api/videos/{video_id}/pass-scans``: the video's scans, newest
  first, with their state and progress;
- ``GET .../pass-scans/{scan_id}``: one scan with every touch found so far
  (in time order) and the passes among them, however far it has got;
- ``POST .../pass-scans/{scan_id}/stop`` stops it after the frame being
  processed (the chunks done are kept); ``POST .../resume`` carries on from
  the first chunk not done;
- ``DELETE .../pass-scans/{scan_id}``.

The video must be open (``POST /api/videos``). A scan reads its frames
through its own reader and a small cache of its own, so it does not push
out the frames being looked at. Touches are suggestions: the user steps
through the frames around one and creates an incident at the frame they
choose (``POST /api/incidents`` with ``candidate``).
"""

from __future__ import annotations

import statistics
import threading
import time
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass, field

from fastapi import APIRouter, Depends, HTTPException, Request, status

from backend.vision.calibration.camera_tracking import ReaderFrames
from backend.vision.passes.models import PassRecord, ScanChunk
from backend.vision.passes.pipeline import ScanSettings, chunks, scan_chunk
from backend.vision.passes.refine import default_frame_model
from backend.vision.passes.scoring import default_model
from backend.vision.passes.spotter import Spotter, SpotterUnavailable, release_shared
from backend.vision.video import FrameCache, FrameReader

from .features import check_search_length
from .gpu import bodies_aside, give_back
from .incident_store import now_utc
from .pass_scan_models import (
    DeleteScanResult,
    PassScanList,
    PassScanProgress,
    PassScanRecord,
    PassScanRequest,
    PassScanStatus,
    PassScanSummary,
    ScanState,
)
from .video_registry import VideoEntry, VideoNotFoundError, VideoRegistry
from .video_store import ScanNotFoundError, VideoStore, new_scan_id

router = APIRouter(prefix="/api/videos", tags=["pass scans"])

#: The scan's own frame cache (bytes): a few frames for the ball detector's
#: neighbours and the camera scan.
SCAN_CACHE_BYTES = 96 * 1024 * 1024


class _Stopped(Exception):
    pass


class _ChunkShare:
    """How much of a chunk is done, from what ``scan_chunk`` reports. The
    chunk's actions come first (the cuts are looked for beside them), then each
    stretch between close-ups: its ball, people and passes. How long each takes
    was measured on ten seconds of broadcast."""

    ACTIONS = 0.15
    #: Where each part of a stretch starts, and how much of it that is.
    PARTS = {"ball": (0.0, 0.60), "people": (0.60, 0.30), "passes": (0.90, 0.10)}

    def __init__(self) -> None:
        self._stage = ""
        #: The chunk's frames before this stretch, and to where the ball is followed (shares).
        self._from = self._to = 0.0

    def at(self, stage: str, done: int, total: int) -> float:
        part = done / total if total > 0 else 1.0
        if stage == "actions":
            return self.ACTIONS * part
        start, size = self.PARTS[stage]
        if stage == "ball":
            if self._stage not in ("ball", ""):
                self._from = self._to
            self._to = part
            part = 1.0
        self._stage = stage
        within = self._from + (self._to - self._from) * (start + size * part)
        return self.ACTIONS + (1 - self.ACTIONS) * within


@dataclass
class _Job:
    progress: PassScanProgress
    state: ScanState = "running"
    error: str | None = None
    stop: bool = False
    chunk_seconds: list[float] = field(default_factory=list)

    def view(self) -> _JobView:
        return _JobView(self.state, self.progress, self.error)


@dataclass(frozen=True)
class _JobView:
    """A job's state at one moment. Taken before the scan's files are
    read: the worker saves them before it changes state, so the files are
    then never older than the state."""

    state: ScanState
    progress: PassScanProgress
    error: str | None


class PassScanService:
    """One scan at a time in the background. ``ball_detector`` gives the
    ball detector, its threshold and a warning (as
    ``ball_tracking.default_ball_detector``); ``player_detector`` the
    people detector; ``poses`` the ``PoseService``; ``spotter`` the
    ball-action spotter (``passes.spotter.shared_spotter``: optional, it
    raises ``SpotterUnavailable`` when it cannot run); each loaded on first
    use and shared with the other jobs."""

    def __init__(self, ball_detector: Callable[[], tuple] | None = None,
                 player_detector: Callable[[], object] | None = None, poses=None,
                 settings: ScanSettings | None = None, spotter: Callable[[], Spotter] | None = None) -> None:
        self._ball = ball_detector
        self._players = player_detector
        self._poses = poses
        self._spotter = spotter
        self.settings = settings or ScanSettings()
        self._jobs: dict[str, _Job] = {}
        self._lock = threading.Lock()
        self._executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="pass-scan")

    def close(self) -> None:
        for job in self._jobs.values():
            job.stop = True
        self._executor.shutdown(wait=False, cancel_futures=True)

    def job(self, scan_id: str) -> _Job | None:
        with self._lock:
            return self._jobs.get(scan_id)

    def views(self) -> dict[str, _JobView]:
        """Every job's state now, by scan ID."""
        with self._lock:
            return {k: j.view() for k, j in self._jobs.items()}

    def busy(self) -> str | None:
        with self._lock:
            return next((k for k, j in self._jobs.items() if j.state in ("running", "stopping")), None)

    def release_models(self) -> list[str]:
        """Drop the ball-action spotter when no scan is running, so another
        model can use the GPU memory. (The detectors and the pose network
        belong to the services they are shared with.)"""
        return [] if self.busy() is not None else release_shared()

    def start(self, store: VideoStore, entry: VideoEntry, record: PassScanRecord) -> _Job:
        done = sum(b - a + 1 for a, b in chunks(record.first_frame_index, record.last_frame_index,
                                                record.chunk_frames) if a in record.done)
        job = _Job(PassScanProgress(done_frames=done,
                                    total_frames=record.last_frame_index - record.first_frame_index + 1))
        with self._lock:
            self._jobs[record.id] = job
        self._executor.submit(self._run, job, store, entry, record)
        return job

    def stop(self, scan_id: str) -> _Job | None:
        job = self.job(scan_id)
        if job is not None and job.state == "running":
            job.stop = True
            job.state = "stopping"
        return job

    def _run(self, job: _Job, store: VideoStore, entry: VideoEntry, record: PassScanRecord) -> None:
        reader = None
        try:
            if self._ball is None:
                raise RuntimeError("No ball detector is configured.")
            ball, threshold, warning = self._ball()
            players = estimator = None
            if record.request.players:
                try:
                    players = self._players() if self._players is not None else None
                    estimator = self._poses.estimator() if self._poses is not None else None
                except Exception as exc:  # missing weights or package: carry on with the ball alone
                    record.warnings = sorted({*record.warnings, f"The players were not looked at: {exc}"})
            spotter = None
            if self._spotter is not None:
                try:
                    spotter = self._spotter()
                except Exception as exc:  # SpotterUnavailable, or a failed load: carry on without it
                    reason = str(exc) if isinstance(exc, SpotterUnavailable) else f"it failed to load ({exc})"
                    record.warnings = sorted({*record.warnings, f"The ball-action spotter was not used: {reason}"})
            if warning:
                record.warnings = sorted({*record.warnings, warning})
            reader = FrameReader(entry.probe, cache=FrameCache(SCAN_CACHE_BYTES), cache_key=("pass-scan", entry.id))
            source = ReaderFrames(reader)
            fps = source.frame_rate or 25.0
            model = default_model(players is not None and estimator is not None, with_spotter=spotter is not None)
            frame_model = default_frame_model()
            record.settings = {"search": SEARCH, "scan": _settings_dict(self.settings), "ball_threshold": threshold,
                               "touch_model": model.provenance, "frame_model": frame_model.provenance,
                               "spotter": spotter.provenance if spotter is not None else None}
            store.save_scan(record)
            bounds = (record.first_frame_index, record.last_frame_index)
            todo = [(a, b) for a, b in chunks(*bounds, record.chunk_frames) if a not in record.done]
            for a, b in todo:
                if job.stop:
                    raise _Stopped
                started, size, chunk_share = time.perf_counter(), b - a + 1, _ChunkShare()
                before, frames = job.progress.done_frames, job.progress.total_frames
                job.progress = job.progress.model_copy(update={"share": round(before / frames, 4) if before else None})

                def progress(stage: str, done: int, total: int) -> None:
                    if job.stop:
                        raise _Stopped
                    here = chunk_share.at(stage, done, total)
                    each = (sum(job.chunk_seconds) / len(job.chunk_seconds) if job.chunk_seconds
                            else (time.perf_counter() - started) / max(here * size, 1e-6))
                    job.progress = job.progress.model_copy(update={
                        "stage": stage, "stage_done": done, "stage_total": total,
                        "share": round((before + here * size) / frames, 4),
                        "remaining_s": round(each * (frames - before - here * size), 0)})

                chunk = scan_chunk(source, a, b, bounds, ball, players, estimator, self.settings, fps, threshold,
                                   model, progress, lock=self._poses.lock if self._poses is not None else None,
                                   spotter=spotter, frame_model=frame_model)
                store.save_chunk(record.video_id, record.id, chunk)
                record.done = sorted({*record.done, a})
                store.save_scan(record)
                job.chunk_seconds.append((time.perf_counter() - started) / (b - a + 1))
                done = job.progress.done_frames + (b - a + 1)
                left = job.progress.total_frames - done
                job.progress = PassScanProgress(done_frames=done, total_frames=frames, share=round(done / frames, 4),
                                                remaining_s=round(left * sum(job.chunk_seconds) / len(job.chunk_seconds), 0))
            record.finished_at = now_utc()
            store.save_scan(record)
            job.state = "done"
        except _Stopped:
            job.state = "stopped"
        except Exception as exc:  # report, never leave a job running forever
            job.error = f"The scan failed: {exc}"
            job.state = "failed"
        finally:
            if reader is not None:
                reader.close()
            give_back()
            job.progress = job.progress.model_copy(update={"stage": None, "stage_done": 0, "stage_total": 0, "share": None})


def _settings_dict(settings: ScanSettings) -> dict:
    out = asdict(settings)
    return out


def _service(request: Request) -> PassScanService:
    return request.app.state.pass_scans


def _store(request: Request) -> VideoStore:
    return request.app.state.video_store


def _registry(request: Request) -> VideoRegistry:
    return request.app.state.video_registry


def _entry(request: Request, video_id: str) -> VideoEntry:
    try:
        entry = _registry(request).get(video_id)
    except VideoNotFoundError:
        raise HTTPException(status.HTTP_404_NOT_FOUND, "Open the video first.") from None
    if entry.status != "ready" or entry.reader is None or entry.probe is None:
        raise HTTPException(status.HTTP_409_CONFLICT, f"The video is {entry.status}; wait until it is ready.")
    return entry


def _seconds(entry: VideoEntry, first: int, last: int) -> float:
    """How long the video takes from one frame to another."""
    index = entry.reader.index
    return float(index.seconds_of(index.pts_at(last)) - index.seconds_of(index.pts_at(first)))


def _record(request: Request, video_id: str, scan_id: str) -> PassScanRecord:
    try:
        return _store(request).get_scan(video_id, scan_id)
    except ScanNotFoundError:
        raise HTTPException(status.HTTP_404_NOT_FOUND, "Unknown scan.") from None


def _view(request: Request, scan_id: str) -> _JobView | None:
    job = _service(request).job(scan_id)
    return job.view() if job is not None else None


def _summary(record: PassScanRecord, job: _JobView | None, scan_chunks: list[ScanChunk],
             entry: VideoEntry | None) -> PassScanSummary:
    total = record.last_frame_index - record.first_frame_index + 1
    done = sum(c.last_frame_index - c.first_frame_index + 1 for c in scan_chunks)
    if job is not None and job.state in ("running", "stopping"):
        state: ScanState = job.state
        progress = job.progress
    else:
        state = "done" if record.finished_at is not None else ("failed" if job is not None and job.error else "stopped")
        progress = PassScanProgress(done_frames=done, total_frames=total)
    touches = [t for c in scan_chunks for t in c.touches]
    passes = _passes(scan_chunks)
    first_s = last_s = None
    if entry is not None and entry.reader is not None:
        index = entry.reader.index
        first_s = round(index.seconds_of(index.pts_at(record.first_frame_index)), 3)
        last_s = round(index.seconds_of(index.pts_at(record.last_frame_index)), 3)
    return PassScanSummary(id=record.id, state=state, created_at=record.created_at,
                           first_frame_index=record.first_frame_index, last_frame_index=record.last_frame_index,
                           first_time_s=first_s, last_time_s=last_s,
                           whole_video=record.request.start_pts is None and record.request.end_pts is None,
                           progress=progress, touches=len(touches), shown=sum(t.shown for t in touches),
                           passes=None if passes is None else sum(p.shown for p in passes),
                           error=job.error if job is not None else None)


def _passes(scan_chunks: list[ScanChunk]) -> list[PassRecord] | None:
    """The passes of every chunk in time order; ``None`` while no chunk
    looked for them."""
    looked = [c.passes for c in scan_chunks if c.passes is not None]
    return sorted((p for passes in looked for p in passes), key=lambda p: p.frame_index) if looked else None


def _status(request: Request, record: PassScanRecord) -> PassScanStatus:
    job = _view(request, record.id)
    store = _store(request)
    try:  # read again, after the job's state
        record = store.get_scan(record.video_id, record.id)
    except ScanNotFoundError:
        pass
    scan_chunks = store.chunks(record.video_id, record.id)
    try:
        entry = _registry(request).get(record.video_id)
    except VideoNotFoundError:
        entry = None
    touches = sorted((t for c in scan_chunks for t in c.touches), key=lambda t: t.contact_time)
    cuts = sorted({c for chunk in scan_chunks for c in chunk.cuts})
    return PassScanStatus(scan=_summary(record, job, scan_chunks, entry), record=record, touches=touches,
                          passes=_passes(scan_chunks), cuts=cuts,
                          close_ups=[tuple(s) for c in scan_chunks for s in c.close_ups])


@router.post("/{video_id}/pass-scans", status_code=status.HTTP_202_ACCEPTED,
             dependencies=[Depends(bodies_aside)])
def start_pass_scan(video_id: str, body: PassScanRequest, request: Request) -> PassScanStatus:
    """Scan the whole video, or the stretch between two frames, for touches."""
    entry = _entry(request, video_id)
    service = _service(request)
    if service.busy():
        raise HTTPException(status.HTTP_409_CONFLICT, "A scan is already running; stop it or wait for it.")
    index = entry.reader.index
    try:
        first = 0 if body.start_pts is None else index.position_of(body.start_pts)
        last = len(index) - 1 if body.end_pts is None else index.position_of(body.end_pts)
    except Exception:
        raise HTTPException(status.HTTP_404_NOT_FOUND, "That PTS is not a frame of this video.") from None
    if last - first < 10:
        raise HTTPException(status.HTTP_422_UNPROCESSABLE_CONTENT, "Choose a stretch of at least ten frames.")
    check_search_length(request, lambda: _seconds(entry, first, last))
    record = PassScanRecord(id=new_scan_id(), video_id=entry.id, file_name=entry.path.name, created_at=now_utc(),
                            request=body, first_frame_index=first, last_frame_index=last,
                            chunk_frames=service.settings.chunk_frames)
    _store(request).save_scan(record)
    service.start(_store(request), entry, record)
    return _status(request, record)


@router.get("/{video_id}/pass-scans")
def list_pass_scans(video_id: str, request: Request) -> PassScanList:
    try:
        entry = _registry(request).get(video_id)
    except VideoNotFoundError:
        entry = None
    store = _store(request)
    jobs = _service(request).views()  # before any file is read
    found = [(r, store.chunks(video_id, r.id)) for r in store.list_scans(video_id)]
    return PassScanList(scans=[_summary(r, jobs.get(r.id), c, entry) for r, c in found],
                        seconds_per_frame=_pace(found))


#: The way of searching, kept with each search: how long the ones made the same
#: way took tells how long the next will.
SEARCH = 2
#: The last so many searches say how long the next one takes, those of at least
#: so many frames: a short one is mostly what does not depend on its length.
PACE_SCANS, PACE_FRAMES = 5, 100


def _pace(found: list[tuple[PassScanRecord, list[ScanChunk]]]) -> float | None:
    """Seconds a frame, over the last searches made the way they are now."""
    paces = []
    for record, scan_chunks in found:
        if record.settings.get("search") != SEARCH:
            continue  # another way of searching took another time
        done = [c for c in scan_chunks if c.elapsed_s]
        frames = sum(c.last_frame_index - c.first_frame_index + 1 for c in done)
        if frames >= PACE_FRAMES:
            paces.append(sum(c.elapsed_s for c in done) / frames)
        if len(paces) == PACE_SCANS:
            break
    return round(statistics.median(paces), 3) if paces else None


@router.get("/{video_id}/pass-scans/{scan_id}")
def pass_scan_status(video_id: str, scan_id: str, request: Request) -> PassScanStatus:
    return _status(request, _record(request, video_id, scan_id))


@router.post("/{video_id}/pass-scans/{scan_id}/stop")
def stop_pass_scan(video_id: str, scan_id: str, request: Request) -> PassScanStatus:
    record = _record(request, video_id, scan_id)
    _service(request).stop(scan_id)
    return _status(request, record)


@router.post("/{video_id}/pass-scans/{scan_id}/resume", status_code=status.HTTP_202_ACCEPTED,
             dependencies=[Depends(bodies_aside)])
def resume_pass_scan(video_id: str, scan_id: str, request: Request) -> PassScanStatus:
    record = _record(request, video_id, scan_id)
    if record.finished_at is not None:
        raise HTTPException(status.HTTP_409_CONFLICT, "This scan is finished.")
    service = _service(request)
    if service.busy():
        raise HTTPException(status.HTTP_409_CONFLICT, "A scan is already running; stop it or wait for it.")
    entry = _entry(request, video_id)
    check_search_length(request, lambda: _seconds(entry, record.first_frame_index, record.last_frame_index))
    service.start(_store(request), entry, record)
    return _status(request, record)


@router.delete("/{video_id}/pass-scans/{scan_id}")
def delete_pass_scan(video_id: str, scan_id: str, request: Request) -> DeleteScanResult:
    _record(request, video_id, scan_id)
    job = _service(request).job(scan_id)
    if job is not None and job.state in ("running", "stopping"):
        raise HTTPException(status.HTTP_409_CONFLICT, "Stop the scan before deleting it.")
    try:
        _store(request).delete_scan(video_id, scan_id)
    except ScanNotFoundError:
        raise HTTPException(status.HTTP_404_NOT_FOUND, "Unknown scan.") from None
    return DeleteScanResult(deleted=scan_id)

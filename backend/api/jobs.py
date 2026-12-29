"""Background jobs: work a request starts and does not wait for.

``JobManager.start`` queues a job and returns at once. Two worker threads
run them, each in the order they were asked for: one follows the camera,
the players and the ball through the video, which takes minutes, and the
other does what looks at the chosen frame, so that it never waits for that.

``GET /api/jobs/{id}`` says how far one is: ``queued``, ``running`` (with the
``stage`` it is at), ``done``, ``failed`` (with the reason in ``error``) or
``cancelled``. ``POST /api/jobs/{id}/cancel`` stops one: at once while it is
queued, else before its next stage, between two frames of the video and
between two passes of the body model. What its earlier stages saved stays.
``GET /api/jobs`` lists them: how a page that was opened again finds what is
still running.

How far a job is, is kept in memory. That it ran, how long each stage took and
why it failed are written down (``job_history``), so ``GET /api/jobs`` lists
those from before a restart too. One that a restart cut off says so; whatever
its finished stages made is saved with its incident.
"""

from __future__ import annotations

import logging
import threading
import uuid
from collections.abc import Callable, Sequence
from concurrent.futures import Future, ThreadPoolExecutor, wait
from datetime import datetime
from typing import Annotated, Literal

from fastapi import APIRouter, HTTPException, Query, Request, status
from pydantic import BaseModel, ConfigDict

from .gpu import give_back
from .incident_store import now_utc
from .job_history import JobHistory

router = APIRouter(tags=["jobs"])
log = logging.getLogger(__name__)

#: ``preview``: quick bodies to look at until those of ``reconstruction``;
#: ``preparation``: the work of that one done ahead, which stops for any other;
#: ``refresh``: makes again whatever a replaced model made (``projects``).
JobKind = Literal["calibration", "detection", "tracking", "preview", "preparation", "reconstruction", "refresh"]
#: Finished jobs kept in memory, the newest.
KEEP = 100
#: A preparation stops between two passes of the body model, or once that has
#: loaded: whoever needs what it holds waits for that at most this long (s).
MAKE_WAY_S = 60.0
#: ``app.state`` services that follow something through the video. Their own
#: routes start them too, outside any job.
FOLLOWING = ("camera_tracking", "player_tracking", "ball_tracking")


class JobProgress(BaseModel):
    """How far the stage in hand is, when it can say."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    done: int
    total: int
    #: Which part of the stage this counts, when it has several.
    part: str | None = None
    #: How much of the whole stage is done, from 0 to 1, when its parts take
    #: unlike times and ``done`` of ``total`` is only the part in hand.
    share: float | None = None


class JobStage(BaseModel):
    """A stage the job has reached."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    label: str
    #: The part of the incident it makes (``pipeline``), when it says.
    id: str | None = None
    started_at: datetime
    #: ``None``: it is at it, or never finished it.
    finished_at: datetime | None = None


class Job(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    id: str
    kind: JobKind
    project_id: str
    #: The project's moment when the job started: what its result belongs to.
    incident_id: str
    state: Literal["queued", "running", "done", "failed", "cancelled"] = "queued"
    #: Asked to stop, and will as soon as it can.
    cancelling: bool = False
    #: What it is doing, in words; the last one it reached once it has ended.
    stage: str | None = None
    #: The part of the incident that stage makes (``pipeline``).
    stage_id: str | None = None
    stage_started_at: datetime | None = None
    #: Stages finished, and how many there are (0 until it runs).
    done: int = 0
    total: int = 0
    progress: JobProgress | None = None
    #: The first progress of the stage in hand with something done, and when
    #: that was: its speed is told from there, as loading models comes before.
    first_progress: JobProgress | None = None
    first_progress_at: datetime | None = None
    #: Every stage it has reached, in order, with when.
    stages: list[JobStage] = []
    created_at: datetime
    started_at: datetime | None = None
    finished_at: datetime | None = None
    error: str | None = None
    #: Where its result is, once it is done.
    result_url: str

    @property
    def active(self) -> bool:
        return self.state in ("queued", "running")


class JobConflict(RuntimeError):
    """The same kind of job is under way for the incident, with other
    settings; the message is for the user."""


class JobError(RuntimeError):
    """Why a job cannot be done; the message is for the user."""


class JobCancelled(Exception):
    """Raised inside a job's work to stop there."""


class JobControl:
    """What a job's work sees of the job."""

    def __init__(self, manager: JobManager, job_id: str) -> None:
        self._manager, self._id = manager, job_id

    @property
    def cancelled(self) -> bool:
        return self._manager.get(self._id).cancelling

    @property
    def closed(self) -> bool:
        """The backend is stopping: wait for nothing more."""
        return self._manager.closed

    def progress(self, done: int, total: int, part: str | None = None, share: float | None = None) -> None:
        now = JobProgress(done=done, total=total, part=part, share=share)
        first = {}
        if done > 0 and self._manager.get(self._id).first_progress is None:
            first = {"first_progress": now, "first_progress_at": now_utc()}
        self._manager._update(self._id, progress=now, **first)

    def go_on(self) -> None:
        """Raise ``JobCancelled`` when the job was asked to stop."""
        if self.closed or self.cancelled:
            raise JobCancelled

    def at(self, stage: str) -> None:
        """Which part of the incident is being made (``pipeline.StageId``)."""
        stages = self._manager.get(self._id).stages
        self._manager._update(self._id, stage_id=stage,
                              stages=[*stages[:-1], *(s.model_copy(update={"id": stage}) for s in stages[-1:])])


#: One stage of a job: what it does, in words, and the work itself.
Step = tuple[str, Callable[[], object]]
Steps = Callable[[JobControl], Sequence[Step]]


class JobManager:
    def __init__(self, after: Callable[[], None] = give_back, history: JobHistory | None = None) -> None:
        """``after`` runs when a job ends, whether or not it worked.
        ``history``: where they are written down; ``None``: nowhere."""
        self._after = after
        self._history = history
        #: Held while a job is written down, so that the latest is what stays.
        self._writing = threading.Lock()
        self.closed = False
        self._jobs: dict[str, Job] = {}  # the oldest first
        self._settings: dict[str, object] = {}
        self._futures: dict[str, Future] = {}
        self._lock = threading.Lock()
        self._video = ThreadPoolExecutor(max_workers=1, thread_name_prefix="job-video")
        self._frame = ThreadPoolExecutor(max_workers=1, thread_name_prefix="job-frame")

    def close(self) -> None:
        with self._writing:  # nothing is written down after this
            self.closed = True
        for worker in (self._video, self._frame):
            worker.shutdown(wait=False, cancel_futures=True)

    def start(self, kind: JobKind, project_id: str, incident_id: str, steps: Steps, result_url: str,
              settings: object = None) -> Job:
        """Queue a job. ``steps`` is asked for its stages when the job's turn
        comes, so that they fit what earlier jobs made. Asking again for a
        job that is under way returns that one. With other settings it is
        refused, except for tracking, which is queued: following the ball
        goes with following the players."""
        with self._lock:
            for job in self._jobs.values():
                if job.active and not job.cancelling and job.kind == kind and job.incident_id == incident_id:
                    if self._settings[job.id] == settings:
                        return job
                    if kind != "tracking":
                        raise JobConflict(f"A {kind} with other settings is still {job.state} (job {job.id}). "
                                          "Wait until it has ended, or cancel it.")
            job = Job(id="job_" + uuid.uuid4().hex, kind=kind, project_id=project_id, incident_id=incident_id,
                      created_at=now_utc(), result_url=result_url)
            self._jobs[job.id] = job
            self._settings[job.id] = settings
            for old in [j.id for j in self._jobs.values() if not j.active][:-KEEP]:
                del self._jobs[old], self._settings[old], self._futures[old]
            worker = self._video if kind in ("tracking", "refresh") else self._frame
            self._futures[job.id] = worker.submit(self._run, job.id, steps)
        self._write_down(job.id)
        return job

    def _write_down(self, job_id: str) -> None:
        with self._writing:
            job = self.get(job_id)
            if self._history is not None and job is not None and not self.closed:
                self._history.save(job)

    def cancel(self, job_id: str) -> Job | None:
        """Stop a job as soon as it can be. One that has ended stays as it is."""
        with self._lock:
            job = self._jobs.get(job_id)
            if job is not None and job.active:
                if self._futures[job_id].cancel():  # its turn had not come
                    job = job.model_copy(update={"state": "cancelled", "finished_at": now_utc()})
                else:
                    job = job.model_copy(update={"cancelling": True})
                self._jobs[job_id] = job
        if job is None:
            return self.find(job_id)
        self._write_down(job_id)
        return job

    def make_way(self, of: str | None = None, besides: str | None = None, seconds: float = 0) -> bool:
        """Stop what is only made ahead of time (``preparation``), for something
        that is asked for now. ``of``: only this incident's; ``besides``: not
        this one's; ``seconds``: and wait this long for it to have ended.
        Whether there was any."""
        with self._lock:
            ahead = [(j.id, self._futures[j.id]) for j in self._jobs.values() if j.active and j.kind == "preparation"
                     and of in (None, j.incident_id) and j.incident_id != besides]
        for job_id, _ in ahead:
            self.cancel(job_id)
        if ahead and seconds > 0:
            wait([future for _, future in ahead], timeout=seconds)
        return bool(ahead)

    def settings_of(self, job_id: str) -> object:
        """What a job of this process was asked for with."""
        with self._lock:
            return self._settings.get(job_id)

    def find(self, job_id: str) -> Job | None:
        """A job, also one from before the backend started."""
        return self.get(job_id) or (self._history.get(job_id) if self._history is not None else None)

    def past(self, incident_id: str | None = None, limit: int = KEEP) -> list[Job]:
        """``list``, with those from before the backend started."""
        here = self.list(incident_id)
        known = {j.id for j in here}
        before = self._history.list(incident_id, limit + len(here)) if self._history is not None else []
        return sorted([*here, *(j for j in before if j.id not in known)], key=lambda j: j.created_at,
                      reverse=True)[:limit]

    def get(self, job_id: str) -> Job | None:
        with self._lock:
            return self._jobs.get(job_id)

    def list(self, incident_id: str | None = None) -> list[Job]:
        """Every job since the backend started, or an incident's, the newest first."""
        with self._lock:
            jobs = [j for j in self._jobs.values() if incident_id in (None, j.incident_id)]
        return jobs[::-1]

    def _update(self, job_id: str, **changes) -> None:
        with self._lock:
            self._jobs[job_id] = self._jobs[job_id].model_copy(update=changes)

    def _run(self, job_id: str, steps: Steps) -> None:
        control = JobControl(self, job_id)
        self._update(job_id, state="running", started_at=now_utc())
        state, error = "failed", "It was interrupted."
        try:
            todo = steps(control)
            reached: list[JobStage] = []
            for n, (stage, work) in enumerate(todo):
                if control.cancelled:
                    raise JobCancelled
                now = now_utc()
                self._update(job_id, stage=stage, stage_id=None, stage_started_at=now, done=n,
                             total=len(todo), progress=None, first_progress=None, first_progress_at=None,
                             stages=[*reached, JobStage(label=stage, started_at=now)])
                self._write_down(job_id)
                work()
                last = self.get(job_id).stages[-1]
                reached.append(last.model_copy(update={"finished_at": now_utc()}))
                self._update(job_id, stages=list(reached))
            self._update(job_id, done=len(todo))
            state, error = "done", None
        except JobCancelled:
            state, error = "cancelled", None
        except HTTPException as exc:  # how the API's own functions say why not
            error = str(exc.detail)
        except JobError as exc:
            error = str(exc)
        except Exception as exc:  # report, never leave a job running forever
            log.exception("Job %s failed.", job_id)
            error = f"Something went wrong: {exc}"
        finally:
            try:
                self._after()
            finally:
                self._update(job_id, state=state, error=error, cancelling=False, progress=None, finished_at=now_utc())
                self._write_down(job_id)


def is_followed(app, incident_id: str) -> bool:
    """Whether the camera, the players or the ball are being followed for an
    incident, or are about to be."""
    if any(j.active and j.kind in ("tracking", "refresh") for j in app.state.jobs.list(incident_id)):
        return True
    jobs = (getattr(app.state, name).job(incident_id) for name in FOLLOWING)
    return any(j is not None and j.running for j in jobs)


def is_worked_on(app, incident_id: str) -> bool:
    """Whether something will still be saved for an incident."""
    return is_followed(app, incident_id) or any(j.active for j in app.state.jobs.list(incident_id))


def is_left_alone(app, incident_id: str) -> bool:
    """Whether nothing more will be saved for an incident, once what is only
    made ahead of time has been stopped: nobody has to wait for that."""
    app.state.jobs.make_way(of=incident_id, seconds=MAKE_WAY_S)
    return not is_worked_on(app, incident_id)


def _known(job: Job | None) -> Job:
    if job is None:
        raise HTTPException(status.HTTP_404_NOT_FOUND, "Unknown job id. Only an incident's newest jobs are kept; the "
                                                       "project says what was made.")
    return job


@router.get("/api/jobs")
def list_jobs(request: Request, incident_id: Annotated[str | None, Query(max_length=64)] = None,
              active: bool = False, limit: Annotated[int, Query(ge=1, le=500)] = 100) -> list[Job]:
    """The jobs that have run, or an incident's, the newest first, also those
    from before the backend started; ``active``: only those queued or running."""
    jobs: JobManager = request.app.state.jobs
    return [job for job in jobs.list(incident_id) if job.active][:limit] if active else jobs.past(incident_id, limit)


@router.get("/api/jobs/{job_id}")
def get_job(job_id: str, request: Request) -> Job:
    """How far a job is. Ask again until it is ``done``, ``failed`` or ``cancelled``."""
    return _known(request.app.state.jobs.find(job_id))


@router.post("/api/jobs/{job_id}/cancel")
def cancel_job(job_id: str, request: Request) -> Job:
    """Stop a job. One that runs says ``cancelling`` until it has stopped; a
    model in the middle of one pass is not interrupted, so a job in its last
    stage may still be ``done``. One that has ended stays as it is."""
    return _known(request.app.state.jobs.cancel(job_id))

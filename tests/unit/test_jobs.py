"""The local job manager: in order, one at a time, never left hanging."""

from __future__ import annotations

import threading
import time

import pytest
from fastapi import HTTPException

from backend.api import job_history
from backend.api.database import ProjectDatabase
from backend.api.job_history import INTERRUPTED, JobHistory
from backend.api.jobs import KEEP, Job, JobCancelled, JobConflict, JobError, JobManager


@pytest.fixture
def ended():
    """The managers' ``after``, counted."""
    return []


@pytest.fixture
def jobs(ended):
    manager = JobManager(after=lambda: ended.append(1))
    yield manager
    manager.close()


def _wait(jobs: JobManager, job: Job) -> Job:
    deadline = time.monotonic() + 10
    while (now := jobs.get(job.id)).active:
        assert time.monotonic() < deadline
        time.sleep(0.005)
    return now


def _start(jobs: JobManager, *steps, kind="detection", incident="inc_1", settings=None) -> Job:
    return jobs.start(kind, "prj_1", incident, lambda _: steps, "/result", settings)


def test_runs_the_stages_in_order_and_says_which(jobs: JobManager, ended) -> None:
    seen = []
    job = _start(jobs, ("One", lambda: seen.append(jobs.get(job_id[0]))), ("Two", lambda: seen.append(jobs.get(job_id[0]))))
    job_id = [job.id]
    assert job.state == "queued" and job.stage is None and job.total == 0
    done = _wait(jobs, job)
    assert [(j.state, j.stage, j.done, j.total) for j in seen] == [("running", "One", 0, 2), ("running", "Two", 1, 2)]
    assert (done.state, done.done, done.total, done.error) == ("done", 2, 2, None)
    assert done.created_at <= done.started_at <= done.finished_at and ended == [1]


@pytest.mark.parametrize(("problem", "said"), [
    (HTTPException(409, "Calibrate the incident frame first."), "Calibrate the incident frame first."),
    (JobError("The camera could not be followed."), "The camera could not be followed."),
    (RuntimeError("out of memory"), "Something went wrong: out of memory"),
])
def test_a_failure_is_reported_and_the_next_job_still_runs(jobs: JobManager, ended, problem, said) -> None:
    def fail():
        raise problem

    later = []
    first = _start(jobs, ("One", fail), ("Two", lambda: later.append("no")))
    second = _start(jobs, ("One", lambda: later.append("yes")), incident="inc_2")
    failed = _wait(jobs, first)
    assert (failed.state, failed.error, failed.stage, failed.done) == ("failed", said, "One", 0)
    assert _wait(jobs, second).state == "done" and later == ["yes"] and ended == [1, 1]


def test_stages_that_cannot_be_worked_out_fail_the_job(jobs: JobManager) -> None:
    def steps(_):
        raise HTTPException(404, "Unknown incident id.")

    assert _wait(jobs, jobs.start("detection", "prj_1", "inc_1", steps, "/result")).error == "Unknown incident id."


def test_one_at_a_time_and_the_same_one_once(jobs: JobManager) -> None:
    go, ran = threading.Event(), []
    held = _start(jobs, ("Hold", lambda: go.wait(10)), settings={"people": "all"})
    other = _start(jobs, ("Other", lambda: ran.append(1)), kind="calibration")
    # Asking again gives the job under way; with other settings it is refused.
    assert _start(jobs, settings={"people": "all"}).id == held.id
    with pytest.raises(JobConflict, match="Wait"):
        _start(jobs, settings={"people": "roles"})
    assert jobs.get(other.id).state == "queued" and ran == []
    go.set()
    assert _wait(jobs, other).state == "done" and ran == [1]
    # Once it has ended, asking makes a new one.
    assert _start(jobs, settings={"people": "roles"}).id != held.id


def test_old_jobs_are_forgotten_the_newest_come_first(jobs: JobManager) -> None:
    made = [_wait(jobs, _start(jobs, incident=f"inc_{n % 2}")) for n in range(KEEP + 5)]
    assert jobs.get(made[0].id) is None and jobs.get(made[-1].id) is not None
    assert jobs.list()[0].id == made[-1].id
    assert {j.incident_id for j in jobs.list("inc_1")} == {"inc_1"}


def test_following_the_video_does_not_hold_up_the_frame(jobs: JobManager) -> None:
    go, order = threading.Event(), []
    tracking = _start(jobs, ("Camera", lambda: go.wait(10)), kind="tracking", settings="camera")
    # Another part is lined up after it, not refused.
    ball = _start(jobs, ("Ball", lambda: order.append("ball")), kind="tracking", settings="ball")
    assert ball.id != tracking.id and _start(jobs, kind="tracking", settings="ball").id == ball.id
    assert _wait(jobs, _start(jobs, ("Detect", lambda: order.append("detect")))).state == "done"
    assert jobs.get(tracking.id).active and jobs.get(ball.id).state == "queued" and order == ["detect"]
    go.set()
    assert _wait(jobs, ball).state == "done" and order == ["detect", "ball"]


def test_a_queued_job_is_cancelled_at_once_a_running_one_before_its_next_stage(jobs: JobManager, ended) -> None:
    started, go, ran = threading.Event(), threading.Event(), []

    def first():
        started.set()
        go.wait(10)
        ran.append("first")

    running = _start(jobs, ("First", first), ("Second", lambda: ran.append("second")))
    queued = _start(jobs, ("Other", lambda: ran.append("other")), incident="inc_2")
    assert started.wait(10)
    gone = jobs.cancel(queued.id)
    assert gone.state == "cancelled" and gone.finished_at is not None and gone.started_at is None
    stopping = jobs.cancel(running.id)
    assert stopping.state == "running" and stopping.cancelling
    # It is on its way out: asking again makes a new one.
    again = _start(jobs, ("Again", lambda: ran.append("again")))
    assert again.id != running.id
    go.set()
    stopped = _wait(jobs, running)
    assert (stopped.state, stopped.cancelling, stopped.error, stopped.stage, stopped.done) == (
        "cancelled", False, None, "First", 0)
    assert _wait(jobs, again).state == "done" and ran == ["first", "again"] and ended == [1, 1]
    # What has ended stays as it was.
    assert jobs.cancel(again.id).state == "done" and jobs.cancel("job_nope") is None


def test_work_says_how_far_it_is_and_can_stop_itself(jobs: JobManager) -> None:
    seen = threading.Event()

    def steps(control):
        def work():
            control.progress(0, 9, "flow", 0.0)
            control.progress(1, 9, "flow", 0.1)
            control.progress(3, 9, "flow", 0.2)
            seen.set()
            while not control.cancelled:
                time.sleep(0.005)
            raise JobCancelled

        return [("Camera", work)]

    job = jobs.start("tracking", "prj_1", "inc_1", steps, "/result")
    assert seen.wait(10)
    now = jobs.get(job.id)
    jobs.cancel(job.id)
    ended = _wait(jobs, job)
    assert now.progress.model_dump() == {"done": 3, "total": 9, "part": "flow", "share": 0.2}
    # The speed is told from where something was first done.
    assert now.first_progress.done == 1 and now.stage_started_at <= now.first_progress_at
    assert ended.state == "cancelled" and ended.progress is None


def test_says_which_part_each_stage_makes(jobs: JobManager) -> None:
    during = []

    def steps(control):
        def find():
            control.at("people")
            during.append(jobs.get(job_id[0]))

        def colours():
            during.append(jobs.get(job_id[0]))

        return [("Find", find), ("Colours", colours)]

    ready = threading.Event()
    _start(jobs, ("Hold", lambda: ready.wait(10)), incident="inc_0")
    job_id = [jobs.start("detection", "prj_1", "inc_1", steps, "/result").id]
    ready.set()
    done = _wait(jobs, jobs.get(job_id[0]))
    first, second = during
    # The next stage says its own, if it does.
    assert (first.stage_id, second.stage_id) == ("people", None)
    assert first.started_at <= first.stage_started_at <= second.stage_started_at <= done.finished_at
    assert done.state == "done"


def test_work_can_stop_where_it_was_asked_to(jobs: JobManager) -> None:
    started, go, ran = threading.Event(), threading.Event(), []

    def steps(control):
        def work():
            control.go_on()
            started.set()
            assert go.wait(10)
            control.go_on()
            ran.append("too far")

        return [("Work", work)]

    job = jobs.start("reconstruction", "prj_1", "inc_1", steps, "/result")
    assert started.wait(10)
    jobs.cancel(job.id)
    go.set()
    assert _wait(jobs, job).state == "cancelled" and ran == []


def test_cancelled_too_late_is_done(jobs: JobManager) -> None:
    started, go = threading.Event(), threading.Event()
    job = _start(jobs, ("Only", lambda: (started.set(), go.wait(10))))
    assert started.wait(10) and jobs.cancel(job.id).cancelling
    go.set()
    ended = _wait(jobs, job)
    assert ended.state == "done" and not ended.cancelling


# --- what has run, written down --------------------------------------------------------


@pytest.fixture
def database(tmp_path):
    made = ProjectDatabase(tmp_path)
    yield made
    made.close()


def test_what_ran_is_known_after_a_restart(database) -> None:
    before = JobManager(after=lambda: None, history=JobHistory(database))

    def steps(control):
        def bodies():
            control.at("bodies")
            raise JobError("The graphics card ran out of memory.")

        return [("Teams", lambda: control.at("teams")), ("Bodies", bodies)]

    failed = _wait(before, before.start("reconstruction", "prj_1", "inc_1", steps, "/result"))
    done = _wait(before, _start(before, ("One", lambda: time.sleep(0.02))))
    other = _wait(before, _start(before, ("One", lambda: None), incident="inc_2"))
    before.close()

    after = JobManager(after=lambda: None, history=JobHistory(database))
    assert [j.id for j in after.past()] == [other.id, done.id, failed.id] and after.list() == []
    assert [j.id for j in after.past("inc_1")] == [done.id, failed.id] and len(after.past(limit=1)) == 1
    again = after.find(failed.id)
    assert (again.state, again.error) == ("failed", "The graphics card ran out of memory.")
    teams, bodies = again.stages
    assert (teams.label, teams.id, bodies.label, bodies.id) == ("Teams", "teams", "Bodies", "bodies")
    assert teams.started_at <= teams.finished_at <= bodies.started_at and bodies.finished_at is None
    only, = after.find(done.id).stages
    assert (only.finished_at - only.started_at).total_seconds() >= 0.015
    # What has ended stays as it is, and what runs now comes with the rest.
    assert after.cancel(failed.id).state == "failed" and after.find("job_nope") is None
    new = _wait(after, _start(after, ("One", lambda: None)))
    assert [j.id for j in after.past("inc_1")] == [new.id, done.id, failed.id]
    after.close()


def test_one_that_was_cut_off_says_so(database) -> None:
    go, started = threading.Event(), threading.Event()
    before = JobManager(after=lambda: None, history=JobHistory(database))
    running = _start(before, ("Long", lambda: (started.set(), go.wait(10))))
    queued = _start(before, ("Later", lambda: None), incident="inc_2")
    assert started.wait(10) and before.past()[0].state == "queued"
    before.close()  # the app is closed
    after = JobManager(after=lambda: None, history=JobHistory(database))
    for job in (running, queued):
        found = after.find(job.id)
        assert found.state == "failed" and found.error == INTERRUPTED and not found.active
    go.set()
    _wait(before, running)
    assert after.find(running.id).error == INTERRUPTED  # nothing is written down once it was closed
    after.close()


def test_a_job_does_not_need_its_history(tmp_path) -> None:
    (tmp_path / "projects.db").write_bytes(b"not a database, " * 100)
    jobs = JobManager(after=lambda: None, history=JobHistory(ProjectDatabase(tmp_path)))
    job = _wait(jobs, _start(jobs, ("One", lambda: None)))
    assert job.state == "done" and [j.id for j in jobs.past()] == [job.id]
    jobs.close()


def test_an_incidents_newest_jobs_are_kept(database, monkeypatch) -> None:
    monkeypatch.setattr(job_history, "KEEP", 3)
    history = JobHistory(database)
    jobs = JobManager(after=lambda: None, history=history)
    made = [_wait(jobs, _start(jobs, ("One", lambda: None))) for _ in range(5)]
    other = _wait(jobs, _start(jobs, ("One", lambda: None), incident="inc_2"))
    jobs.close()
    assert [j.id for j in history.list("inc_1")] == [j.id for j in made[:1:-1]]
    history.forget("inc_1")
    assert [j.id for j in history.list()] == [other.id]


def test_what_is_made_ahead_makes_way(jobs: JobManager) -> None:
    started, go = threading.Event(), threading.Event()

    def work() -> None:
        started.set()
        assert go.wait(10)

    first = jobs.start("preparation", "p", "a", lambda _: [("one", work), ("two", work)], "")
    second = jobs.start("preparation", "p", "b", lambda _: [("one", work)], "")
    assert started.wait(10)
    # Not that of the incident it is for, and only that of the one it is about.
    assert jobs.make_way(besides="b", of="b") is False
    assert jobs.make_way(besides="a") is True
    assert jobs.get(second.id).state == "cancelled" and not jobs.get(first.id).cancelling
    threading.Timer(0.1, go.set).start()
    assert jobs.make_way(seconds=10) is True
    assert jobs.get(first.id).state == "cancelled"
    assert jobs.make_way() is False

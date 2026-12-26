"""The jobs that have run (``jobs``), in the project database: what each made,
how long every stage of it took, and why one failed. ``JobManager`` writes a
job down when it is queued, at each stage and when it has ended; how far a
stage is, is only in memory.
"""

from __future__ import annotations

import logging
import sqlite3
from collections.abc import Sequence
from typing import TYPE_CHECKING

from .database import DatabaseTooNewError, ProjectDatabase

if TYPE_CHECKING:
    from .jobs import Job

#: Jobs remembered for each incident, the newest.
KEEP = 200
INTERRUPTED = "The app was closed before it had ended."

log = logging.getLogger(__name__)
_PROBLEMS = (sqlite3.Error, OSError, ValueError, DatabaseTooNewError)


class JobHistory:
    """Its own errors never reach a job: that goes on without being remembered."""

    def __init__(self, database: ProjectDatabase) -> None:
        self.database = database
        #: Jobs of this process. One that is under way and is not among them
        #: was interrupted.
        self._own: set[str] = set()

    def save(self, job: Job) -> None:
        self._own.add(job.id)
        try:
            with self.database.changing() as db:
                self._insert(db, job)
                db.execute("DELETE FROM job_history WHERE incident_id = ? AND id NOT IN (SELECT id FROM job_history "
                           "WHERE incident_id = ? ORDER BY created_at DESC, rowid DESC LIMIT ?)",
                           (job.incident_id, job.incident_id, KEEP))
        except _PROBLEMS as exc:
            log.warning("Job %s could not be written down: %s", job.id, exc)

    @staticmethod
    def _insert(db: sqlite3.Connection, job: Job) -> None:
        db.execute("INSERT INTO job_history (id, incident_id, created_at, record) VALUES (?, ?, ?, ?) "
                   "ON CONFLICT (id) DO UPDATE SET record = excluded.record",
                   (job.id, job.incident_id, job.created_at.isoformat(timespec="microseconds"), job.model_dump_json()))

    def get(self, job_id: str) -> Job | None:
        found = self._read("SELECT record FROM job_history WHERE id = ?", (job_id,))
        return found[0] if found else None

    def list(self, incident_id: str | None = None, limit: int = KEEP) -> list[Job]:
        """The newest first."""
        where, args = ("", ()) if incident_id is None else ("WHERE incident_id = ? ", (incident_id,))
        return self._read(f"SELECT record FROM job_history {where}ORDER BY created_at DESC, rowid DESC LIMIT ?",
                          (*args, limit))

    def _read(self, query: str, args: tuple) -> list[Job]:
        from .jobs import Job

        try:
            jobs = [Job.model_validate_json(r["record"]) for r in self.database.rows(query, args)]
        except _PROBLEMS as exc:
            log.warning("The jobs that have run could not be read: %s", exc)
            return []
        return [j if not j.active or j.id in self._own else
                j.model_copy(update={"state": "failed", "error": INTERRUPTED, "cancelling": False}) for j in jobs]

    def bring_in(self, jobs: Sequence[Job]) -> None:
        """Those of a project from elsewhere."""
        with self.database.changing() as db:
            for job in jobs:
                self._insert(db, job)

    def forget(self, incident_id: str) -> None:
        with self.database.changing() as db:
            db.execute("DELETE FROM job_history WHERE incident_id = ?", (incident_id,))

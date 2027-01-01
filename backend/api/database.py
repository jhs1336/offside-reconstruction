"""The project database, ``<projects folder>/projects.db`` (SQLite): what is
small, asked for by its fields, and belongs to no one incident.

| Table | Holds |
|---|---|
| ``projects`` | each project: its name, its video and its moment (``project_store``) |
| ``videos`` | what opening each video found: codec, size, and the time of every frame (``video_index``) |
| ``analyses`` | the last offside answer of each incident, and what it was worked out from (``answers``) |
| ``answer_history`` | every answer an incident has had, and what was changed before each (``answer_history``) |
| ``job_history`` | the jobs that have run: how long each took, and why one failed (``job_history``) |
| ``chosen_videos`` | the videos that may be read though they are in no media folder (``chosen_videos``) |

Everything large, or that a person may want to open, stays an ordinary file:
the videos where they are, and what was made for a moment (calibration,
detections, tracks, poses, bodies, corrections) in its incident's folder
(``incident_store``). Results that can be made again are in the cache
(``stage_cache``), a file of its own that can be deleted.

The file is opened on first use. ``user_version`` says how far it has been
brought up to date: a new step goes at the end of ``STEPS``.
"""

from __future__ import annotations

import sqlite3
import threading
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from pathlib import Path

DATABASE_NAME = "projects.db"

STEPS: tuple[str, ...] = (
    """
    CREATE TABLE projects (
        id TEXT PRIMARY KEY,
        name TEXT NOT NULL,
        created_at TEXT NOT NULL,
        updated_at TEXT NOT NULL,
        incident_id TEXT,
        video_id TEXT,
        video_path TEXT,
        video_file_name TEXT,
        video_origin TEXT,
        video_added_at TEXT
    );
    CREATE INDEX projects_by_incident ON projects (incident_id);
    CREATE TABLE videos (
        video_id TEXT PRIMARY KEY,
        file_name TEXT NOT NULL,
        size_bytes INTEGER NOT NULL,
        modified_ns INTEGER NOT NULL,
        reader TEXT NOT NULL,
        probed_at TEXT NOT NULL,
        probe TEXT NOT NULL,
        pts BLOB NOT NULL
    );
    CREATE TABLE analyses (
        incident_id TEXT NOT NULL,
        approach TEXT NOT NULL,
        align TEXT NOT NULL,
        inputs TEXT NOT NULL,
        made_at TEXT NOT NULL,
        result TEXT NOT NULL,
        PRIMARY KEY (incident_id, approach, align)
    );
    """,
    """
    CREATE TABLE answer_history (
        number INTEGER PRIMARY KEY AUTOINCREMENT,
        incident_id TEXT NOT NULL,
        made_at TEXT NOT NULL,
        inputs TEXT NOT NULL,
        sources TEXT NOT NULL,
        made_again TEXT NOT NULL,
        changes TEXT NOT NULL,
        summary TEXT NOT NULL,
        result BLOB NOT NULL
    );
    CREATE INDEX answer_history_by_incident ON answer_history (incident_id, number);
    CREATE TABLE job_history (
        id TEXT PRIMARY KEY,
        incident_id TEXT NOT NULL,
        created_at TEXT NOT NULL,
        record TEXT NOT NULL
    );
    CREATE INDEX job_history_by_incident ON job_history (incident_id, created_at);
    """,
    """
    ALTER TABLE answer_history ADD COLUMN corrections BLOB;
    ALTER TABLE answer_history ADD COLUMN left_for TEXT;
    """,
    """
    CREATE TABLE chosen_videos (
        path TEXT PRIMARY KEY,
        chosen_at TEXT NOT NULL
    );
    """,
)


class DatabaseTooNewError(RuntimeError):
    """A later version of the app wrote this file."""


class ProjectDatabase:
    def __init__(self, root: Path, first: Callable[[sqlite3.Connection, Path], None] | None = None) -> None:
        """``first`` runs once, when the file is made, in the same transaction:
        it brings in what was saved before there was a database."""
        self.root = root
        self.path = root / DATABASE_NAME
        self._first = first
        self._db: sqlite3.Connection | None = None
        self._lock = threading.RLock()

    def close(self) -> None:
        with self._lock:
            if self._db is not None:
                self._db.close()
                self._db = None

    @contextmanager
    def changing(self) -> Iterator[sqlite3.Connection]:
        """The connection, to read or change: all of it is kept, or, when
        something is raised, none."""
        with self._lock:
            db = self._open()
            if db.in_transaction:  # inside another one: that one decides
                yield db
                return
            db.execute("BEGIN IMMEDIATE")
            try:
                yield db
            except BaseException:
                db.execute("ROLLBACK")
                raise
            db.execute("COMMIT")

    def rows(self, query: str, args: tuple = ()) -> list[sqlite3.Row]:
        with self._lock:
            return self._open().execute(query, args).fetchall()

    def _open(self) -> sqlite3.Connection:
        if self._db is not None:
            return self._db
        self.root.mkdir(parents=True, exist_ok=True)
        db = sqlite3.connect(self.path, timeout=10, isolation_level=None, check_same_thread=False)
        try:
            db.row_factory = sqlite3.Row
            db.execute("PRAGMA journal_mode = WAL")
            db.execute("PRAGMA synchronous = FULL")  # what the user did is on the disk when it says so
            self._bring_up_to_date(db)
        except BaseException:
            db.close()
            raise
        self._db = db
        return db

    def _bring_up_to_date(self, db: sqlite3.Connection) -> None:
        def version() -> int:
            return db.execute("PRAGMA user_version").fetchone()[0]

        if version() > len(STEPS):
            raise DatabaseTooNewError(f"{self.path} was written by a later version of the app. Update the app to open it.")
        if version() == len(STEPS):
            return
        db.execute("BEGIN IMMEDIATE")
        try:
            at = version()  # another backend may have done it meanwhile
            for step in STEPS[at:]:
                for statement in step.split(";"):
                    if statement.strip():
                        db.execute(statement)
            if at == 0 and self._first is not None:
                self._first(db, self.root)
            db.execute(f"PRAGMA user_version = {len(STEPS)}")
        except BaseException:
            db.execute("ROLLBACK")
            raise
        db.execute("COMMIT")

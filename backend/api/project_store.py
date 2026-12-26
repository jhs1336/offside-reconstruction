"""The projects, in the project database (``database``).

Until 2026-12-25 each was a file, ``<projects folder>/<project_id>/project.json``.
Those are brought in once, when the database is made, and left where they are.
"""

from __future__ import annotations

import logging
import re
import sqlite3
import uuid
from collections.abc import Callable
from pathlib import Path

from .database import ProjectDatabase
from .incident_store import now_utc
from .project_models import ProjectRecord, ProjectVideo

RECORD_NAME = "project.json"
#: What a project is called until somebody names it: this, or its video and
#: the moment in it (``plain_name``).
UNTITLED = "Untitled project"
_PLAIN = re.compile(r"^.+, \d+\.\d\d s$")
_ID_PATTERN = re.compile(r"^prj_[0-9a-f]{32}$")
_COLUMNS = ("id", "name", "created_at", "updated_at", "incident_id", "video_id", "video_path", "video_file_name",
            "video_origin", "video_added_at")
_SAVE = f"INSERT OR REPLACE INTO projects ({', '.join(_COLUMNS)}) VALUES ({', '.join('?' * len(_COLUMNS))})"

log = logging.getLogger(__name__)


class ProjectNotFoundError(KeyError):
    pass


def plain_name(video: str, time_s: float) -> str:
    return f"{video}, {time_s:.2f} s"


def is_named(name: str) -> bool:
    return name != UNTITLED and _PLAIN.fullmatch(name) is None


def new_project_id() -> str:
    return "prj_" + uuid.uuid4().hex


def _values(record: ProjectRecord) -> tuple:
    v = record.video
    return (record.id, record.name, record.created_at.isoformat(), record.updated_at.isoformat(), record.incident_id,
            *((v.video_id, v.path, v.file_name, v.origin, v.added_at.isoformat()) if v is not None else (None,) * 5))


def _record(row: sqlite3.Row) -> ProjectRecord:
    video = None
    if row["video_id"] is not None:
        video = ProjectVideo(video_id=row["video_id"], path=row["video_path"], file_name=row["video_file_name"],
                             origin=row["video_origin"], added_at=row["video_added_at"])
    return ProjectRecord(id=row["id"], name=row["name"], created_at=row["created_at"], updated_at=row["updated_at"],
                         incident_id=row["incident_id"], video=video)


def bring_in_files(db: sqlite3.Connection, root: Path) -> None:
    """The projects saved as files, into a new database."""
    for path in sorted(root.glob(f"prj_*/{RECORD_NAME}")):
        try:
            record = ProjectRecord.model_validate_json(path.read_text(encoding="utf-8"))
        except (OSError, ValueError) as exc:
            log.warning("%s could not be read and was left out: %s", path, exc)
            continue
        if _ID_PATTERN.fullmatch(record.id):
            db.execute(_SAVE, _values(record))


class ProjectStore:
    def __init__(self, root: Path) -> None:
        self.root = root
        self.database = ProjectDatabase(root, first=bring_in_files)

    def close(self) -> None:
        self.database.close()

    def get(self, project_id: str) -> ProjectRecord:
        rows = self.database.rows("SELECT * FROM projects WHERE id = ?", (project_id,))
        if not rows:
            raise ProjectNotFoundError(project_id)
        return _record(rows[0])

    def save(self, record: ProjectRecord) -> ProjectRecord:
        if not _ID_PATTERN.fullmatch(record.id):
            raise ProjectNotFoundError(record.id)
        with self.database.changing() as db:
            db.execute(_SAVE, _values(record))
        return record

    def update(self, project_id: str, **changes) -> ProjectRecord:
        with self.database.changing():
            return self.save(self.get(project_id).model_copy(update={**changes, "updated_at": now_utc()}))

    def list(self) -> list[ProjectRecord]:
        """Every project, the newest first."""
        # As dates: the text of one without microseconds sorts wrongly.
        return sorted((_record(r) for r in self.database.rows("SELECT * FROM projects")),
                      key=lambda p: p.created_at, reverse=True)

    def names(self) -> dict[str, str]:
        """What the user called each incident's project; those they never
        named are left out."""
        rows = self.database.rows("SELECT * FROM projects WHERE incident_id IS NOT NULL ORDER BY created_at")
        return {r["incident_id"]: r["name"] for r in rows if is_named(r["name"])}

    def delete(self, project_id: str) -> None:
        with self.database.changing() as db:
            if db.execute("DELETE FROM projects WHERE id = ?", (project_id,)).rowcount == 0:
                raise ProjectNotFoundError(project_id)

    def for_incident(self, incident_id: str, make: Callable[[], ProjectRecord]) -> tuple[ProjectRecord, bool]:
        """The project that has this incident, else a new one from ``make``;
        and whether it is new."""
        with self.database.changing():
            rows = self.database.rows("SELECT * FROM projects WHERE incident_id = ? ORDER BY created_at DESC LIMIT 1",
                                      (incident_id,))
            return (_record(rows[0]), False) if rows else (self.save(make()), True)

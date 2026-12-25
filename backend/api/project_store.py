"""File-based project storage: ``data/projects/<project_id>/project.json``."""

from __future__ import annotations

import re
import shutil
import threading
import uuid
from collections.abc import Callable
from pathlib import Path

from .files import move_into_place
from .incident_store import now_utc
from .project_models import ProjectRecord

RECORD_NAME = "project.json"
_ID_PATTERN = re.compile(r"^prj_[0-9a-f]{32}$")


class ProjectNotFoundError(KeyError):
    pass


def new_project_id() -> str:
    return "prj_" + uuid.uuid4().hex


class ProjectStore:
    def __init__(self, root: Path) -> None:
        self.root = root
        # Reading too: Windows cannot replace a file that is being read.
        self._lock = threading.RLock()

    def _path(self, project_id: str) -> Path:
        # The ID pattern also blocks path traversal ("..", separators).
        if not _ID_PATTERN.fullmatch(project_id):
            raise ProjectNotFoundError(project_id)
        return self.root / project_id / RECORD_NAME

    def get(self, project_id: str) -> ProjectRecord:
        path = self._path(project_id)
        with self._lock:
            try:
                text = path.read_text(encoding="utf-8")
            except FileNotFoundError:
                raise ProjectNotFoundError(project_id) from None
        return ProjectRecord.model_validate_json(text)

    def save(self, record: ProjectRecord) -> ProjectRecord:
        path = self._path(record.id)
        with self._lock:
            path.parent.mkdir(parents=True, exist_ok=True)
            temp = path.with_suffix(".json.tmp")
            temp.write_text(record.model_dump_json(indent=2), encoding="utf-8")
            move_into_place(temp, path)
        return record

    def update(self, project_id: str, **changes) -> ProjectRecord:
        with self._lock:
            return self.save(self.get(project_id).model_copy(update={**changes, "updated_at": now_utc()}))

    def list(self) -> list[ProjectRecord]:
        """Every project, the newest first."""
        out = []
        with self._lock:
            for path in self.root.glob(f"prj_*/{RECORD_NAME}"):
                try:
                    out.append(self.get(path.parent.name))
                except (ProjectNotFoundError, ValueError):
                    continue  # not one of ours, or damaged: the others still open
        return sorted(out, key=lambda p: p.created_at, reverse=True)

    def delete(self, project_id: str) -> None:
        with self._lock:
            self.get(project_id)
            shutil.rmtree(self._path(project_id).parent)

    def for_incident(self, incident_id: str, make: Callable[[], ProjectRecord]) -> tuple[ProjectRecord, bool]:
        """The project that has this incident, else a new one from ``make``;
        and whether it is new."""
        with self._lock:
            for record in self.list():
                if record.incident_id == incident_id:
                    return record, False
            return self.save(make()), True

"""Deleting a project, and putting it back.

Its moment goes to the incidents' trash with everything made for it
(``dev_files``), and the project itself beside it (``project.json``), so that
it comes back under its own name. Its earlier answers and the jobs that have
run stay in the project database until it is deleted for good.
"""

from __future__ import annotations

import logging
import re
from datetime import datetime

from pydantic import BaseModel, ConfigDict

from . import dev_files
from .incident_store import IncidentStore
from .project_models import ProjectRecord
from .project_store import ProjectNotFoundError, ProjectStore, is_named

PROJECT_NAME = "project.json"
log = logging.getLogger(__name__)


class DeletedProject(BaseModel):
    model_config = ConfigDict(extra="forbid")

    #: Its entry in the trash.
    id: str
    incident_id: str
    #: What it is called, or else its video and the moment in it.
    name: str
    size_bytes: int
    deleted_at: datetime


def _record(store: IncidentStore, entry_id: str) -> ProjectRecord | None:
    try:
        path = dev_files._entry_folder(store, entry_id) / PROJECT_NAME
        return ProjectRecord.model_validate_json(path.read_text(encoding="utf-8"))
    except (OSError, ValueError, dev_files.UnknownFileError):
        return None


def _deleted(store: IncidentStore, entry: dev_files.TrashEntry) -> DeletedProject:
    record = _record(store, entry.id)
    # Without a name of its own: its video and time, as the list of incidents has them.
    name = record.name if record is not None and is_named(record.name) else re.sub(r"\.\w{2,4}(?=, )", "", entry.title)
    return DeletedProject(id=entry.id, incident_id=entry.incident_id, name=name,
                          size_bytes=entry.size_bytes, deleted_at=entry.at)


def listed(store: IncidentStore) -> list[DeletedProject]:
    """The latest first."""
    return [_deleted(store, e) for e in dev_files.list_trash(store) if e.kind == "incident"]


def delete(state, project: ProjectRecord, incident_id: str | None) -> DeletedProject | None:
    """``None``: it had no moment, so there is nothing to put back."""
    store: IncidentStore = state.incident_store
    entry = None
    if incident_id is not None:
        entry = dev_files.remove_incident(store, incident_id)
        try:
            place = dev_files._entry_folder(store, entry.id)
            (place / PROJECT_NAME).write_text(project.model_dump_json(indent=2), encoding="utf-8")
        except OSError as exc:  # it comes back without its name
            log.warning("The project of %s could not be kept with it: %s", incident_id, exc)
        state.analyses.forget(incident_id)
    state.projects.delete(project.id)
    return _deleted(store, entry) if entry is not None else None


def put_back(state, entry_id: str) -> dev_files.TrashEntry:
    """Put something back from the trash, and its project if it has one."""
    store: IncidentStore = state.incident_store
    projects: ProjectStore = state.projects
    record = _record(store, entry_id)
    entry = dev_files.restore(store, entry_id)
    if record is not None and entry.kind == "incident":
        try:
            projects.get(record.id)  # there is one of that ID again: it stays as it is
        except ProjectNotFoundError:
            projects.save(record)
    return entry


def delete_for_good(state, entry_id: str) -> None:
    """With the earlier answers and jobs that were kept in case it was put back."""
    store: IncidentStore = state.incident_store
    entry = next((e for e in dev_files.list_trash(store) if e.id == entry_id), None)
    dev_files.delete_for_good(store, entry_id)
    if entry is not None and entry.kind == "incident" and not (store.root / entry.incident_id).exists():
        for kept in ("analyses", "answer_history", "job_history"):
            getattr(state, kept).forget(entry.incident_id)

"""The developer tools' own routes, under ``/api/dev``.

They give what the app's routes do not: an incident's files as they are on
disk (``dev_files``), its copies and removal, what the backend holds and is
doing, its log, and the list of every route. What the tools
(``apps/web/src/app/dev``) measure and make, they do with the app's routes.

Every route here needs the key (``dev_access``), and none is in the API docs.
"""

from __future__ import annotations

import os
import platform
import re
import shutil
import sys
import tempfile
from collections.abc import Callable
from datetime import datetime, timezone
from pathlib import Path
from typing import Annotated, Literal, TypeVar

from fastapi import APIRouter, Body, Depends, HTTPException, Request, status
from fastapi.responses import FileResponse
from pydantic import BaseModel, ConfigDict, Field, ValidationError
from starlette.background import BackgroundTask

from backend.vision.ground_positions.networks import SWITCH as GROUND_POSE_ENV

from . import deleted_projects, dev_files
from .database import DATABASE_NAME
from .dev_access import dev_only
from .dev_files import InUseError, StoredFile, TrashEntry, TrashError, UnknownFileError
from .dev_log import LogLine
from .gpu import give_back, release_others
from .incident_models import IncidentRecord
from .incident_store import IncidentNotFoundError, IncidentStore
from .jobs import is_worked_on
from .media import MEDIA_ROOTS_ENV, REPO_ROOT
from .stage_cache import CACHE_LIMIT_ENV, CACHE_NAME
from .video_registry import VideoNotFoundError
from .video_store import VideoStore

router = APIRouter(prefix="/api/dev", include_in_schema=False, dependencies=[Depends(dev_only)])

T = TypeVar("T")
_VIDEO_PATTERN = re.compile(r"^vid_[0-9a-f]{32}$")
_STARTED = datetime.now(timezone.utc)


class _Model(BaseModel):
    model_config = ConfigDict(extra="forbid")


def _store(request: Request) -> IncidentStore:
    return request.app.state.incident_store


def _try(act: Callable[..., T], *args) -> T:
    """``act``, with what can go wrong said as the API says it."""
    try:
        return act(*args)
    except IncidentNotFoundError:
        raise HTTPException(status.HTTP_404_NOT_FOUND, "Unknown incident id.") from None
    except UnknownFileError as exc:
        raise HTTPException(status.HTTP_404_NOT_FOUND, f"There is no such file here: {exc.args[0]}") from None
    except (InUseError, TrashError) as exc:
        raise HTTPException(status.HTTP_409_CONFLICT, str(exc)) from None


# --- what is running ------------------------------------------------------------------


class Job(_Model):
    kind: Literal["camera", "tracks", "ball", "scan", "calibration", "detection", "tracking", "reconstruction",
                  "refresh"]
    #: The incident's ID; a scan's own.
    id: str
    state: Literal["running", "failed", "done"]
    stage: str | None = None
    done: int
    total: int
    error: str | None = None


_FOLLOWING = (("camera", "camera_tracking"), ("tracks", "player_tracking"), ("ball", "ball_tracking"))


def _jobs(app) -> list[Job]:
    """Every background job since the backend started, the running ones first."""
    out: list[Job] = []
    for kind, name in _FOLLOWING:
        service = getattr(app.state, name)
        with service._lock:
            jobs = dict(service._jobs)
        out += [Job(kind=kind, id=key, state="running" if j.running else "failed" if j.error else "done",
                    stage=getattr(j.progress, "stage", None), done=j.progress.done, total=j.progress.total,
                    error=j.error) for key, j in jobs.items()]
    for key, view in app.state.pass_scans.views().items():
        going = view.state in ("running", "stopping")
        out.append(Job(kind="scan", id=key, state="running" if going else "failed" if view.error else "done",
                       stage=view.progress.stage, done=view.progress.done_frames, total=view.progress.total_frames,
                       error=view.error))
    # A project's jobs: the latest of each kind for an incident.
    latest = {(j.kind, j.incident_id): j for j in reversed(app.state.jobs.list())}
    out += [Job(kind=j.kind, id=j.incident_id, state="running" if j.active else "done" if j.state == "done" else "failed",
                stage="queued" if j.state == "queued" else j.stage, done=j.done, total=j.total,
                error="It was stopped." if j.state == "cancelled" else j.error) for j in latest.values()]
    return sorted(out, key=lambda j: j.state != "running")


def _not_while_followed(request: Request, incident_id: str) -> None:
    """A job saves its result when it ends: what is removed meanwhile would come back."""
    if is_worked_on(request.app, incident_id):
        raise HTTPException(status.HTTP_409_CONFLICT,
                            "Something is still being worked out for this incident. Wait for that.")


@router.get("/jobs")
def jobs(request: Request) -> list[Job]:
    return _jobs(request.app)


# --- an incident's files --------------------------------------------------------------


@router.get("/incidents/{incident_id}/files")
def incident_files(incident_id: str, request: Request) -> list[StoredFile]:
    return _try(dev_files.list_files, _store(request), incident_id)


@router.get("/incidents/{incident_id}/files/{name}")
def incident_file(incident_id: str, name: str, request: Request) -> FileResponse:
    return FileResponse(_try(dev_files.file_path, _store(request), incident_id, name),
                        headers={"Cache-Control": "no-cache"})


@router.put("/incidents/{incident_id}/files/{name}")
def edit_file(incident_id: str, name: str, data: Annotated[dict, Body()], request: Request) -> list[StoredFile]:
    """Replace a record with one edited by hand."""
    _not_while_followed(request, incident_id)
    try:
        _try(dev_files.replace_record, _store(request), incident_id, name, data)
    except ValidationError as exc:
        wrong = "; ".join(f"{'.'.join(map(str, e['loc'])) or 'record'}: {e['msg']}" for e in exc.errors()[:5])
        raise HTTPException(422, f"Not saved. {wrong}") from None
    except ValueError as exc:
        raise HTTPException(422, f"Not saved. {exc}") from None
    return incident_files(incident_id, request)


class Names(_Model):
    names: Annotated[list[str], Field(min_length=1, max_length=100)]


@router.post("/incidents/{incident_id}/files/remove")
def remove_files(incident_id: str, body: Names, request: Request) -> TrashEntry:
    _not_while_followed(request, incident_id)
    return _try(dev_files.remove_files, _store(request), incident_id, body.names)


@router.get("/incidents/{incident_id}/archive")
def archive(incident_id: str, request: Request) -> FileResponse:
    """Every file of the incident in one zip."""
    handle, name = tempfile.mkstemp(suffix=".zip")
    os.close(handle)
    path = Path(name)
    try:
        _try(dev_files.write_archive, _store(request), incident_id, path)
    except BaseException:
        path.unlink(missing_ok=True)
        raise
    return FileResponse(path, media_type="application/zip", filename=f"{incident_id}.zip",
                        background=BackgroundTask(path.unlink, missing_ok=True))


@router.post("/incidents/{incident_id}/copy", status_code=status.HTTP_201_CREATED)
def copy(incident_id: str, request: Request) -> IncidentRecord:
    return _try(dev_files.copy_incident, _store(request), incident_id)


@router.delete("/incidents/{incident_id}")
def remove_incident(incident_id: str, request: Request) -> TrashEntry:
    _not_while_followed(request, incident_id)
    return _try(dev_files.remove_incident, _store(request), incident_id)


@router.get("/trash")
def trash(request: Request) -> list[TrashEntry]:
    return dev_files.list_trash(_store(request))


@router.post("/trash/{entry_id}/restore")
def restore(entry_id: str, request: Request) -> TrashEntry:
    entry = next((e for e in dev_files.list_trash(_store(request)) if e.id == entry_id), None)
    if entry is not None:
        _not_while_followed(request, entry.incident_id)
    return _try(deleted_projects.put_back, request.app.state, entry_id)


@router.delete("/trash/{entry_id}")
def delete_for_good(entry_id: str, request: Request) -> list[TrashEntry]:
    _try(deleted_projects.delete_for_good, request.app.state, entry_id)
    return trash(request)


# --- videos ---------------------------------------------------------------------------


class VideoFileInfo(_Model):
    #: Its path below the video's folder.
    name: str
    size_bytes: int
    modified_at: datetime


class KnownVideo(_Model):
    """A video that incidents, or something saved about it, refer to."""

    id: str
    file_name: str | None
    source_path: str | None
    #: The file is where the incidents say it was.
    found: bool
    #: In this backend process: ``closed``, or how far opening it has got.
    state: Literal["closed", "probing", "ready", "failed"]
    incidents: list[str]
    files: list[VideoFileInfo]


def _video_folder(request: Request, video_id: str) -> Path:
    store: VideoStore = request.app.state.video_store
    if not _VIDEO_PATTERN.fullmatch(video_id):
        raise HTTPException(status.HTTP_404_NOT_FOUND, "Unknown video id.")
    return store.root / video_id


@router.get("/videos")
def videos(request: Request) -> list[KnownVideo]:
    store = _store(request)
    root = request.app.state.video_store.root
    known: dict[str, tuple[str | None, str | None, list[str]]] = {}
    for summary in store.list():
        video = store.get(summary.id).video
        known.setdefault(video.video_id, (video.file_name, video.source_path, []))[2].append(summary.id)
    for folder in root.iterdir() if root.is_dir() else ():
        if _VIDEO_PATTERN.fullmatch(folder.name):
            known.setdefault(folder.name, (None, None, []))
    out = []
    for video_id, (file_name, source, incidents) in known.items():
        try:
            entry = request.app.state.video_registry.get(video_id)
        except VideoNotFoundError:
            entry = None
        if file_name is None and entry is not None:
            file_name, source = entry.path.name, str(entry.path)
        folder = root / video_id
        files = [VideoFileInfo(name=p.relative_to(folder).as_posix(), size_bytes=p.stat().st_size,
                               modified_at=datetime.fromtimestamp(p.stat().st_mtime, timezone.utc))
                 for p in sorted(folder.rglob("*.json"))] if folder.is_dir() else []
        out.append(KnownVideo(id=video_id, file_name=file_name, source_path=source,
                              found=source is not None and Path(source).is_file(),
                              state=entry.status if entry is not None else "closed", incidents=incidents, files=files))
    return sorted(out, key=lambda v: (v.file_name is None, (v.file_name or v.id).lower()))


@router.get("/videos/{video_id}/files/{name:path}")
def video_file(video_id: str, name: str, request: Request) -> FileResponse:
    folder = _video_folder(request, video_id).resolve()
    path = (folder / name).resolve()
    if not path.is_relative_to(folder) or not path.is_file():
        raise HTTPException(status.HTTP_404_NOT_FOUND, "There is no such file here.")
    return FileResponse(path, headers={"Cache-Control": "no-cache"})


# --- the backend itself ---------------------------------------------------------------


class Gpu(_Model):
    device: str
    name: str
    #: What PyTorch holds, for models in use and for later.
    allocated_bytes: int
    reserved_bytes: int
    total_bytes: int


class Setting(_Model):
    name: str
    value: str
    #: From the environment, or the default.
    given: bool


class Storage(_Model):
    label: str
    path: str
    items: int
    size_bytes: int


class Backend(_Model):
    started_at: datetime
    python: str
    platform: str
    #: ``None``: not loaded yet, as nothing has needed it.
    torch: str | None
    gpu: Gpu | None
    #: The models in memory now.
    loaded: list[str]
    #: A body reconstruction is running.
    reconstructing: bool
    settings: list[Setting]
    storage: list[Storage]
    disk_free_bytes: int


def _torch() -> tuple[str | None, Gpu | None]:
    torch = sys.modules.get("torch")
    if torch is None:
        return None, None
    for name in ("cuda", "xpu"):
        backend = getattr(torch, name, None)
        if backend is not None and backend.is_available():
            properties = backend.get_device_properties(0)
            return torch.__version__, Gpu(device=name, name=properties.name, allocated_bytes=backend.memory_allocated(),
                                          reserved_bytes=backend.memory_reserved(),
                                          total_bytes=properties.total_memory)
    return torch.__version__, None


_SINGLE_MODELS = (
    ("automatic_calibration", "_calibrator", "Pitch-marking network"),
    ("detection", "_detector", "People detector"),
    ("poses", "_estimator", "Ground positions' pose network"),
    ("contact_poses", "_estimator", "Pass detection's pose network"),
    ("player_tracking", "_detector", "Player tracking's detector"),
    ("player_tracking", "_embedder", "Player tracking's appearance embedder"),
    ("ball_tracking", "_detector", "Ball detector"),
)


def _loaded(state) -> list[str]:
    out = []
    for service, attribute, label in _SINGLE_MODELS:
        # Both pose services are one when they use the same network.
        shared = service == "contact_poses" and state.contact_poses is state.poses
        if not shared and getattr(getattr(state, service), attribute, None) is not None:
            out.append(label)
    out += [f"Body landmarks: {name}" for name in list(state.pose_landmarks._models)]
    out += [f"3D bodies: {name}" for name in list(state.bodies._models)]
    return out


def _storage(label: str, folder: Path, items: Callable[[Path], bool]) -> Storage:
    size = 0
    for at, _, names in os.walk(folder):
        for name in names:
            try:
                size += os.stat(os.path.join(at, name)).st_size
            except OSError:
                continue  # gone since it was listed
    count = sum(1 for p in folder.iterdir() if items(p)) if folder.is_dir() else 0
    return Storage(label=label, path=str(folder), items=count, size_bytes=size)


@router.get("/backend")
def backend(request: Request) -> Backend:
    state = request.app.state
    version, gpu = _torch()
    incidents, video_root = state.incident_store.root, state.video_store.root
    settings = [
        (MEDIA_ROOTS_ENV, os.pathsep.join(map(str, state.media_roots))),
        ("OFFSIDE_INCIDENTS_DIR", str(incidents)),
        ("OFFSIDE_VIDEOS_DIR", str(video_root)),
        ("OFFSIDE_PROJECTS_DIR", str(state.projects.root)),
        ("OFFSIDE_CACHE_DIR", str(state.stage_cache.path.parent)),
        (CACHE_LIMIT_ENV, f"{state.stage_cache.limit_bytes / 2**30:g}"),
        (GROUND_POSE_ENV, state.poses.network.name),
    ]
    in_trash = _storage("Trash", incidents / dev_files.TRASH, Path.is_dir)
    everything = _storage("Incidents", incidents, lambda p: p.name.startswith("inc_"))
    disk = incidents if incidents.is_dir() else REPO_ROOT
    return Backend(
        started_at=_STARTED, python=platform.python_version(), platform=platform.platform(), torch=version, gpu=gpu,
        loaded=_loaded(state), reconstructing=state.bodies.lock.locked(),
        settings=[Setting(name=n, value=v, given=bool(os.environ.get(n, "").strip())) for n, v in settings],
        storage=[everything.model_copy(update={"size_bytes": everything.size_bytes - in_trash.size_bytes}),
                 _storage("Videos: ground settings and pass searches", video_root, Path.is_dir), in_trash,
                 _storage("Projects", state.projects.root, lambda p: p.name == DATABASE_NAME),
                 _storage("Cache: what the models found, can be deleted", state.stage_cache.path.parent,
                          lambda p: p.name == CACHE_NAME)],
        disk_free_bytes=shutil.disk_usage(disk).free)


@router.post("/models/release")
def release_models(request: Request) -> list[str]:
    """Drop every idle model; each is loaded again on its next use. Says what was dropped."""
    before = _loaded(request.app.state)
    release_others(request.app)
    service = request.app.state.bodies
    if service.lock.acquire(blocking=False):
        # Its own ``release_models`` drops only what a small GPU cannot hold beside the others.
        try:
            service._models.clear()
        finally:
            service.lock.release()
    give_back()
    after = _loaded(request.app.state)
    return [name for name in before if name not in after]


@router.get("/log")
def log(request: Request, after: int = 0) -> list[LogLine]:
    """The log's lines past number ``after``."""
    kept = request.app.state.dev_log
    return kept.after(after) if kept is not None else []


@router.get("/routes")
def routes(request: Request) -> dict:
    """Every route of the app, as OpenAPI describes them."""
    return request.app.openapi()

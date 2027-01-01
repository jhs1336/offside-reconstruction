"""A project as one file, to keep or to open on another computer.

It is an ordinary zip:

| In it | What |
|---|---|
| ``project.json`` | the project, the answers it has had and the jobs that have run (``Manifest``) |
| ``incident/`` | every file of its moment, as in ``data/incidents/{id}/`` |
| ``video_data/`` | the ground's settings and the pass searches of its video |
| ``video/`` | the video itself, if it was asked for |

The cache is left out: it can be made again, and is only of use where the same
models are.

``write`` gives the zip piece by piece, so that a video of any size needs no
room of its own. ``read_in`` trusts nothing in it: only files that this app
makes are taken, every record has to be a valid one of this incident, and no
name in the zip is used as a path. Either all of it comes in or nothing does.
"""

from __future__ import annotations

import json
import logging
import shutil
import uuid
import zipfile
import zlib
from collections.abc import Collection, Iterator, Mapping
from datetime import datetime
from pathlib import Path
from typing import BinaryIO, Literal

import cv2
import numpy as np
from pydantic import BaseModel, ConfigDict, ValidationError

from backend.vision.passes.models import ScanChunk
from backend.vision.video import fingerprint_file, pixel_sha256

from . import dev_files
from .answer_history import ArchivedAnswer
from .chosen_videos import readable
from .field_settings_models import FieldSettings
from .files import move_into_place
from .incident_models import IncidentRecord
from .incident_store import FRAME_NAME, RECORD_NAME, IncidentNotFoundError, IncidentStore, new_incident_id, now_utc
from .jobs import Job
from .media import MediaPathError, find_video, store_upload
from .pass_scan_models import PassScanRecord
from .project_models import ProjectRecord
from .project_store import ProjectNotFoundError, new_project_id
from .video_store import FIELD_SETTINGS_NAME, SCAN_NAME, ScanNotFoundError

FORMAT = "offside-project"
VERSION = 1
MANIFEST = "project.json"
SUFFIX = ".offside.zip"
#: The largest file taken from a project, but for its video. (Of the saved
#: incidents, the largest whole one is 35 MB.)
LARGEST = 512 << 20
MOST_FILES = 20_000
_PIECE = 1 << 20
_PNG, _GLB = b"\x89PNG\r\n\x1a\n", b"glTF"

log = logging.getLogger(__name__)


class ArchiveError(ValueError):
    """The file cannot be brought in; the message is for the user."""


class Manifest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    format: Literal["offside-project"] = FORMAT
    version: int = VERSION
    exported_at: datetime
    project: ProjectRecord
    #: The oldest first.
    answers: list[ArchivedAnswer] = []
    jobs: list[Job] = []


class ImportedProject(BaseModel):
    model_config = ConfigDict(extra="forbid")

    project_id: str
    #: ``None``: it had no moment yet.
    incident_id: str | None
    name: str
    #: This project was here already: what came in is a second one beside it.
    copy_of_one_here: bool
    #: Its video is on this computer. ``False``: put it in an allowed media
    #: folder, under any name, and it is found when the project is opened.
    video_found: bool
    #: Files left out, as this version does not know them.
    left_out: list[str]


# --- out ------------------------------------------------------------------------------


class _Pipe:
    """What a zip is written into, to be taken out again piece by piece."""

    def __init__(self) -> None:
        self._parts: list[bytes] = []
        self.size = 0

    def write(self, data) -> int:
        self._parts.append(bytes(data))
        self.size += len(data)
        return len(data)

    def flush(self) -> None:
        pass

    def take(self) -> bytes:
        parts, self._parts, self.size = self._parts, [], 0
        return b"".join(parts)


def _read(store: IncidentStore, incident_id: str, name: str) -> bytes | None:
    with store._lock:  # nothing is replaced while it is read
        try:
            return (store._folder(incident_id) / name).read_bytes()
        except FileNotFoundError:
            return None  # removed since


def unchanged(state, project: ProjectRecord, have: Mapping[str, int]) -> list[str]:
    """Which of these entries (by name, with their CRC-32) would be the same
    in the project's file as it is now: whoever has them need not be sent them
    again."""
    store, same = state.incident_store, []
    if project.incident_id is not None:
        for name, crc in have.items():
            folder, _, file = name.partition("/")
            if folder == "incident" and file in dev_files.KINDS and (
                    data := _read(store, project.incident_id, file)) is not None and zlib.crc32(data) == crc:
                same.append(name)
    return same


def entries(state, project: ProjectRecord, without: Collection[str] = ()) -> Iterator[tuple[str, bytes]]:
    """Everything in the file but ``MANIFEST`` and the video, by name."""
    if project.incident_id is not None:
        store: IncidentStore = state.incident_store
        for file in dev_files.list_files(store, project.incident_id):
            name = f"incident/{file.name}"
            if name not in without and (data := _read(store, project.incident_id, file.name)) is not None:
                yield name, data
    if project.video is not None:
        videos, video_id = state.video_store, project.video.video_id
        settings = videos.get_field_settings(video_id)
        if settings != FieldSettings(video_id=video_id):
            yield f"video_data/{FIELD_SETTINGS_NAME}", settings.model_dump_json(indent=2).encode()
        for scan in videos.list_scans(video_id):
            yield f"video_data/pass_scans/{scan.id}/{SCAN_NAME}", scan.model_dump_json(indent=2).encode()
            for chunk in videos.chunks(video_id, scan.id):
                yield (f"video_data/pass_scans/{scan.id}/{chunk.first_frame_index:08d}.json",
                       chunk.model_dump_json().encode())


def versions(state, project: ProjectRecord) -> dict[str, int]:
    """The CRC-32 of everything ``entries`` gives, as the file's own list has
    them: whoever has a file can tell whether the project is still as in it."""
    return {name: zlib.crc32(data) for name, data in entries(state, project)}


def write(state, project: ProjectRecord, video: Path | None, without: Collection[str] = ()) -> Iterator[bytes]:
    """The project's file. ``video``: put this one in it. ``without``: leave
    these entries out (``unchanged``)."""
    pipe = _Pipe()
    with zipfile.ZipFile(pipe, "w", zipfile.ZIP_DEFLATED, compresslevel=1) as archive:
        manifest = Manifest(exported_at=now_utc(), project=project)
        if project.incident_id is not None:
            manifest = manifest.model_copy(update={
                "answers": state.answer_history.archived(project.incident_id),
                "jobs": [j for j in state.jobs.past(project.incident_id) if not j.active]})
        archive.writestr(MANIFEST, manifest.model_dump_json(indent=1))
        yield pipe.take()
        for name, data in entries(state, project, without):
            archive.writestr(name, data)
            if pipe.size >= _PIECE:
                yield pipe.take()
        if video is not None:
            # A video does not get smaller.
            entry = zipfile.ZipInfo.from_file(video, f"video/{project.video.file_name}", strict_timestamps=False)
            entry.compress_type = zipfile.ZIP_STORED
            with video.open("rb") as source, archive.open(entry, "w", force_zip64=True) as target:
                while piece := source.read(_PIECE):
                    target.write(piece)
                    yield pipe.take()
    yield pipe.take()


# --- in -------------------------------------------------------------------------------


def _damaged(name: str) -> ArchiveError:
    return ArchiveError(f"{name} in this file is damaged, or was not made by this app. Nothing was brought in.")


def _bytes(archive: zipfile.ZipFile, name: str) -> bytes:
    info = archive.getinfo(name)
    if info.file_size > LARGEST:
        raise _damaged(name)
    try:
        with archive.open(info) as source:
            data = source.read(LARGEST + 1)
    except (zipfile.BadZipFile, RuntimeError, NotImplementedError, EOFError, OSError, ValueError) as exc:
        raise _damaged(name) from exc
    if len(data) > LARGEST:  # whatever it says of itself
        raise _damaged(name)
    return data


def _manifest(archive: zipfile.ZipFile) -> Manifest:
    if len(archive.infolist()) > MOST_FILES or MANIFEST not in archive.namelist():
        raise ArchiveError("This is not a project saved by this app.")
    try:
        data = json.loads(_bytes(archive, MANIFEST))
    except ValueError as exc:
        raise _damaged(MANIFEST) from exc
    if not isinstance(data, dict) or data.get("format") != FORMAT:
        raise ArchiveError("This is not a project saved by this app.")
    if not isinstance(data.get("version"), int) or data["version"] > VERSION:
        raise ArchiveError("This project was saved by a later version of the app. Update the app to open it.")
    try:
        return Manifest.model_validate(data)
    except ValidationError as exc:
        raise _damaged(MANIFEST) from exc


def _check_record(name: str, data: bytes, incident_id: str) -> None:
    model = dev_files.KINDS[name][2]
    if model is not None:
        try:
            record = model.model_validate_json(data)
        except ValidationError as exc:
            raise _damaged(name) from exc
        if getattr(record, "id" if name == RECORD_NAME else "incident_id") != incident_id:
            raise _damaged(name)
    elif not data.startswith(_PNG if name.endswith(".png") else _GLB):
        raise _damaged(name)


def _incident_files(archive: zipfile.ZipFile, incident_id: str) -> tuple[dict[str, bytes], list[str]]:
    """Every file of the moment, checked, and the names of those left out."""
    files: dict[str, bytes] = {}
    left_out = []
    for path in archive.namelist():
        folder, _, name = path.partition("/")
        if folder != "incident" or not name:
            continue
        if name not in dev_files.KINDS:
            left_out.append(name)
            continue
        files[name] = _bytes(archive, path)
        _check_record(name, files[name], incident_id)
    for name in dev_files.ESSENTIAL:
        if name not in files:
            raise _damaged(name)
    frame = cv2.imdecode(np.frombuffer(files[FRAME_NAME], np.uint8), cv2.IMREAD_COLOR)
    record = IncidentRecord.model_validate_json(files[RECORD_NAME])
    if frame is None or pixel_sha256(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)) != record.frame_image.pixel_sha256:
        raise _damaged(FRAME_NAME)
    return files, sorted(left_out)


def _video_data(archive: zipfile.ZipFile, video_id: str) -> tuple[FieldSettings | None, list[tuple[PassScanRecord, list[ScanChunk]]]]:
    names = archive.namelist()
    settings, scans = None, []
    try:
        path = f"video_data/{FIELD_SETTINGS_NAME}"
        if path in names:
            settings = FieldSettings.model_validate_json(_bytes(archive, path))
        for path in names:
            folder, _, name = path.rpartition("/")
            if not folder.startswith("video_data/pass_scans/") or name != SCAN_NAME:
                continue
            record = PassScanRecord.model_validate_json(_bytes(archive, path))
            if record.video_id != video_id or folder != f"video_data/pass_scans/{record.id}":
                raise _damaged(path)
            scans.append((record, [ScanChunk.model_validate_json(_bytes(archive, p)) for p in sorted(names)
                                   if p.rpartition("/")[0] == folder and p != path]))
    except ValidationError as exc:
        raise _damaged("video_data") from exc
    if settings is not None and settings.video_id != video_id:
        raise _damaged(FIELD_SETTINGS_NAME)
    return settings, scans


def _free_incident_id(store: IncidentStore, wanted: str) -> str:
    try:
        there = store._folder(wanted).exists()
    except IncidentNotFoundError:
        raise _damaged(MANIFEST) from None
    return new_incident_id() if there or any(e.incident_id == wanted for e in dev_files.list_trash(store)) else wanted


def read_in(state, source: BinaryIO) -> ImportedProject:
    """Bring a project in. Where it, or its moment, is here already (or in the
    trash), what comes in gets new IDs and changes nothing of the one here."""
    try:
        archive = zipfile.ZipFile(source)
    except (zipfile.BadZipFile, OSError, ValueError) as exc:
        raise ArchiveError("This is not a project saved by this app.") from exc
    with archive:
        manifest = _manifest(archive)
        project, store, projects = manifest.project, state.incident_store, state.projects
        try:
            projects.get(project.id)
            here = True
        except ProjectNotFoundError:
            here = False
        old_id, new_id, files, left_out = project.incident_id, None, {}, []
        if old_id is not None:
            if project.video is None:
                raise _damaged(MANIFEST)
            new_id = _free_incident_id(store, old_id)
            files, left_out = _incident_files(archive, old_id)
            if IncidentRecord.model_validate_json(files[RECORD_NAME]).video.video_id != project.video.video_id:
                raise _damaged(RECORD_NAME)
        settings, scans = _video_data(archive, project.video.video_id) if project.video is not None else (None, [])

        now = now_utc()
        copy = here or new_id != old_id
        project_id = new_project_id() if here else project.id
        record = project.model_copy(update={"id": project_id, "incident_id": new_id, "updated_at": now,
                                            "name": f"{project.name[:190]} (copy)" if copy else project.name})
        # What has been put somewhere, to be taken away again if the rest does not work.
        undo: list[Path] = []
        try:
            found = None
            if project.video is not None:
                found, record = _bring_video(state, archive, record, undo)
            if new_id is not None:
                folder = store.root / new_id
                staging = store.root / f".staging-{uuid.uuid4().hex}"
                undo.append(staging)
                staging.mkdir(parents=True)
                for name, data in files.items():
                    if name.endswith(".json"):
                        # Records name their incident, some of them in the addresses of its files too.
                        data = data.replace(old_id.encode(), new_id.encode())
                    (staging / name).write_bytes(data)
                move_into_place(staging, folder)
                undo.append(folder)
                if found is not None:
                    store.move_video(new_id, found)
            with projects.database.changing():
                projects.save(record)
                if new_id is not None:
                    state.answer_history.bring_in(new_id, [
                        ArchivedAnswer.model_validate_json(a.model_dump_json().replace(old_id, new_id))
                        for a in manifest.answers])
                    state.job_history.bring_in([j.model_copy(update={
                        "id": "job_" + uuid.uuid4().hex, "project_id": project_id, "incident_id": new_id,
                        "result_url": j.result_url.replace(old_id, new_id)}) for j in manifest.jobs if not j.active])
        except BaseException:
            for path in undo:
                shutil.rmtree(path, ignore_errors=True) if path.is_dir() else path.unlink(missing_ok=True)
            raise
    _keep_video_data(state.video_store, settings, scans)
    return ImportedProject(project_id=project_id, incident_id=new_id, name=record.name, copy_of_one_here=copy,
                           video_found=found is not None, left_out=left_out)


def _bring_video(state, archive: zipfile.ZipFile, project: ProjectRecord, undo: list[Path]) -> tuple[Path | None, ProjectRecord]:
    """The project's video: the one on this computer, else the one in the file."""
    video, roots = project.video, readable(state)
    path, origin = find_video(roots, video.video_id, video.path), "import"
    inside = [n for n in archive.namelist() if n.startswith("video/") and not n.endswith("/")]
    if path is None and inside:
        if archive.getinfo(inside[0]).compress_type != zipfile.ZIP_STORED:  # it could be of any size
            raise _damaged(inside[0])

        def check(candidate: Path) -> None:
            if fingerprint_file(candidate).video_id != video.video_id:
                raise _damaged(inside[0])

        folder = roots[0] / "uploads" / project.id
        try:
            with archive.open(inside[0]) as source:
                path, origin = store_upload(source, inside[0], folder, check), "upload"
        except (zipfile.BadZipFile, EOFError, MediaPathError) as exc:
            raise _damaged(inside[0]) from exc
        finally:
            if path is None:
                shutil.rmtree(folder, ignore_errors=True)
        undo.append(folder)
    if path is None:
        return None, project
    return path, project.model_copy(update={"video": video.model_copy(update={
        "path": str(path), "file_name": path.name, "origin": origin})})


def _keep_video_data(videos, settings: FieldSettings | None, scans) -> None:
    """What is saved here already about the video stays as it is."""
    try:
        if settings is not None and videos.get_field_settings(settings.video_id) == FieldSettings(video_id=settings.video_id):
            videos.save_field_settings(settings)
        for record, chunks in scans:
            try:
                videos.get_scan(record.video_id, record.id)
            except ScanNotFoundError:
                for chunk in chunks:
                    videos.save_chunk(record.video_id, record.id, chunk)
                videos.save_scan(record)
    except (OSError, ValueError, ScanNotFoundError) as exc:  # it can be made again
        log.warning("The pass searches of the project's video could not be saved: %s", exc)

"""An incident's files, for the developer tools: list, edit, copy, remove.

Nothing here deletes at once. What is removed or replaced goes to
``<incidents>/.trash/<entry>/`` (``entry.json`` says what it was, ``content``
holds it), from where it can be put back. Only :func:`delete_for_good`, called
on one entry of the trash, deletes.

Files are moved within one disk and under the store's lock, so no reader
finds half a file, and a move that fails part way is undone.
"""

from __future__ import annotations

import json
import os
import re
import shutil
import uuid
import zipfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict

from .ball_tracking_models import BallTrackRecord
from .body_models import BodyRecord
from .calibration_models import CalibrationRecord
from .camera_tracking_models import CameraTrackRecord
from .detection_models import DetectionRecord
from .ground_position_models import FrameGroundRecord, TrackGroundRecord, TrackPoseRecord
from .incident_models import IncidentRecord
from .incident_store import (
    BALL_TRACK_NAME,
    BODIES_MESH_NAME,
    BODIES_NAME,
    CALIBRATION_NAME,
    CAMERA_TRACK_NAME,
    DEBUG_IMAGE_NAME,
    DETECTIONS_DEBUG_NAME,
    DETECTIONS_NAME,
    FRAME_NAME,
    GROUND_POSITIONS_NAME,
    PLAYER_TRACKS_NAME,
    POSE_LANDMARKS_NAME,
    RECORD_NAME,
    SCENE_MESH_NAME,
    SCENE_NAME,
    SELECTION_NAME,
    TEAMS_NAME,
    TRACK_POSES_NAME,
    TRACK_POSITIONS_NAME,
    TRACK_TEAMS_NAME,
    VERDICT_NAME,
    WORKSPACE_NAME,
    WORLD_NAME,
    IncidentNotFoundError,
    IncidentStore,
    new_incident_id,
)
from .player_tracking_models import PlayerTrackRecord
from .pose_landmark_models import FrameLandmarkRecord
from .scene_models import FinalSceneRecord
from .selection_models import SelectionRecord
from .team_models import FrameTeamRecord, TrackTeamRecord
from .verdict_models import VerdictRecord
from .workspace_models import WorkspaceRecord
from .world_models import WorldRecord

TRASH = ".trash"
_ENTRY_PATTERN = re.compile(r"^\d{8}T\d{6}-[0-9a-f]{8}$")
#: An incident is nothing without these: they go only with the whole of it.
ESSENTIAL = frozenset({RECORD_NAME, FRAME_NAME})

#: What each file is, the stage of ``pipeline`` it belongs to, and the record it holds.
KINDS: dict[str, tuple[str, str | None, type[BaseModel] | None]] = {
    RECORD_NAME: ("The incident: its video, frame and note", None, IncidentRecord),
    FRAME_NAME: ("The chosen frame", None, None),
    CALIBRATION_NAME: ("Pitch", "pitch", CalibrationRecord),
    DEBUG_IMAGE_NAME: ("Pitch, drawn for checking", "pitch", None),
    DETECTIONS_NAME: ("People and ball in the frame", "people", DetectionRecord),
    DETECTIONS_DEBUG_NAME: ("People and ball, drawn for checking", "people", None),
    TEAMS_NAME: ("Teams", "teams", FrameTeamRecord),
    GROUND_POSITIONS_NAME: ("Where people stand", "feet", FrameGroundRecord),
    CAMERA_TRACK_NAME: ("Camera through the shot", "camera", CameraTrackRecord),
    PLAYER_TRACKS_NAME: ("Players through the frames", "tracks", PlayerTrackRecord),
    TRACK_POSES_NAME: ("Their keypoints", "tracks", TrackPoseRecord),
    TRACK_TEAMS_NAME: ("Their teams", "tracks", TrackTeamRecord),
    TRACK_POSITIONS_NAME: ("Where they ran", "places", TrackGroundRecord),
    BALL_TRACK_NAME: ("Ball through the frames", "ball", BallTrackRecord),
    POSE_LANDMARKS_NAME: ("Body landmarks", "landmarks", FrameLandmarkRecord),
    SELECTION_NAME: ("Corrections made by hand", None, SelectionRecord),
    WORKSPACE_NAME: ("Names and progress", None, WorkspaceRecord),
    VERDICT_NAME: ("What was decided", None, VerdictRecord),
    WORLD_NAME: ("World scene, as stored", None, WorldRecord),
    SCENE_NAME: ("Final scene, as stored", None, FinalSceneRecord),
    SCENE_MESH_NAME: ("Final scene's meshes", None, None),
    **{BODIES_NAME.format(approach=a): (f"Bodies, {a}", "bodies", BodyRecord)
       for a in ("hybrid", "appearance", "geometric")},
    **{BODIES_MESH_NAME.format(approach=a): (f"Bodies, {a}: meshes", "bodies", None)
       for a in ("hybrid", "appearance", "geometric")},
}


class _Model(BaseModel):
    model_config = ConfigDict(extra="forbid")


class StoredFile(_Model):
    name: str
    #: What it is; ``None`` for a file this version does not know.
    label: str | None
    stage: str | None
    size_bytes: int
    modified_at: datetime
    #: Holds a record that can be edited by hand.
    editable: bool
    removable: bool


class TrashEntry(_Model):
    id: str
    #: ``incident``: the whole of it. ``files``: some of its files.
    kind: Literal["incident", "files"]
    incident_id: str
    #: Which incident that was, to a person: its video and time.
    title: str
    names: list[str]
    size_bytes: int
    at: datetime


class InUseError(RuntimeError):
    """Windows will not move a file that something has open."""


class TrashError(RuntimeError):
    """The entry cannot be put back as things are; the message is for the user."""


class UnknownFileError(KeyError):
    pass


# --- reading --------------------------------------------------------------------------


def folder_of(store: IncidentStore, incident_id: str) -> Path:
    folder = store._folder(incident_id)
    if not (folder / RECORD_NAME).is_file():
        raise IncidentNotFoundError(incident_id)
    return folder


def _names(folder: Path) -> list[str]:
    return sorted(p.name for p in folder.iterdir() if p.is_file() and p.suffix != ".tmp")


def list_files(store: IncidentStore, incident_id: str) -> list[StoredFile]:
    """The incident's files, in the order they are made in."""
    folder = folder_of(store, incident_id)
    out = []
    for name in _names(folder):
        label, stage, model = KINDS.get(name, (None, None, None))
        stat = (folder / name).stat()
        out.append(StoredFile(name=name, label=label, stage=stage, size_bytes=stat.st_size,
                              modified_at=datetime.fromtimestamp(stat.st_mtime, timezone.utc),
                              editable=model is not None, removable=name not in ESSENTIAL))
    order = {name: i for i, name in enumerate(KINDS)}
    return sorted(out, key=lambda f: (order.get(f.name, len(order)), f.name))


def file_path(store: IncidentStore, incident_id: str, name: str) -> Path:
    folder = folder_of(store, incident_id)
    if name not in _names(folder):  # also refuses "..", separators and other folders
        raise UnknownFileError(name)
    return folder / name


def write_archive(store: IncidentStore, incident_id: str, target: Path) -> None:
    """Every file of the incident in one zip."""
    folder = folder_of(store, incident_id)
    with store._lock, zipfile.ZipFile(target, "w", zipfile.ZIP_DEFLATED, compresslevel=1) as archive:
        for name in _names(folder):
            archive.write(folder / name, f"{incident_id}/{name}")


# --- the trash ------------------------------------------------------------------------


def _move_all(moves: list[tuple[Path, Path]]) -> None:
    """Every move or none of them."""
    done: list[tuple[Path, Path]] = []
    try:
        for source, target in moves:
            os.replace(source, target)
            done.append((source, target))
    except OSError as exc:
        for source, target in reversed(done):
            os.replace(target, source)
        if isinstance(exc, PermissionError):
            raise InUseError("Something has one of these files open. Try again in a moment.") from exc
        raise


def _title(folder: Path) -> str:
    try:
        record = IncidentRecord.model_validate(json.loads((folder / RECORD_NAME).read_text(encoding="utf-8")))
    except (OSError, ValueError):
        return ""
    minutes, seconds = divmod(record.timing.time_s, 60)
    return f"{record.video.file_name}, {int(minutes)}:{seconds:05.2f}"


def _trash(store: IncidentStore, incident_id: str, names: list[str] | None) -> TrashEntry:
    """Move files, or with ``None`` the whole incident, to the trash. The caller holds the lock."""
    folder = store._folder(incident_id)
    now = datetime.now(timezone.utc)
    moved = _names(folder) if names is None else names
    entry = TrashEntry(id=f"{now:%Y%m%dT%H%M%S}-{uuid.uuid4().hex[:8]}", kind="incident" if names is None else "files",
                       incident_id=incident_id, title=_title(folder), names=moved,
                       size_bytes=sum((folder / n).stat().st_size for n in moved), at=now)
    place = store.root / TRASH / entry.id
    place.mkdir(parents=True)
    try:
        (place / "entry.json").write_text(entry.model_dump_json(indent=2), encoding="utf-8")
        if names is None:
            _move_all([(folder, place / "content")])
        else:
            (place / "content").mkdir()
            _move_all([(folder / n, place / "content" / n) for n in names])
    except BaseException:
        shutil.rmtree(place, ignore_errors=True)  # everything is back where it was
        raise
    return entry


def remove_files(store: IncidentStore, incident_id: str, names: list[str]) -> TrashEntry:
    folder = folder_of(store, incident_id)
    there = _names(folder)
    for name in names:
        if name not in there or name in ESSENTIAL:
            raise UnknownFileError(name)
    with store._lock:
        return _trash(store, incident_id, sorted(set(names)))


def remove_incident(store: IncidentStore, incident_id: str) -> TrashEntry:
    folder_of(store, incident_id)
    with store._lock:
        return _trash(store, incident_id, None)


def _entry_folder(store: IncidentStore, entry_id: str) -> Path:
    place = store.root / TRASH / entry_id
    if not _ENTRY_PATTERN.fullmatch(entry_id) or not (place / "entry.json").is_file():
        raise UnknownFileError(entry_id)
    return place


def _entry(place: Path) -> TrashEntry:
    return TrashEntry.model_validate(json.loads((place / "entry.json").read_text(encoding="utf-8")))


def list_trash(store: IncidentStore) -> list[TrashEntry]:
    """What was removed, the latest first."""
    root = store.root / TRASH
    if not root.is_dir():
        return []
    out = [_entry(p) for p in root.iterdir() if _ENTRY_PATTERN.fullmatch(p.name) and (p / "entry.json").is_file()]
    return sorted(out, key=lambda e: e.at, reverse=True)


def restore(store: IncidentStore, entry_id: str) -> TrashEntry:
    """Put an entry back. Files made since in its place go to the trash in turn."""
    place = _entry_folder(store, entry_id)
    entry = _entry(place)
    folder = store._folder(entry.incident_id)
    with store._lock:
        if entry.kind == "incident":
            if folder.exists():
                raise TrashError("There is an incident with this ID already.")
            _move_all([(place / "content", folder)])
        else:
            if not (folder / RECORD_NAME).is_file():
                raise TrashError("The incident these files belong to is gone. Put it back first.")
            newer = [n for n in entry.names if (folder / n).exists()]
            aside = _trash(store, entry.incident_id, newer) if newer else None
            try:
                _move_all([(place / "content" / n, folder / n) for n in entry.names])
            except BaseException:
                if aside is not None:
                    kept = store.root / TRASH / aside.id
                    _move_all([(kept / "content" / n, folder / n) for n in newer])
                    shutil.rmtree(kept)
                raise
        shutil.rmtree(place)
    return entry


def delete_for_good(store: IncidentStore, entry_id: str) -> None:
    shutil.rmtree(_entry_folder(store, entry_id))


# --- changing -------------------------------------------------------------------------


def replace_record(store: IncidentStore, incident_id: str, name: str, data: object) -> None:
    """Save a record edited by hand, if it is still a valid one of this
    incident (``ValueError`` otherwise). The one before goes to the trash."""
    path = file_path(store, incident_id, name)
    model = KINDS.get(name, (None, None, None))[2]
    if model is None:
        raise UnknownFileError(name)
    record = model.model_validate(data)
    if getattr(record, "id" if name == RECORD_NAME else "incident_id") != incident_id:
        raise ValueError("The record names another incident.")
    temp = path.with_suffix(".json.tmp")
    with store._lock:
        temp.write_text(record.model_dump_json(indent=2 if name in (RECORD_NAME, CALIBRATION_NAME) else None),
                        encoding="utf-8")
        try:
            _trash(store, incident_id, [name])
            os.replace(temp, path)
        finally:
            temp.unlink(missing_ok=True)


def copy_incident(store: IncidentStore, incident_id: str) -> IncidentRecord:
    """A second incident with everything this one has, to try things on."""
    folder = folder_of(store, incident_id)
    new_id = new_incident_id()
    staging = store.root / f".staging-{new_id}"
    staging.mkdir()
    try:
        with store._lock:
            for name in _names(folder):
                if name.endswith(".json"):
                    # Records name their incident, some of them in the addresses of its files too.
                    text = (folder / name).read_bytes().replace(incident_id.encode(), new_id.encode())
                    (staging / name).write_bytes(text)
                    shutil.copystat(folder / name, staging / name)
                else:
                    shutil.copy2(folder / name, staging / name)
        path = staging / RECORD_NAME
        record = IncidentRecord.model_validate(json.loads(path.read_text(encoding="utf-8")))
        note = f"Copy. {record.annotations.note}".strip()
        record = record.model_copy(update={
            "created_at": datetime.now(timezone.utc),  # first in the list, as the newest
            "annotations": record.annotations.model_copy(update={"note": note}),
        })
        path.write_text(record.model_dump_json(indent=2), encoding="utf-8")
        os.replace(staging, store.root / new_id)
    except BaseException:
        shutil.rmtree(staging, ignore_errors=True)
        raise
    return record

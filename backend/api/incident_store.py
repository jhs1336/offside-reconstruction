"""File-based incident storage under ``data/incidents/<incident_id>/``.

Each incident folder holds ``incident.json`` and a lossless ``frame.png``,
and once made, ``calibration.json`` (with its debug image,
``calibration_debug.png``), ``camera_track.json``, ``detections.json``
(with its debug image, ``detections_debug.png``), ``teams.json`` (the
incident frame's teams), ``player_tracks.json`` and
``player_track_teams.json``, ``ball_track.json``, ``selection.json``
(the user's corrections of the offside selection), and each 3D body
reconstruction's ``bodies_{approach}.json`` with its meshes,
``bodies_{approach}.glb``, the stored world scene (``world.json``), and the
names and progress of whoever works on it (``workspace.json``), and what
they decided (``verdict.json``).
New incidents are written to a temporary folder and renamed into place, so a
crash never leaves a half-written incident. The frame image is never
rewritten; only the annotations in ``incident.json`` can change, and those
are replaced atomically. Which project an incident belongs to is in the
project database (``database``).
"""

from __future__ import annotations

import contextlib
import json
import os
import re
import shutil
import threading
import uuid
from collections.abc import Callable
from datetime import datetime, timezone
from pathlib import Path

from .calibration_models import CalibrationRecord
from .ball_tracking_models import BallTrackRecord
from .body_models import BodyRecord
from .camera_tracking_models import CameraTrackRecord
from .detection_models import DetectionRecord
from .files import move_into_place
from .player_tracking_models import PlayerTrackRecord
from .team_models import FrameTeamRecord, TrackTeamRecord
from .ground_position_models import FrameGroundRecord, TrackGroundRecord, TrackPoseRecord
from .pose_landmark_models import FrameLandmarkRecord
from .selection_models import SelectionRecord
from .verdict_models import VerdictRecord
from .workspace_models import WorkspaceRecord
from .world_models import WorldRecord
from .scene_models import FinalSceneRecord
from .incident_models import (
    CandidateReceiver,
    AnnotationPoint,
    Annotations,
    AnnotationsInput,
    IncidentRecord,
    IncidentSummary,
)

RECORD_NAME = "incident.json"
FRAME_NAME = "frame.png"
CALIBRATION_NAME = "calibration.json"
CAMERA_TRACK_NAME = "camera_track.json"
DEBUG_IMAGE_NAME = "calibration_debug.png"
DETECTIONS_NAME = "detections.json"
DETECTIONS_DEBUG_NAME = "detections_debug.png"
PLAYER_TRACKS_NAME = "player_tracks.json"
TEAMS_NAME = "teams.json"
TRACK_TEAMS_NAME = "player_track_teams.json"
GROUND_POSITIONS_NAME = "ground_positions.json"
POSE_LANDMARKS_NAME = "pose_landmarks.json"
TRACK_POSES_NAME = "player_track_poses.json"
TRACK_POSITIONS_NAME = "player_track_positions.json"
SELECTION_NAME = "selection.json"
BALL_TRACK_NAME = "ball_track.json"
BODIES_NAME = "bodies_{approach}.json"
BODIES_MESH_NAME = "bodies_{approach}.glb"
#: How a preview's bodies are made (``BodyRecord.preview``).
PREVIEW_APPROACH = "appearance"
WORLD_NAME = "world.json"
WORKSPACE_NAME = "workspace.json"
VERDICT_NAME = "verdict.json"
SCENE_NAME = "scene.json"
SCENE_MESH_NAME = "scene_bodies.glb"
_ID_PATTERN = re.compile(r"^inc_[0-9a-f]{32}$")


class IncidentNotFoundError(KeyError):
    pass


def now_utc() -> datetime:
    return datetime.now(timezone.utc)


def new_incident_id() -> str:
    return "inc_" + uuid.uuid4().hex


def build_annotations(data: AnnotationsInput, width: int, height: int) -> Annotations:
    """Validate points against the frame size and give each an ID."""
    stamp = now_utc()
    points = []
    for point in data.points:
        if not (0 <= point.x <= width and 0 <= point.y <= height):
            raise ValueError(
                f"Point ({point.x}, {point.y}) is outside the {width}x{height} frame."
            )
        points.append(
            AnnotationPoint(
                id="pt_" + uuid.uuid4().hex[:12],
                label=point.label.strip(),
                x=point.x,
                y=point.y,
                created_at=stamp,
            )
        )
    return Annotations(note=data.note, points=points, updated_at=stamp)


class IncidentStore:
    def __init__(self, root: Path) -> None:
        self.root = root
        self._lock = threading.Lock()
        #: Held while a workspace is read, changed and saved.
        self._workspaces = threading.Lock()
        #: Held while the incident frame's people are read, changed and saved:
        #: by the user, by finding them again, and when tracking ends (``put_back``).
        self.people = threading.RLock()

    def _folder(self, incident_id: str) -> Path:
        # The ID pattern also blocks path traversal ("..", separators).
        if not _ID_PATTERN.fullmatch(incident_id):
            raise IncidentNotFoundError(incident_id)
        return self.root / incident_id

    def create(self, record: IncidentRecord, frame_png: bytes) -> IncidentRecord:
        folder = self._folder(record.id)
        self.root.mkdir(parents=True, exist_ok=True)
        staging = self.root / f".staging-{record.id}"
        staging.mkdir()
        try:
            (staging / FRAME_NAME).write_bytes(frame_png)
            (staging / RECORD_NAME).write_text(
                record.model_dump_json(indent=2), encoding="utf-8"
            )
            if folder.exists():
                raise FileExistsError(f"Incident {record.id} already exists.")
            move_into_place(staging, folder)
        except BaseException:
            shutil.rmtree(staging, ignore_errors=True)
            raise
        return record

    def get(self, incident_id: str) -> IncidentRecord:
        path = self._folder(incident_id) / RECORD_NAME
        try:
            text = path.read_text(encoding="utf-8")
        except FileNotFoundError:
            raise IncidentNotFoundError(incident_id) from None
        return IncidentRecord.model_validate(json.loads(text))

    def frame_path(self, incident_id: str) -> Path:
        path = self._folder(incident_id) / FRAME_NAME
        if not path.is_file():
            raise IncidentNotFoundError(incident_id)
        return path

    def update_annotations(self, incident_id: str, data: AnnotationsInput) -> IncidentRecord:
        with self._lock:
            record = self.get(incident_id)
            annotations = build_annotations(
                data, record.frame_image.width, record.frame_image.height
            )
            updated = record.model_copy(update={"annotations": annotations})
            path = self._folder(incident_id) / RECORD_NAME
            temp = path.with_suffix(".json.tmp")
            temp.write_text(updated.model_dump_json(indent=2), encoding="utf-8")
            os.replace(temp, path)
        return updated

    def get_calibration(self, incident_id: str) -> CalibrationRecord:
        path = self._folder(incident_id) / CALIBRATION_NAME
        try:
            text = path.read_text(encoding="utf-8")
        except FileNotFoundError:
            raise IncidentNotFoundError(incident_id) from None
        return CalibrationRecord.model_validate(json.loads(text))

    def save_calibration(self, record: CalibrationRecord) -> CalibrationRecord:
        """Replace the incident's calibration atomically."""
        self._replace(record.incident_id, CALIBRATION_NAME, record.model_dump_json(indent=2))
        return record

    def save_debug_image(self, incident_id: str, png: bytes, name: str = DEBUG_IMAGE_NAME) -> None:
        """Replace a debug image (by default the calibration's) atomically."""
        with self._lock:
            folder = self._folder(incident_id)
            if not (folder / RECORD_NAME).is_file():
                raise IncidentNotFoundError(incident_id)
            path = folder / name
            temp = path.with_suffix(".png.tmp")
            temp.write_bytes(png)
            os.replace(temp, path)

    def debug_image_path(self, incident_id: str, name: str = DEBUG_IMAGE_NAME) -> Path:
        path = self._folder(incident_id) / name
        if not path.is_file():
            raise IncidentNotFoundError(incident_id)
        return path

    def get_detections(self, incident_id: str) -> DetectionRecord:
        path = self._folder(incident_id) / DETECTIONS_NAME
        try:
            text = path.read_text(encoding="utf-8")
        except FileNotFoundError:
            raise IncidentNotFoundError(incident_id) from None
        return DetectionRecord.model_validate(json.loads(text))

    def save_detections(self, record: DetectionRecord, debug_png: bytes | None = None) -> DetectionRecord:
        """Replace the incident's detections (and their debug image) atomically."""
        self._replace(record.incident_id, DETECTIONS_NAME, record.model_dump_json())
        if debug_png is not None:
            self.save_debug_image(record.incident_id, debug_png, DETECTIONS_DEBUG_NAME)
        return record

    def get_camera_track(self, incident_id: str) -> CameraTrackRecord:
        path = self._folder(incident_id) / CAMERA_TRACK_NAME
        try:
            text = path.read_text(encoding="utf-8")
        except FileNotFoundError:
            raise IncidentNotFoundError(incident_id) from None
        return CameraTrackRecord.model_validate(json.loads(text))

    def save_camera_track(self, record: CameraTrackRecord) -> CameraTrackRecord:
        """Replace the incident's camera track atomically."""
        self._replace(record.incident_id, CAMERA_TRACK_NAME, record.model_dump_json())
        return record

    def get_player_tracks(self, incident_id: str) -> PlayerTrackRecord:
        path = self._folder(incident_id) / PLAYER_TRACKS_NAME
        try:
            text = path.read_text(encoding="utf-8")
        except FileNotFoundError:
            raise IncidentNotFoundError(incident_id) from None
        return PlayerTrackRecord.model_validate(json.loads(text))

    def save_player_tracks(self, record: PlayerTrackRecord) -> PlayerTrackRecord:
        """Replace the incident's player tracks atomically."""
        self._replace(record.incident_id, PLAYER_TRACKS_NAME, record.model_dump_json())
        return record

    def get_ball_track(self, incident_id: str) -> BallTrackRecord:
        return BallTrackRecord.model_validate(json.loads(self._read(incident_id, BALL_TRACK_NAME)))

    def save_ball_track(self, record: BallTrackRecord) -> BallTrackRecord:
        """Replace the incident's ball track atomically."""
        self._replace(record.incident_id, BALL_TRACK_NAME, record.model_dump_json())
        return record

    def get_frame_teams(self, incident_id: str) -> FrameTeamRecord:
        return FrameTeamRecord.model_validate(json.loads(self._read(incident_id, TEAMS_NAME)))

    def save_frame_teams(self, record: FrameTeamRecord) -> FrameTeamRecord:
        """Replace the incident frame's teams atomically."""
        self._replace(record.incident_id, TEAMS_NAME, record.model_dump_json())
        return record

    def get_track_teams(self, incident_id: str) -> TrackTeamRecord:
        return TrackTeamRecord.model_validate(json.loads(self._read(incident_id, TRACK_TEAMS_NAME)))

    def save_track_teams(self, record: TrackTeamRecord) -> TrackTeamRecord:
        """Replace the teams of the incident's tracks atomically."""
        self._replace(record.incident_id, TRACK_TEAMS_NAME, record.model_dump_json())
        return record

    def get_ground_positions(self, incident_id: str) -> FrameGroundRecord:
        return FrameGroundRecord.model_validate(json.loads(self._read(incident_id, GROUND_POSITIONS_NAME)))

    def save_ground_positions(self, record: FrameGroundRecord) -> FrameGroundRecord:
        """Replace the incident frame's ground positions atomically."""
        self._replace(record.incident_id, GROUND_POSITIONS_NAME, record.model_dump_json())
        return record

    def get_pose_landmarks(self, incident_id: str) -> FrameLandmarkRecord:
        return FrameLandmarkRecord.model_validate(json.loads(self._read(incident_id, POSE_LANDMARKS_NAME)))

    def save_pose_landmarks(self, record: FrameLandmarkRecord) -> FrameLandmarkRecord:
        """Replace the incident frame's body landmarks atomically."""
        self._replace(record.incident_id, POSE_LANDMARKS_NAME, record.model_dump_json())
        return record

    def get_track_poses(self, incident_id: str) -> TrackPoseRecord:
        return TrackPoseRecord.model_validate(json.loads(self._read(incident_id, TRACK_POSES_NAME)))

    def save_track_poses(self, record: TrackPoseRecord) -> TrackPoseRecord:
        """Replace the keypoints of the incident's tracked people atomically."""
        self._replace(record.incident_id, TRACK_POSES_NAME, record.model_dump_json())
        return record

    def get_track_positions(self, incident_id: str) -> TrackGroundRecord:
        return TrackGroundRecord.model_validate(json.loads(self._read(incident_id, TRACK_POSITIONS_NAME)))

    def save_track_positions(self, record: TrackGroundRecord) -> TrackGroundRecord:
        """Replace the tracked people's ground positions atomically."""
        self._replace(record.incident_id, TRACK_POSITIONS_NAME, record.model_dump_json())
        return record

    def get_selection(self, incident_id: str) -> SelectionRecord:
        return SelectionRecord.model_validate(json.loads(self._read(incident_id, SELECTION_NAME)))

    def save_selection(self, record: SelectionRecord) -> SelectionRecord:
        """Replace the corrections of the incident's offside selection atomically."""
        self._replace(record.incident_id, SELECTION_NAME, record.model_dump_json())
        return record

    def delete_selection(self, incident_id: str) -> None:
        with self._lock:
            (self._folder(incident_id) / SELECTION_NAME).unlink(missing_ok=True)

    def get_workspace(self, incident_id: str) -> WorkspaceRecord:
        return WorkspaceRecord.model_validate(json.loads(self._read(incident_id, WORKSPACE_NAME)))

    def change_workspace(self, incident_id: str, change: Callable[[WorkspaceRecord], WorkspaceRecord]) -> WorkspaceRecord:
        """Replace the names and progress with ``change`` of those saved (or
        of an empty record), as one step: two browsers can have it open."""
        with self._workspaces:
            try:
                record = self.get_workspace(incident_id)
            except (IncidentNotFoundError, ValueError):
                record = WorkspaceRecord(incident_id=incident_id, updated_at=now_utc())
            record = change(record)
            self._replace(incident_id, WORKSPACE_NAME, record.model_dump_json())
        return record

    def get_verdict(self, incident_id: str) -> VerdictRecord:
        return VerdictRecord.model_validate(json.loads(self._read(incident_id, VERDICT_NAME)))

    def save_verdict(self, record: VerdictRecord) -> VerdictRecord:
        self._replace(record.incident_id, VERDICT_NAME, record.model_dump_json())
        return record

    def delete_verdict(self, incident_id: str) -> None:
        with self._lock:
            (self._folder(incident_id) / VERDICT_NAME).unlink(missing_ok=True)

    def move_video(self, incident_id: str, path: Path) -> None:
        """The incident's video is somewhere else now."""
        self._change_record(incident_id, lambda r: {"video": r.video.model_copy(update={"source_path": str(path)})})

    def keep_receiver(self, incident_id: str, receiver: CandidateReceiver) -> None:
        """Whom the scan that suggested the incident's frame had the pass for."""
        self._change_record(incident_id, lambda r: {"candidate": r.candidate.model_copy(update={"receiver": receiver})}
                            if r.candidate is not None else {})

    def _change_record(self, incident_id: str, change: Callable[[IncidentRecord], dict]) -> None:
        with self._lock:
            record = self.get(incident_id)
            place = self._folder(incident_id) / RECORD_NAME
            temp = place.with_suffix(".json.tmp")
            temp.write_text(record.model_copy(update=change(record)).model_dump_json(indent=2), encoding="utf-8")
            os.replace(temp, place)

    def get_bodies(self, incident_id: str, approach: str) -> BodyRecord:
        return BodyRecord.model_validate(json.loads(self._read(incident_id, BODIES_NAME.format(approach=approach))))

    def save_bodies(self, record: BodyRecord, meshes_glb: bytes) -> BodyRecord:
        """Replace one approach's body reconstruction: the meshes first, then
        the record that describes them, each atomically."""
        approach = record.result.approach
        with self._lock:
            folder = self._folder(record.incident_id)
            if not (folder / RECORD_NAME).is_file():
                raise IncidentNotFoundError(record.incident_id)
            path = folder / BODIES_MESH_NAME.format(approach=approach)
            temp = path.with_suffix(".glb.tmp")
            temp.write_bytes(meshes_glb)
            os.replace(temp, path)
        self._replace(record.incident_id, BODIES_NAME.format(approach=approach), record.model_dump_json())
        if not record.preview and approach != PREVIEW_APPROACH:
            self.drop_preview(record.incident_id)
        return record

    def drop_preview(self, incident_id: str) -> None:
        """Remove the bodies made to look at meanwhile, if there are any."""
        try:
            if not self.get_bodies(incident_id, PREVIEW_APPROACH).preview:
                return
        except (IncidentNotFoundError, ValueError):
            return
        with self._lock:
            folder = self._folder(incident_id)
            (folder / BODIES_NAME.format(approach=PREVIEW_APPROACH)).unlink(missing_ok=True)
            with contextlib.suppress(OSError):  # still being sent to the app: without its record it is not used
                (folder / BODIES_MESH_NAME.format(approach=PREVIEW_APPROACH)).unlink(missing_ok=True)

    def bodies_mesh_path(self, incident_id: str, approach: str) -> Path:
        path = self._folder(incident_id) / BODIES_MESH_NAME.format(approach=approach)
        if not path.is_file():
            raise IncidentNotFoundError(incident_id)
        return path

    def get_world(self, incident_id: str) -> WorldRecord:
        return WorldRecord.model_validate(json.loads(self._read(incident_id, WORLD_NAME)))

    def save_world(self, record: WorldRecord) -> WorldRecord:
        """Replace the incident's stored world scene atomically."""
        self._replace(record.incident_id, WORLD_NAME, record.model_dump_json())
        return record

    def get_final_scene(self, incident_id: str) -> FinalSceneRecord:
        return FinalSceneRecord.model_validate(json.loads(self._read(incident_id, SCENE_NAME)))

    def save_final_scene(self, record: FinalSceneRecord, meshes_glb: bytes | None) -> FinalSceneRecord:
        """Replace the incident's final scene: a copy of its bodies' meshes
        first (removed when it has none), then the scene, each atomically,
        so a later reconstruction does not change the stored scene."""
        with self._lock:
            folder = self._folder(record.incident_id)
            if not (folder / RECORD_NAME).is_file():
                raise IncidentNotFoundError(record.incident_id)
            path = folder / SCENE_MESH_NAME
            if meshes_glb is None:
                path.unlink(missing_ok=True)
            else:
                temp = path.with_suffix(".glb.tmp")
                temp.write_bytes(meshes_glb)
                os.replace(temp, path)
        self._replace(record.incident_id, SCENE_NAME, record.model_dump_json())
        return record

    def final_scene_mesh_path(self, incident_id: str) -> Path:
        path = self._folder(incident_id) / SCENE_MESH_NAME
        if not path.is_file():
            raise IncidentNotFoundError(incident_id)
        return path

    def _read(self, incident_id: str, name: str) -> str:
        try:
            return (self._folder(incident_id) / name).read_text(encoding="utf-8")
        except FileNotFoundError:
            raise IncidentNotFoundError(incident_id) from None

    def _replace(self, incident_id: str, name: str, text: str) -> None:
        with self._lock:
            folder = self._folder(incident_id)
            if not (folder / RECORD_NAME).is_file():
                raise IncidentNotFoundError(incident_id)
            path = folder / name
            temp = path.with_suffix(".json.tmp")
            temp.write_text(text, encoding="utf-8")
            os.replace(temp, path)

    def list(self) -> list[IncidentSummary]:
        if not self.root.is_dir():
            return []
        summaries = []
        for folder in self.root.iterdir():
            if not _ID_PATTERN.fullmatch(folder.name):
                continue  # skips staging folders and stray files
            try:
                record = self.get(folder.name)
            except (IncidentNotFoundError, ValueError):
                continue  # unreadable record; never crash the listing
            note = record.annotations.note.strip()
            try:
                decision = self.get_verdict(folder.name).decision
            except (IncidentNotFoundError, ValueError):
                decision = None
            summaries.append(
                IncidentSummary(
                    id=record.id,
                    created_at=record.created_at,
                    file_name=record.video.file_name,
                    pts=record.timing.pts,
                    time_s=record.timing.time_s,
                    frame_index=record.timing.frame_index,
                    note_preview=note[:120],
                    point_count=len(record.annotations.points),
                    selection_method=record.selection_method,
                    decision=decision,
                )
            )
        summaries.sort(key=lambda s: s.created_at, reverse=True)
        return summaries

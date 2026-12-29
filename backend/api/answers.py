"""The incident's answers (its 3D scene and its offside analysis), worked out
again only when something they are read from changed.

Both are made from the saved records, without any model. They are kept under
a version of everything they read: the incident's files, by size and time as
the disk has them, the hand-labelled poses they are checked against, and the
code. The scene is in the cache (``stage_cache``). The last analysis of each
incident is in the project database, as part of what a project keeps, and so
is every one before it that said something else (``answer_history``).
"""

from __future__ import annotations

import logging
import math
import sqlite3

from backend.vision.pose import labels as pose_labels
from backend.vision.world.models import AlignMode

from . import workspace
from .answer_history import AnswerHistory, sources_of
from .cached_models import of_model
from .corrections import taken
from .database import ProjectDatabase
from .incident_store import (
    BALL_TRACK_NAME,
    BODIES_MESH_NAME,
    BODIES_NAME,
    CALIBRATION_NAME,
    CAMERA_TRACK_NAME,
    DETECTIONS_NAME,
    GROUND_POSITIONS_NAME,
    PLAYER_TRACKS_NAME,
    POSE_LANDMARKS_NAME,
    RECORD_NAME,
    SCENE_NAME,
    SELECTION_NAME,
    TEAMS_NAME,
    TRACK_POSES_NAME,
    TRACK_POSITIONS_NAME,
    TRACK_TEAMS_NAME,
    IncidentNotFoundError,
    IncidentStore,
    now_utc,
)
from .offside_models import OffsideStatus
from .scene_models import FinalSceneStatus, SceneApproach
from .stage_cache import StageCache, digest, file_version, source_version

#: Every file a scene and an analysis are read from. The incident's own record
#: is one: its note is not used, but its moment and its video's name are.
READ = (RECORD_NAME, CALIBRATION_NAME, DETECTIONS_NAME, TEAMS_NAME, GROUND_POSITIONS_NAME, POSE_LANDMARKS_NAME,
        SELECTION_NAME, CAMERA_TRACK_NAME, PLAYER_TRACKS_NAME, TRACK_TEAMS_NAME, TRACK_POSITIONS_NAME, TRACK_POSES_NAME, BALL_TRACK_NAME,
        SCENE_NAME, *(name.format(approach=a) for a in ("hybrid", "appearance", "geometric")
                      for name in (BODIES_NAME, BODIES_MESH_NAME)))
CODE = ("backend/api", *(f"backend/vision/{part}" for part in (
    "world", "offside", "selection", "teams", "pose", "ground_positions", "reconstruction", "detection",
    "passes", "tracking",
    "calibration/camera_model", "calibration/camera_tracking", "calibration/hybrid_calibration")))

log = logging.getLogger(__name__)


def other_frame(app, incident_id: str) -> float:
    """How far (frames, one sigma) the ball may have been played from the
    frame: 0 while no other touch was found near it, or the user has said that
    theirs is right. A touch counts as far as it is away, as often as it is
    likely; that it is the pass meant, and not another one, is assumed."""
    from .pipeline import _moment

    store: IncidentStore = app.state.incident_store
    seen = workspace.saved(store, incident_id)
    if seen is not None and seen.moment_kept:
        return 0.0
    try:
        _, other = _moment(app.state.video_store, store.get(incident_id))
    except IncidentNotFoundError:
        return 0.0
    return round(math.sqrt(other.confidence) * abs(other.offset), 4) if other is not None else 0.0


def current_version(app, incident_id: str, approach: SceneApproach = "auto", align: AlignMode = "image") -> str:
    return inputs_version(app.state.incident_store, incident_id, approach, align, other_frame(app, incident_id))


def inputs_version(store: IncidentStore, incident_id: str, approach: SceneApproach, align: AlignMode, other: float = 0.0) -> str:
    """Everything the incident's answers are made from, as it is now. Taken
    before they are made: what changes meanwhile then gives another one.
    ``other``: ``other_frame``."""
    folder = store._folder(incident_id)
    labels = pose_labels.DEFAULT_ROOT
    labelled = sorted(file_version(p) or () for p in labels.rglob("*.json")) if labels.is_dir() else []
    return digest(incident_id, approach, align, [file_version(folder / name) for name in READ], labelled,
                  source_version(*CODE), other)


class AnalysisStore:
    """Each incident's last analysis, in the project database."""

    def __init__(self, database: ProjectDatabase) -> None:
        self.database = database

    def get(self, incident_id: str, approach: SceneApproach, align: AlignMode, inputs: str) -> OffsideStatus | None:
        """The analysis made from exactly these inputs."""
        try:
            rows = self.database.rows("SELECT result FROM analyses WHERE incident_id = ? AND approach = ? AND align = ? "
                                      "AND inputs = ?", (incident_id, approach, align, inputs))
            return OffsideStatus.model_validate_json(rows[0]["result"]) if rows else None
        except (sqlite3.Error, OSError, ValueError) as exc:
            log.warning("The saved analysis of %s could not be read and is made again: %s", incident_id, exc)
            return None

    def save(self, incident_id: str, approach: SceneApproach, align: AlignMode, inputs: str,
             result: OffsideStatus) -> None:
        try:
            with self.database.changing() as db:
                db.execute("INSERT OR REPLACE INTO analyses VALUES (?, ?, ?, ?, ?, ?)",
                           (incident_id, approach, align, inputs, now_utc().isoformat(), result.model_dump_json()))
        except (sqlite3.Error, OSError) as exc:  # it can be shown all the same
            log.warning("The analysis of %s could not be saved: %s", incident_id, exc)

    def forget(self, incident_id: str) -> None:
        with self.database.changing() as db:
            db.execute("DELETE FROM analyses WHERE incident_id = ?", (incident_id,))


def _remember(app, incident_id: str, approach: SceneApproach, align: AlignMode, inputs: str,
              result: OffsideStatus | None, whatever: bool = False) -> None:
    """Write the answer down, if it is one the user is given (``auto``, as the
    app asks) and is not on its way to another (``answer_history``);
    ``whatever``: also if it is."""
    if (approach, align) != ("auto", "image") or result is None or result.result is None or result.inputs is None:
        return
    if any(d.code == "preview" for d in result.result.doubts):
        return  # measured on bodies that are only there to look at
    history: AnswerHistory = app.state.answer_history
    store: IncidentStore = app.state.incident_store
    try:
        if history.last_inputs(incident_id) == inputs:
            return
        if result.inputs.approach is None and result.choices.bodies != "none" and not whatever:
            seen = workspace.saved(store, incident_id)
            if seen is None or not seen.skipped_bodies:
                return
        if current_version(app, incident_id, approach, align) != inputs:
            return  # something changed while it was made: the next one counts
        history.add(incident_id, inputs, sources_of(store, incident_id, source_version(*CODE)), result,
                    corrections=taken(store, incident_id))
    except (sqlite3.Error, OSError, ValueError, IncidentNotFoundError) as exc:  # it can be shown all the same
        log.warning("The answer of %s could not be added to its history: %s", incident_id, exc)


def write_down(app, incident_id: str) -> None:
    """Write down the answer there is now, before the user leaves it: with
    corrections made since the last one, also when it is on its way to another."""
    from .offside import build

    store: IncidentStore = app.state.incident_store
    inputs = current_version(app, incident_id)
    found = analysis(app, incident_id, "auto", "image", lambda other: build(store, incident_id, other_frame=other))
    last = app.state.answer_history.list(incident_id, inputs, taken(store, incident_id))[:1]
    if not last or last[0].corrected != "same":
        _remember(app, incident_id, "auto", "image", inputs, found, whatever=True)


def analysis(app, incident_id: str, approach: SceneApproach, align: AlignMode, make) -> OffsideStatus:
    """The analysis, from ``make`` (given ``other_frame``) when something
    changed since the last one."""
    store: IncidentStore = app.state.incident_store
    analyses: AnalysisStore = app.state.analyses
    other = other_frame(app, incident_id)
    try:
        inputs = inputs_version(store, incident_id, approach, align, other)
    except IncidentNotFoundError:
        return make(other)  # which says so
    found = analyses.get(incident_id, approach, align, inputs)
    if found is None:
        found = make(other)
        if found.state == "ready":
            analyses.save(incident_id, approach, align, inputs, found)
    _remember(app, incident_id, approach, align, inputs, found)
    return found


def scene(app, incident_id: str, approach: SceneApproach, align: AlignMode, make) -> FinalSceneStatus:
    """The scene, from ``make`` (given ``other_frame``) when something changed
    since; its analysis is then the incident's last one."""
    store: IncidentStore = app.state.incident_store
    cache: StageCache = app.state.stage_cache
    other = other_frame(app, incident_id)
    try:
        inputs = inputs_version(store, incident_id, approach, align, other)
    except IncidentNotFoundError:
        return make(other)
    encode, decode = of_model(FinalSceneStatus)
    found = cache.read("scene", inputs, decode)
    if found is None:
        found = make(other)
        if found.state == "ready":
            cache.write("scene", inputs, found, encode)
            if found.scene.offside is not None:
                app.state.analyses.save(incident_id, approach, align, inputs, found.scene.offside)
    if found.scene is not None:
        _remember(app, incident_id, approach, align, inputs, found.scene.offside)
    return found

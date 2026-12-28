"""Everything the user set by hand that an answer rests on, together: taken
with each answer (``answer_history``), and put back when they return to it.

| Part | What of it |
|---|---|
| ``pitch`` | the saved calibration, whole: it holds the lines and points it was fitted to |
| ``people`` | who was made a player, goalkeeper, referee or someone else |
| ``teams`` | whose team was set |
| ``selection`` | the attack, the roles, places, the ball, people added, and the offside line |

What the models found is not in it. A person is found again by their box, as
everywhere, so it can be put back after everyone was looked for again. What
rests on a part that changed is then out of date and made again, mostly from
the cache (``stage_cache``): the inputs are those it was made from before.
"""

from __future__ import annotations

import json
from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from typing import Literal

import numpy as np
from fastapi import HTTPException, Request, status
from pydantic import BaseModel, ConfigDict

from backend.vision.detection import BoundingBox
from backend.vision.detection.classes import PERSON_CLASSES, DetectionClass
from backend.vision.detection.masks import iou, match_greedy
from backend.vision.detection.overlay import png
from backend.vision.teams import TeamId, corrections_of, refit

from .automatic_calibration import read_frame
from .cached_models import same_but_for_time
from .calibration_models import CalibrationRecord
from .detection_corrections import CARRY_OVER_IOU, CORRECTABLE, as_found, set_role
from .incident_store import (
    CALIBRATION_NAME,
    DEBUG_IMAGE_NAME,
    DETECTIONS_DEBUG_NAME,
    DETECTIONS_NAME,
    SELECTION_NAME,
    TEAMS_NAME,
    IncidentNotFoundError,
    IncidentStore,
    now_utc,
)
from .selection_models import SelectionRecord

CorrectedPart = Literal["pitch", "people", "teams", "selection"]
_FILES = (CALIBRATION_NAME, DEBUG_IMAGE_NAME, DETECTIONS_NAME, DETECTIONS_DEBUG_NAME, TEAMS_NAME, SELECTION_NAME)


class _Model(BaseModel):
    model_config = ConfigDict(extra="forbid")


class KindSet(_Model):
    """What the user says someone is."""

    key: str
    box: BoundingBox
    class_name: DetectionClass


class TeamSet(_Model):
    key: str
    box: BoundingBox
    team: TeamId | None


class SavedCorrections(_Model):
    #: ``None``: nothing was corrected.
    selection: SelectionRecord | None = None
    kinds: list[KindSet] = []
    teams: list[TeamSet] = []
    calibration: CalibrationRecord | None = None


def _get(read, incident_id: str):
    try:
        return read(incident_id)
    except (IncidentNotFoundError, ValueError):
        return None


def taken(store: IncidentStore, incident_id: str) -> SavedCorrections:
    """What is set by hand now."""
    detections = _get(store.get_detections, incident_id)
    teams = _get(store.get_frame_teams, incident_id)
    return SavedCorrections(
        selection=_get(store.get_selection, incident_id), calibration=_get(store.get_calibration, incident_id),
        kinds=[KindSet(key=d.id, box=d.box, class_name=d.class_name)
               for d in (detections.result.detections if detections is not None else [])
               if d.source == "corrected" and d.class_name in CORRECTABLE],
        teams=[TeamSet(key=m.key, box=m.box, team=m.team)
               for m in (teams.result.members if teams is not None else [])
               if m.source == "corrected" and m.box is not None])


# --- are two of them the same ----------------------------------------------------------


def _plain(items: Sequence[BaseModel]) -> list[str]:
    """In any order, and without the keys of those found by their box."""
    out = []
    for item in items:
        data = item.model_dump(mode="json", exclude={"created_at"})
        if data.get("box") is not None:
            del data["key"]
        out.append(json.dumps(data, sort_keys=True))
    return sorted(out)


def _of_selection(record: SelectionRecord | None) -> list:
    if record is None:
        return _of_selection(SelectionRecord(incident_id="", updated_at=now_utc()))
    line = record.boundary
    return [record.attack_team, record.attack_direction, record.opponents_out_of_view, record.ball, record.bodies,
            None if line is None else (round(line.x_m, 3), line.direction),
            *(_plain([one] if one is not None else []) for one in (record.second_last, record.receiver)),
            *(_plain(items) for items in (record.roles, record.placements, record.people, record.parts, record.counted, record.not_there))]


def _same_pitch(a: CalibrationRecord | None, b: CalibrationRecord | None) -> bool:
    return a is b or (a is not None and b is not None and same_but_for_time(a, b))


def differing(then: SavedCorrections, now: SavedCorrections) -> list[CorrectedPart]:
    """The parts that putting ``then`` back would change."""
    out: list[CorrectedPart] = []
    if then.calibration is not None and not _same_pitch(then.calibration, now.calibration):
        out.append("pitch")
    if _plain(then.kinds) != _plain(now.kinds):
        out.append("people")
    if _plain(then.teams) != _plain(now.teams):
        out.append("teams")
    if _of_selection(then.selection) != _of_selection(now.selection):
        out.append("selection")
    return out


# --- putting them back -----------------------------------------------------------------


@contextmanager
def _all_or_nothing(store: IncidentStore, incident_id: str) -> Iterator[None]:
    folder = store._folder(incident_id)
    before = {name: (folder / name).read_bytes() if (folder / name).is_file() else None for name in _FILES}
    try:
        yield
    except BaseException:
        with store._lock:
            for name, data in before.items():
                if data is None:
                    (folder / name).unlink(missing_ok=True)
                elif not (folder / name).is_file() or (folder / name).read_bytes() != data:
                    (folder / name).write_bytes(data)
        raise


def _found(boxed: Sequence[KindSet | TeamSet], there: Sequence) -> list[tuple[int, int]]:
    """Each of ``boxed`` with whoever has that box now (anything with a ``box``)."""
    if not boxed or not there:
        return []
    return match_greedy(iou(np.array([c.box.as_list() for c in boxed]), np.array([p.box.as_list() for p in there])),
                        CARRY_OVER_IOU)


def _put_pitch(request: Request, incident_id: str, then: CalibrationRecord) -> None:
    from .calibration import _save

    store: IncidentStore = request.app.state.incident_store
    incident = store.get(incident_id)
    f = then.frame
    if (f.pts, f.width, f.height) != (incident.timing.pts, incident.frame_image.width, incident.frame_image.height):
        raise HTTPException(status.HTTP_409_CONFLICT, "That pitch was of another frame.")
    _save(request, incident, then.model_copy(update={"incident_id": incident_id, "updated_at": now_utc()}))


def _put_kinds(store: IncidentStore, incident_id: str, then: Sequence[KindSet]) -> int:
    record = _get(store.get_detections, incident_id)
    if record is None:
        return len(then)
    result = as_found(record.result)
    people = [d for d in (*result.detections, *result.closer, *result.merged) if d.class_name in PERSON_CLASSES]
    pairs = _found(then, people)
    for r, c in pairs:
        result = set_role(result, people[c].id, then[r].class_name)
    any_left = any(d.source == "corrected" for d in result.detections)
    others = {d.id for d in result.detections} != {d.id for d in record.result.detections}
    store.save_detections(record.model_copy(update={
        "result": result, "corrected_at": now_utc() if any_left else None,
        "created_at": now_utc() if others else record.created_at}), png(read_frame(store.frame_path(incident_id)), result))
    return len(then) - len(pairs)


def _put_teams(request: Request, incident_id: str, then: Sequence[TeamSet]) -> int:
    from .teams import classify_incident_teams, is_current

    store: IncidentStore = request.app.state.incident_store
    detections, record = _get(store.get_detections, incident_id), _get(store.get_frame_teams, incident_id)
    if detections is None:
        return len(then)
    if record is None or not is_current(record, detections):
        record = classify_incident_teams(incident_id, request)
    members = [m for m in record.result.members if m.box is not None]
    pairs = _found(then, members)
    wanted = {members[c].key: then[r].team for r, c in pairs}
    if wanted != corrections_of(record.result):
        store.save_frame_teams(record.model_copy(update={
            "result": refit(record.result, wanted), "created_at": now_utc(),
            "corrected_at": now_utc() if wanted else None}))
    return len(then) - len(pairs)


def _put_selection(store: IncidentStore, incident_id: str, then: SavedCorrections) -> None:
    record = then.selection
    if record is None:
        store.delete_selection(incident_id)
        return
    line, pitch = record.boundary, _get(store.get_calibration, incident_id)
    if (line is not None and then.calibration is not None and pitch is not None
            and line.calibration_updated_at == then.calibration.updated_at):
        # It was placed on that pitch, which is the one there is now.
        line = line.model_copy(update={"calibration_updated_at": pitch.updated_at})
    confirmed = record.confirmed
    if then.calibration is not None and pitch is not None:
        # So was the pitch that was confirmed.
        confirmed = [c.model_copy(update={"of": pitch.updated_at})
                     if c.what == "pitch" and c.of == then.calibration.updated_at else c for c in confirmed]
    store.save_selection(record.model_copy(update={"incident_id": incident_id, "boundary": line, "confirmed": confirmed,
                                                   "updated_at": now_utc()}))


def put_back(request: Request, incident_id: str, then: SavedCorrections) -> tuple[list[CorrectedPart], int]:
    """Set everything by hand as it was ``then``; all of it or, when
    something cannot be, nothing. Returns the parts that changed, and how
    many people a correction was about could not be found."""
    store: IncidentStore = request.app.state.incident_store
    changed = differing(then, taken(store, incident_id))
    lost = 0
    with _all_or_nothing(store, incident_id):
        if "pitch" in changed:
            _put_pitch(request, incident_id, then.calibration)
        if "people" in changed:
            lost += _put_kinds(store, incident_id, then.kinds)
        if "people" in changed or "teams" in changed:
            lost += _put_teams(request, incident_id, then.teams)
        if "selection" in changed or "pitch" in changed:
            _put_selection(store, incident_id, then)
    return changed, lost

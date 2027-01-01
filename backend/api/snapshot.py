"""``GET /api/projects/{id}/snapshot``: everything the interface asks of a
finished incident, answered beforehand.

The website keeps it in the visitor's browser beside the project's file, so
that a saved incident can be looked at without a backend, which has a GPU and
costs money (``apps/web/src/site/look.ts``). The demos are made of the same
questions (``deploy/website/demos.py``).

It is a zip: the answers, and ``snapshot.json`` (``Snapshot``), which says
which one belongs to which question, and what the project's file has in it
when it is saved in the same state. An answer that is a file of the incident as
it is, as the bodies' meshes are, which are most of it, is not in it a second
time: the project's file has it.
"""

from __future__ import annotations

import asyncio
import hashlib
import io
import json
import zipfile
from dataclasses import dataclass
from typing import Annotated
from urllib.parse import parse_qsl, unquote

from fastapi import APIRouter, HTTPException, Query, Request, Response, status
from fastapi.concurrency import run_in_threadpool
from pydantic import BaseModel, ConfigDict

from . import project_archive
from .incident_store import IncidentNotFoundError
from .jobs import is_worked_on
from .project_models import ProjectRecord
from .project_store import ProjectNotFoundError
from .selection import nothing_changes

router = APIRouter(prefix="/api/projects", tags=["projects"])

INDEX = "snapshot.json"
#: Parts of an address that only keep the browser from showing an old picture.
NO_MATTER = {"v", "t"}


class Answer(BaseModel):
    model_config = ConfigDict(extra="forbid")

    status: int
    type: str
    #: Where it is: ``answers/...`` in here, or ``incident/...`` in the project's file.
    entry: str


class Snapshot(BaseModel):
    model_config = ConfigDict(extra="forbid")

    #: The entries of the project's file in this state, with their CRC-32 (hexadecimal).
    files: dict[str, str]
    #: By question (``same_question``).
    answers: dict[str, Answer]


def same_question(url: str) -> str:
    """A request's address, the same for every way of writing it, as in
    ``apps/web/src/site/same-question.ts``."""
    path, _, query = url.partition("?")
    parts = sorted((k, v) for k, v in parse_qsl(query, keep_blank_values=True) if k not in NO_MATTER)
    return path + ("?" + "&".join(f"{k}={v}" for k, v in parts) if parts else "")


def questions(incident: str, video: str) -> list[str]:
    """What the interface asks of a finished incident, but for what depends on the answers."""
    of = f"/api/incidents/{incident}"
    return [
        of, *(f"{of}/{part}" for part in (
            "frame", "thumbnail?size=480", "calibration", "detection", "selection", "teams", "workspace", "pipeline",
            "quality", "verdict", "offside/history", "scene?approach=auto", "camera-track", "player-tracks",
            "player-tracks/ground-positions", "ball-track", "line-colours")),
        *(f"{of}/bodies?approach={approach}" for approach in ("hybrid", "appearance", "geometric")),
        f"/api/jobs?limit=30&incident_id={incident}", "/api/projects", "/api/detection", "/api/calibration/automatic",
        "/api/calibration/template", f"/api/videos/{video}/field-settings", f"/api/videos/{video}/pass-scans",
    ]


def questions_after(incident: str, scene: dict) -> list[str]:
    """And what depends on the scene: the bodies' meshes, and each attacker."""
    return [scene["bodies"]["mesh_url"], *(f"/api/incidents/{incident}/quality?about={a['key']}" for a in attackers(scene))]


def attackers(scene: dict | None) -> list[dict]:
    return (((scene or {}).get("offside") or {}).get("result") or {}).get("attackers") or []


@dataclass(frozen=True)
class Said:
    status: int
    type: str
    data: bytes

    def json(self):
        return json.loads(self.data) if self.status == 200 else None


async def ask(app, url: str) -> Said:
    """What the backend answers to ``GET url``, asked from within."""
    path, _, query = url.partition("?")
    head: dict = {}
    data = bytearray()
    asked = False

    async def receive() -> dict:
        nonlocal asked
        if asked:
            await asyncio.Event().wait()  # nobody hangs up
        asked = True
        return {"type": "http.request", "body": b"", "more_body": False}

    async def send(message: dict) -> None:
        if message["type"] == "http.response.start":
            head.update(message)
        elif message["type"] == "http.response.body":
            data.extend(message.get("body", b""))

    await app({"type": "http", "asgi": {"version": "3.0"}, "http_version": "1.1", "method": "GET", "scheme": "http",
               "path": unquote(path), "raw_path": path.encode(), "root_path": "", "query_string": query.encode(),
               "headers": [], "client": None, "server": None}, receive, send)
    kind = dict(head["headers"]).get(b"content-type", b"").decode("latin-1").partition(";")[0]
    return Said(head["status"], kind, bytes(data))


def _conflict(message: str) -> HTTPException:
    return HTTPException(status.HTTP_409_CONFLICT, message)


async def _finished(app, incident: str) -> dict:
    """The scene of an incident that the interface leaves as it is when it is
    opened; of others, it would have more made at once."""
    scene = (await ask(app, f"/api/incidents/{incident}/scene?approach=auto")).json()
    selection = (await ask(app, f"/api/incidents/{incident}/selection")).json()
    scene = (scene or {}).get("scene")
    bodies = (scene or {}).get("bodies")
    if not bodies or bodies.get("preview") or not attackers(scene):
        raise _conflict("This incident is not finished: it has no bodies, or no answer yet.")
    if ((selection or {}).get("inputs") or {}).get("placement") != "ground_positions":
        raise _conflict("This incident is not finished: where the people stand is not known yet.")
    status_ = (await ask(app, f"/api/incidents/{incident}/bodies?approach={bodies['approach']}")).json()
    if (status_ or {}).get("state") != "current":
        raise _conflict("This incident is not finished: its bodies are out of date.")
    return scene


def _packed(said: dict[str, Said], state, project: ProjectRecord, files: dict[str, int], have: set[str]) -> tuple[bytes, list[str]]:
    """The zip, and which of ``have`` it would have in it and has not."""
    in_file = {hashlib.sha256(data).digest(): name for name, data in project_archive.entries(state, project)
               if name.startswith("incident/")}
    answers, same = {}, []
    out = io.BytesIO()
    with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED, compresslevel=1) as archive:
        written = set()
        for question, a in said.items():
            digest = hashlib.sha256(a.data)
            # By what is in it: many are the same, and whoever has it needs no other check.
            entry = in_file.get(digest.digest()) or f"answers/{digest.hexdigest()[:32]}"
            answers[question] = Answer(status=a.status, type=a.type, entry=entry)
            if entry in written or entry.startswith("incident/"):
                continue
            written.add(entry)
            if entry in have:
                same.append(entry)
            else:
                archive.writestr(entry, a.data)
        index = Snapshot(files={name: f"{crc:x}" for name, crc in files.items()}, answers=answers)
        archive.writestr(INDEX, index.model_dump_json())
    return out.getvalue(), same


@router.get("/{project_id}/snapshot", response_class=Response, responses={200: {"content": {"application/zip": {}}}})
async def snapshot(project_id: str, request: Request,
                   have: Annotated[list[str] | None, Query(max_length=50, description="Answers of an earlier one, by "
                                                           "the names they have in it")] = None) -> Response:
    """The answers to everything the interface asks of a finished incident
    (409: it is not finished, or is being changed). Whoever has an earlier one
    can say what is in it: what would be the same is left out, and named in
    ``X-Offside-Unchanged``."""
    app = request.app
    try:
        project = app.state.projects.get(project_id)
        incident = project.incident_id
        if incident is None:
            raise IncidentNotFoundError(project_id)
        video = app.state.incident_store.get(incident).video.video_id
    except (ProjectNotFoundError, IncidentNotFoundError):
        raise HTTPException(status.HTTP_404_NOT_FOUND, "Unknown project id, or it has no moment yet.") from None
    if is_worked_on(app, incident):
        raise _conflict("Something is still being made for this project.")
    with nothing_changes():
        scene = await _finished(app, incident)
        files = await run_in_threadpool(project_archive.versions, app.state, project)
        said = {same_question(url): await ask(app, url)
                for url in (*questions(incident, video), *questions_after(incident, scene))}
    if is_worked_on(app, incident) or await run_in_threadpool(project_archive.versions, app.state, project) != files:
        raise _conflict("Something changed meanwhile.")
    data, same = await run_in_threadpool(_packed, said, app.state, project, files, set(have or []))
    return Response(data, media_type="application/zip", headers={"X-Offside-Unchanged": ",".join(same)})

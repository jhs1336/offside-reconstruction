"""The desktop app itself: where it keeps things, and when it stops.

Only the launcher (``deploy/desktop/launch.py``) knows these, and only it can
do most of them: a folder is moved while nothing in it is open. So the routes
write down what is wanted, the backend stops, and the launcher sees to it.
Without the launcher they answer 404.

It has no window of its own, so it stops by itself once no page of it is open
and nothing runs any more. An open page keeps one request going (``GET
/api/app/open``): timers of a page in the background are held back, and a
request is not.
"""

from __future__ import annotations

import asyncio
import os
import shutil
import threading
import time
from collections.abc import AsyncIterator
from pathlib import Path
from typing import Annotated, Literal

from fastapi import APIRouter, HTTPException, Request, status
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, ConfigDict, Field

from . import file_dialog
from .file_dialog import DialogOpen
from .jobs import FOLLOWING
from .own_folder import CACHE, PARTS, CannotMove, OwnFolder, Place, size_of

router = APIRouter(prefix="/api/app", tags=["app"])

#: An open page hears something this often, so that a broken line is noticed (s).
SAY_SOMETHING_S = 15.0


class ThisApp:
    """What the launcher tells the backend, and the other way round."""

    def __init__(self, folder: OwnFolder, version: str, code: Path, runs_on: str | None = None) -> None:
        self.folder, self.version, self.code, self.runs_on = folder, version, code, runs_on
        #: What the launcher does once the backend has stopped.
        self.then: Literal["end", "again", "set up"] = "end"
        self.stopping = threading.Event()
        self.place: Place | None = None
        self._lock, self._requests, self._last = threading.Lock(), 0, time.monotonic()
        #: A page has been there.
        self.seen = False

    def stop(self, then: Literal["end", "again", "set up"] = "end") -> None:
        self.then = then
        self.stopping.set()

    def _count(self, change: int) -> None:
        with self._lock:
            self._requests += change
            self.seen = True
            self._last = time.monotonic()

    def unused_s(self) -> float:
        """How long ago the last page was there."""
        with self._lock:
            return 0.0 if self._requests > 0 else time.monotonic() - self._last


class Counted:
    """An app whose requests ``ThisApp`` counts for as long as they last."""

    def __init__(self, app, this: ThisApp) -> None:
        self._app, self._this = app, this

    async def __call__(self, scope, receive, send) -> None:
        if scope["type"] != "http":
            return await self._app(scope, receive, send)
        self._this._count(1)
        try:
            await self._app(scope, receive, send)
        finally:
            self._this._count(-1)


def is_busy(state) -> bool:
    """Whether something runs that the user started and would miss. What is
    only made ahead of time is not."""
    return (any(j.active and j.kind != "preparation" for j in state.jobs.list())
            or any(getattr(state, name).busy() is not None for name in (*FOLLOWING, "pass_scans")))


class AboutTheApp(BaseModel):
    model_config = ConfigDict(extra="forbid")

    version: str
    #: Which computers its packages are for (``cpu``, ``xpu``, ``cu128``); ``None``: it was not set up by the installer.
    runs_on: str | None
    folder: str
    #: The user has not chosen another one.
    is_usual: bool
    projects_bytes: int
    cache_bytes: int
    free_bytes: int
    #: Something runs that stopping the app would cut off.
    busy: bool


class PlaceFound(BaseModel):
    model_config = ConfigDict(extra="forbid")

    folder: str
    #: ``move``: everything goes there. ``use``: there are projects there already, and those are opened instead.
    how: Literal["move", "use"]
    bytes: int


class GoTo(BaseModel):
    model_config = ConfigDict(extra="forbid")

    folder: Annotated[str, Field(min_length=1, max_length=4096)]


def _this(request: Request) -> ThisApp:
    this = getattr(request.app.state, "this_app", None)
    if this is None:
        raise HTTPException(status.HTTP_404_NOT_FOUND, "This is not the desktop app.")
    return this


def _when_idle(request: Request) -> ThisApp:
    this = _this(request)
    if is_busy(request.app.state):
        raise HTTPException(status.HTTP_409_CONFLICT, "Something is still running. Stop it, or wait until it has ended.")
    return this


@router.get("")
def about(request: Request) -> AboutTheApp:
    this = _this(request)
    folder = this.folder.folder
    return AboutTheApp(version=this.version, runs_on=this.runs_on, folder=str(folder),
                       is_usual=folder == this.folder.usual,
                       projects_bytes=sum(size_of(folder / part) for part in PARTS if part != CACHE),
                       cache_bytes=size_of(folder / CACHE), free_bytes=shutil.disk_usage(folder).free,
                       busy=is_busy(request.app.state))


@router.get("/open", response_class=StreamingResponse)
async def stay_open(request: Request) -> StreamingResponse:
    """Goes on for as long as the page that asked is open."""
    this = _this(request)

    async def while_open() -> AsyncIterator[bytes]:
        last = 0.0
        while not this.stopping.is_set():
            if time.monotonic() - last >= SAY_SOMETHING_S:
                last = time.monotonic()
                yield b": here\n\n"
            await asyncio.sleep(0.5)

    return StreamingResponse(while_open(), media_type="text/event-stream", headers={"Cache-Control": "no-store"})


@router.post("/stop", status_code=status.HTTP_202_ACCEPTED)
def stop(request: Request) -> None:
    """End the app, whatever runs: the installer asks this before it replaces or removes it."""
    _this(request).stop()


@router.post("/set-up", status_code=status.HTTP_202_ACCEPTED)
def set_up(request: Request) -> None:
    """Start again with the choice of graphics card."""
    this = _when_idle(request)
    if this.runs_on is None:
        raise HTTPException(status.HTTP_409_CONFLICT, "This copy was not set up by the installer.")
    this.stop("set up")


@router.post("/folder/show", status_code=status.HTTP_202_ACCEPTED)
def show_folder(request: Request) -> None:
    """Open the folder in the Explorer."""
    folder = _this(request).folder.folder
    if not hasattr(os, "startfile"):
        raise HTTPException(status.HTTP_501_NOT_IMPLEMENTED, f"Open it yourself: {folder}")
    os.startfile(folder)  # noqa: S606 - a folder, and its path is the app's own


@router.post("/folder/choose")
def choose_folder(request: Request) -> PlaceFound | None:
    """Ask for another folder (``null``: none was chosen). Nothing is moved yet."""
    this = _this(request)
    try:
        picked = file_dialog.ask("folder", "Where to keep your projects", "Choose this folder")
        if picked is None:
            return None
        this.place = this.folder.place_in(picked, this.code)
    except DialogOpen:
        raise HTTPException(status.HTTP_409_CONFLICT, "The window to choose a folder is open already.") from None
    except (CannotMove, OSError) as exc:
        raise HTTPException(status.HTTP_409_CONFLICT, str(exc)) from None
    here = this.place.folder if this.place.how == "use" else this.folder.folder
    return PlaceFound(folder=str(this.place.folder), how=this.place.how, bytes=sum(size_of(here / p) for p in PARTS))


@router.post("/folder", status_code=status.HTTP_202_ACCEPTED)
def go_to_folder(body: GoTo, request: Request) -> None:
    """Have everything in the folder that was chosen just now: the app stops,
    moves it and starts again."""
    this = _when_idle(request)
    if this.place is None or str(this.place.folder) != body.folder:
        raise HTTPException(status.HTTP_409_CONFLICT, "Choose the folder first.")
    this.folder.go_to(this.place)
    this.stop("again")

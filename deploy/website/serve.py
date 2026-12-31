"""Runs the backend in a container on Modal, for one visitor at a time.

    python serve.py PORT

Each session has a container to itself, but once it has ended, the next one
can be given the same container: a visitor who came a second after another had
left saw that one's projects (2026-12-30). So a backend belongs to the first
session that asks it anything. When another one does, it ends at once,
whatever it was doing, everything it made is deleted, and a new one starts.
The first question of the new session is answered with "503, try again", as
those are that come while a container starts.

Every answer of the backend is marked, so that the Worker in front (worker/)
can tell it from one that Modal gives while there is no backend. The Worker
says with a request for a model which incidents this visitor may still have
it run for, and is told which one it was.
"""

from __future__ import annotations

import asyncio
import json
import os
import re
import signal
import socket
import subprocess
import sys
import tempfile
from collections.abc import Callable
from pathlib import Path

#: Which session a request belongs to. Modal adds it to each one.
SESSION = b"x-modal-server-session-id"
#: On every answer of the backend itself.
MARK = (b"x-offside-backend", b"1")
#: From the Worker: the incidents a model may be run for, or ``*`` for any.
#: Without it (this account's own scripts) there is no limit.
MAY_RUN = b"x-offside-may-run"
#: To the Worker: the incident a model was run for.
RAN = b"x-offside-ran"
ROUTES = Path(__file__).with_name("runs-models.json")
#: How the backend's process ends when it is another visitor's turn.
ANOTHER_VISITOR = 75
#: For the answer to be on its way before the process ends (s).
LEAVE_AFTER_S = 0.2


class OneVisitor:
    """An app that answers one session, and leaves when another one comes."""

    def __init__(self, app, leave: Callable[[], None] = lambda: os._exit(ANOTHER_VISITOR)) -> None:
        self._app, self._leave, self._visitor, self._leaving = app, leave, None, False

    async def __call__(self, scope, receive, send) -> None:
        if scope["type"] == "lifespan":
            return await self._app(scope, receive, send)
        visitor = dict(scope["headers"]).get(SESSION)
        if visitor is None:
            return await _say(send, 403, b"There is no session.")
        if self._visitor is None:
            self._visitor = visitor
        if visitor == self._visitor and not self._leaving:
            return await self._app(scope, receive, _marked(send))
        if not self._leaving:
            self._leaving = True
            asyncio.get_running_loop().call_later(LEAVE_AFTER_S, self._leave)
        await _say(send, 503, b"Starting. Try again.")


def _marked(send):
    async def marked(message) -> None:
        if message["type"] == "http.response.start":
            message = {**message, "headers": [*message.get("headers", []), MARK]}
        await send(message)

    return marked


def _pattern(route: str) -> re.Pattern:
    """``POST /api/projects/*/detection`` -> what fits it, with the IDs."""
    return re.compile(re.escape(route).replace(r"\*", "([^/]+)"))


class Allowance:
    """An app that runs its models only for the incidents the Worker allows."""

    def __init__(self, app, routes: Path = ROUTES) -> None:
        listed = json.loads(routes.read_text(encoding="utf-8"))
        self._app = app
        self._incident = [_pattern(r) for r in listed["for_an_incident"]]
        self._video = [_pattern(r) for r in listed["for_a_video"]]

    async def __call__(self, scope, receive, send) -> None:
        if scope["type"] != "http":
            return await self._app(scope, receive, send)
        asked = f"{scope['method']} {scope['path']}"
        incident = next((m for p in self._incident if (m := p.fullmatch(asked))), None)
        video = next((m for p in self._video if (m := p.fullmatch(asked))), None)
        if incident is None and video is None:
            return await self._app(scope, receive, send)
        said = dict(scope["headers"]).get(MAY_RUN)
        allowed = None if said is None or said == b"*" else set(said.decode("latin-1").split(","))
        if video is not None:
            # A search comes before there is an incident; one of an incident that is allowed is part of it.
            if allowed is None or allowed & self._made_from(video[1]):
                return await self._app(scope, receive, send)
            return await _refuse(send)
        about = self._incident_of(incident[1])
        if allowed is not None and about not in allowed:
            return await _refuse(send)

        async def telling(message) -> None:
            if about is not None and message["type"] == "http.response.start" and message["status"] < 400:
                message = {**message, "headers": [*message.get("headers", []), (RAN, about.encode("latin-1"))]}
            await send(message)

        await self._app(scope, receive, telling)

    def _incident_of(self, name: str) -> str | None:
        if not name.startswith("prj_"):
            return name
        try:
            return self._app.state.projects.get(name).incident_id
        except KeyError:
            return None

    def _made_from(self, video_id: str) -> set[str]:
        store = self._app.state.incident_store
        return {i.id for i in store.list() if store.get(i.id).video.video_id == video_id}


async def _refuse(send) -> None:
    body = json.dumps({"detail": "You have used your incidents for today. What you made stays in this browser, and "
                                 "opens as it is."}).encode()
    await send({"type": "http.response.start", "status": 429, "headers": [(b"content-type", b"application/json")]})
    await send({"type": "http.response.body", "body": body})


async def _say(send, status: int, text: bytes) -> None:
    await send({"type": "http.response.start", "status": status,
                "headers": [(b"content-type", b"text/plain"), (b"retry-after", b"1")]})
    await send({"type": "http.response.body", "body": text})


def app():
    """What uvicorn runs."""
    from backend.api.main import create_app

    return OneVisitor(Allowance(create_app()))


def main(port: int) -> None:
    """One backend after another, on one port. It stays open in between:
    requests wait there, and Modal sees that the container is well."""
    signal.signal(signal.SIGTERM, lambda *_: sys.exit(0))
    listener = socket.create_server(("0.0.0.0", port), backlog=128)
    while True:
        # Its temporary files too, so that nothing is left however it ends.
        with tempfile.TemporaryDirectory(prefix="visitor-", ignore_cleanup_errors=True) as folder:
            backend = subprocess.Popen(
                [sys.executable, "-m", "uvicorn", "--factory", "serve:app", "--fd", str(listener.fileno())],
                pass_fds=[listener.fileno()], env={**os.environ, "TMPDIR": folder})
            try:
                ended = backend.wait()
            finally:
                backend.kill()
        print(f"The backend ended ({ended}).", flush=True)
        if ended != ANOTHER_VISITOR:
            sys.exit(1)  # it failed: Modal starts another container


if __name__ == "__main__":
    main(int(sys.argv[1]))

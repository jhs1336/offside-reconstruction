"""Runs the backend in a container on Modal, for one visitor at a time.

    python serve.py PORT

Each session has a container to itself, but once it has ended, the next one
can be given the same container: a visitor who came a second after another had
left saw that one's projects (2026-12-30). So a backend belongs to the first
session that asks it anything. When another one does, it ends at once,
whatever it was doing, everything it made is deleted, and a new one starts.
The first question of the new session is answered with "503, try again", as
those are that come while a container starts.
"""

from __future__ import annotations

import asyncio
import os
import signal
import socket
import subprocess
import sys
import tempfile
from collections.abc import Callable

#: Which session a request belongs to. Modal adds it to each one.
SESSION = b"x-modal-server-session-id"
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
            return await self._app(scope, receive, send)
        if not self._leaving:
            self._leaving = True
            asyncio.get_running_loop().call_later(LEAVE_AFTER_S, self._leave)
        await _say(send, 503, b"Starting. Try again.")


async def _say(send, status: int, text: bytes) -> None:
    await send({"type": "http.response.start", "status": status,
                "headers": [(b"content-type", b"text/plain"), (b"retry-after", b"1")]})
    await send({"type": "http.response.body", "body": text})


def app():
    """What uvicorn runs."""
    from backend.api.main import create_app

    return OneVisitor(create_app())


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

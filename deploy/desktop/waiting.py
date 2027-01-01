"""The page that is there while the app itself is not: while it is set up, while
it moves its folder, and for the seconds it takes to start.

It is served at the app's own address, from the same listening socket, which
the backend takes over (``launch.py``). So a browser can be opened at once: it
shows this page, asks it how things are twice a second, and has the app as
soon as the backend answers instead.

The one who does the work calls ``ask`` and ``show``; ``page.html`` draws what
they say. Python's own library only: there is nothing else yet.
"""

from __future__ import annotations

import json
import socket
import sys
import threading
import time
from collections.abc import Sequence
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from backend.api.own_page import HEADERS, REFUSED, hosts_at, is_own

PAGE = Path(__file__).with_name("page.html")
STATE, ANSWER, STOP = "/setup/state", "/setup/answer", "/api/app/stop"
LARGEST_ANSWER = 10_000
#: The speed is that of the last so many seconds.
SPEED_OVER_S = 20.0


class Stopped(Exception):
    """The installer, or somebody else, asked the app to end."""


class _Server(ThreadingHTTPServer):
    daemon_threads = True

    def __init__(self, listener: socket.socket, page: Page) -> None:
        super().__init__(listener.getsockname(), _Handler, bind_and_activate=False)
        self.socket.close()
        self.socket, self.page = listener, page

    def handle_error(self, request, client_address) -> None:
        if not isinstance(sys.exc_info()[1], ConnectionError):  # a tab that was closed
            super().handle_error(request, client_address)


class _Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    timeout = 10  # a line that is kept open must not keep the backend waiting
    server: _Server

    def log_message(self, *args) -> None:
        pass

    def _send(self, status: int, body: bytes, kind: str = "application/json") -> None:
        self.send_response(status)
        for name, value in (("Content-Type", kind), ("Content-Length", str(len(body))), ("Cache-Control", "no-store"),
                            ("Connection", "close"), *HEADERS):
            self.send_header(name, value)
        self.end_headers()
        self.wfile.write(body)
        self.close_connection = True

    def _is_own(self) -> bool:
        headers = {name.lower(): value for name, value in self.headers.items()}
        once = all(len(self.headers.get_all(name) or []) <= 1 for name in ("Host", "Origin"))
        if once and is_own(self.command, self.path, headers, hosts_at(self.server.page.port)):
            return True
        self._send(403, json.dumps({"detail": REFUSED}).encode())
        return False

    def do_GET(self) -> None:
        if not self._is_own():
            return
        path = self.path.split("?")[0]
        if path == STATE:
            self._send(200, json.dumps(self.server.page.state()).encode())
        elif path.startswith("/api"):
            self._send(503, b'{"detail":"The app is starting."}')
        elif path in ("/", "/index.html"):
            self._send(200, PAGE.read_bytes(), "text/html; charset=utf-8")
        else:
            self._send(404, b"{}")

    def do_POST(self) -> None:
        if not self._is_own():
            return
        length = int(self.headers.get("Content-Length") or 0)
        if length > LARGEST_ANSWER:
            return self._send(413, b"{}")
        body = self.rfile.read(length)
        if self.path == STOP:
            self._send(202, b"{}")
            self.server.page.stop()
        elif self.path == ANSWER:
            try:
                said = json.loads(body)
                taken = self.server.page.answer(said["question"], said["button"], said.get("option"))
            except (ValueError, KeyError, TypeError):
                return self._send(422, b"{}")
            self._send(200 if taken else 409, b"{}")
        else:
            self._send(404, b"{}")


class Page:
    """What the browser shows, and what the user answers."""

    def __init__(self, listener: socket.socket, name: str) -> None:
        self.port, self._name = listener.getsockname()[1], name
        self._changed = threading.Condition()
        self._stopped = False
        self._question = 0
        self._answer: tuple[str, str | None] | None = None
        self._state: dict = {"title": "Starting", "text": []}
        self._speed: list[tuple[float, int]] = []
        self._server = _Server(listener, self)
        self._thread = threading.Thread(target=self._server.serve_forever, kwargs={"poll_interval": 0.1}, daemon=True)
        self._thread.start()

    # --- for who does the work -------------------------------------------------------

    def show(self, title: str, text: Sequence[str] = (), done: int | None = None, total: int = 0) -> None:
        """Say what is going on. ``done`` of ``total`` bytes, where that is known."""
        state: dict = {"title": title, "text": list(text)}
        with self._changed:
            if self._stopped:
                raise Stopped
            if done is not None and total > 0:
                if self._state.get("title") != title:
                    self._speed = []
                state["progress"] = {"done": done, "total": total, "left_s": self._left(done, total)}
            self._state = state

    def ask(self, title: str, text: Sequence[str] = (), buttons: Sequence[tuple[str, str]] = (("go", "Go on"),),
            options: Sequence[dict] = (), chosen: str | None = None, bad: bool = False) -> tuple[str, str | None]:
        """Ask something and wait for the answer: the button, and the option
        that was chosen. The first button is the main one."""
        with self._changed:
            self._question += 1
            self._answer = None
            self._state = {"title": title, "text": list(text), "question": self._question, "bad": bad,
                           "buttons": [{"id": i, "label": label} for i, label in buttons],
                           "options": list(options), "chosen": chosen}
            while self._answer is None and not self._stopped:
                self._changed.wait(1.0)
            if self._stopped:
                raise Stopped
            return self._answer

    def close(self) -> None:
        """No more answers from here: who asks next waits for the backend. The socket stays open."""
        self._server.shutdown()
        self._thread.join()

    def _left(self, done: int, total: int) -> float | None:
        now = time.monotonic()
        self._speed = [*(s for s in self._speed if now - s[0] <= SPEED_OVER_S), (now, done)]
        (then, before), took = self._speed[0], now - self._speed[0][0]
        return (total - done) / ((done - before) / took) if took >= 3 and done > before else None

    # --- for the browser -------------------------------------------------------------

    def state(self) -> dict:
        with self._changed:
            return {"name": self._name, **self._state}

    def answer(self, question: int, button: str, option: str | None) -> bool:
        """Whether that is what is being asked now."""
        with self._changed:
            now = self._state
            if (question != now.get("question") or self._answer is not None
                    or button not in [b["id"] for b in now["buttons"]]
                    or (now["options"] and option not in [o["id"] for o in now["options"]])):
                return False
            self._answer = (button, option)
            self._state = {"title": now["title"], "text": []}
            self._changed.notify_all()
            return True

    def stop(self) -> None:
        with self._changed:
            self._stopped = True
            self._changed.notify_all()

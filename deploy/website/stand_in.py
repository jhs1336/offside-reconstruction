"""Stands in for Modal on this PC, so that the whole website can be tried
without deploying it.

    uv run --no-sync python deploy/website/stand_in.py
    cd deploy/website/worker; pnpm dev        # the site, at http://localhost:8787

It answers as a Modal Server with sessions does, at the addresses the Worker
asks: it starts the website's backend here for each session, ends it when it
is told to or when nothing has been asked for the session's idle time, and
answers 401 without a session. ``POST /stand-in/lose`` takes the backends away
and leaves their sessions, as happens now and then at Modal: every request
then gets a 502.

With ``--modal`` the sessions are real ones, started with this account's own
sign-in. That costs money, as a visitor would:

    uv run --isolated --no-project --with modal --with httpx --with starlette --with uvicorn python deploy/website/stand_in.py --modal
"""

from __future__ import annotations

import argparse
import asyncio
import contextlib
import json
import os
import secrets
import socket
import subprocess
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path

import httpx
import uvicorn
from starlette.applications import Starlette
from starlette.requests import Request
from starlette.responses import JSONResponse, Response, StreamingResponse
from starlette.routing import Route

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
PORT = 8791
#: What the Worker needs to know, for ``wrangler dev``.
DEV_VARS = HERE / "worker" / ".dev.vars"
#: Not passed on, either way: they are about one connection.
OF_THE_CONNECTION = {"connection", "keep-alive", "transfer-encoding", "host", "modal-authorization", "content-length"}


@dataclass
class Session:
    token: str
    idle_s: float
    url: str
    headers: dict[str, str]
    process: subprocess.Popen | None = None
    asked: int = 0  # requests under way
    last: float = field(default_factory=time.monotonic)

    def stop(self) -> None:
        if self.process is not None:
            self.process.kill()
            self.process.wait()


class Here:
    """Backends on this PC."""

    def __init__(self) -> None:
        self.sessions: dict[str, Session] = {}

    async def start(self, idle_s: int) -> str:
        with socket.create_server(("127.0.0.1", 0)) as free:
            port = free.getsockname()[1]
        token = secrets.token_hex(16)
        process = subprocess.Popen(
            [sys.executable, "-m", "uvicorn", "--factory", "serve:app", "--port", str(port), "--log-level", "warning"],
            cwd=HERE, env={**os.environ, "OFFSIDE_EDITION": "website", "PYTHONPATH": str(ROOT)})
        self.sessions[token] = Session(token, idle_s, f"http://127.0.0.1:{port}",
                                       {"x-modal-server-session-id": f"sd-{token[:8]}"}, process)
        return token

    async def end(self, token: str) -> None:
        if (session := self.sessions.pop(token, None)) is not None:
            await asyncio.to_thread(session.stop)


class AtModal:
    """Real sessions, started as this computer's Modal account."""

    def __init__(self, app: str) -> None:
        import modal

        self.server = modal.Server.from_name(app, "Backend")
        self.sessions: dict[str, Session] = {}

    async def start(self, idle_s: int) -> str:
        url = await self.server.get_url.aio()
        token = (await self.server.sessions.start.aio(idle_timeout=idle_s)).token
        self.sessions[token] = Session(token, idle_s, url, {"modal-authorization": f"Bearer {token}"})
        return token

    async def end(self, token: str) -> None:
        if self.sessions.pop(token, None) is not None:
            await self.server.sessions.terminate.aio(token)


def build(place: Here | AtModal) -> Starlette:
    @contextlib.asynccontextmanager
    async def lifespan(app: Starlette):
        async def watch() -> None:
            while True:
                await asyncio.sleep(1)
                for s in list(place.sessions.values()):
                    if s.asked == 0 and time.monotonic() - s.last > s.idle_s:
                        print(f"Nothing was asked for {s.idle_s:g} s: the session ends.", flush=True)
                        await place.end(s.token)

        async with httpx.AsyncClient(timeout=httpx.Timeout(300, connect=5)) as client:
            app.state.client = client
            task = asyncio.create_task(watch())
            try:
                yield
            finally:
                task.cancel()
                for token in list(place.sessions):
                    await place.end(token)

    async def start(request: Request) -> Response:
        if not request.headers.get("authorization", "").startswith("Bearer wk-"):
            return JSONResponse({"error": "unauthorized"}, 401)
        token = await place.start(int(request.headers.get("x-modal-server-session-idle-timeout", 600)))
        print("A session starts.", flush=True)
        return JSONResponse({"session_id": f"sd-{token[:8]}", "token": token})

    async def terminate(request: Request) -> Response:
        print("A session is ended.", flush=True)
        await place.end(request.headers.get("x-modal-server-session-token", ""))
        return JSONResponse({})

    async def lose(_: Request) -> Response:
        for s in place.sessions.values():
            s.stop()
            s.url = "http://127.0.0.1:9"  # nobody
        return JSONResponse({"lost": len(place.sessions)})

    async def pass_on(request: Request) -> Response:
        s = place.sessions.get(request.headers.get("modal-authorization", "").removeprefix("Bearer "))
        if s is None:
            return JSONResponse({"error": "session token required"}, 401)
        s.asked += 1

        def over() -> None:
            s.asked, s.last = s.asked - 1, time.monotonic()

        headers = [(k, v) for k, v in request.headers.items() if k not in OF_THE_CONNECTION] + list(s.headers.items())
        client: httpx.AsyncClient = request.app.state.client
        body = None if request.method in ("GET", "HEAD") else await request.body()
        try:
            answer = await client.send(client.build_request(request.method, f"{s.url}{request.url.path}",
                                                            params=request.url.query, headers=headers, content=body), stream=True)
        except httpx.TransportError:
            over()
            return Response("no healthy upstream", 502)

        async def pieces():
            try:
                async for piece in answer.aiter_raw():
                    yield piece
            finally:
                await answer.aclose()
                over()

        response = StreamingResponse(pieces(), answer.status_code)
        response.raw_headers = [(k.lower(), v) for k, v in answer.headers.raw
                                if k.decode().lower() not in OF_THE_CONNECTION]
        return response

    return Starlette(lifespan=lifespan, routes=[
        Route("/_modal/sessions/start", start, methods=["POST"]),
        Route("/_modal/sessions/terminate", terminate, methods=["POST"]),
        Route("/stand-in/lose", lose, methods=["POST"]),
        Route("/{path:path}", pass_on, methods=["GET", "HEAD", "POST", "PUT", "PATCH", "DELETE"]),
    ])


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--modal", action="store_true", help="start real sessions, which cost money")
    parser.add_argument("--port", type=int, default=PORT)
    args = parser.parse_args()
    if not DEV_VARS.exists():
        DEV_VARS.write_text(f'MODAL_URL="http://127.0.0.1:{args.port}"\nMODAL_TOKEN="wk-stand.ws-in"\n'
                            f'SEAL_KEY="{secrets.token_hex(16)}"\n', encoding="utf-8")
        print(f"Wrote {DEV_VARS}", flush=True)
    place = AtModal(json.loads((ROOT / "app-name.json").read_text(encoding="utf-8"))["id"]) if args.modal else Here()
    uvicorn.run(build(place), host="127.0.0.1", port=args.port, log_level="warning")


if __name__ == "__main__":
    main()

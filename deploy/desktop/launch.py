"""Starts the desktop app: the backend and the built interface at one address
on this computer, opened in the browser.

    uv run --no-sync python deploy/desktop/launch.py

It keeps its projects in a folder of its own, apart from the repository's
``data/``. The ``OFFSIDE_..._DIR`` settings still say otherwise where they
are given.
"""

from __future__ import annotations

import argparse
import json
import os
import socket
import sys
import threading
import time
import urllib.request
import webbrowser
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))

from backend.app_name import ID, NAME  # noqa: E402

INTERFACE = REPO_ROOT / "apps" / "web" / "dist"
HOST = "127.0.0.1"  # this computer only
#: Always the same: the browser keeps the user's choices by address.
PORT = 8765


def home() -> Path:
    """Where the app keeps what is the user's."""
    if sys.platform == "win32":
        base = Path(os.environ.get("LOCALAPPDATA") or Path.home() / "AppData" / "Local")
    else:
        base = Path(os.environ.get("XDG_DATA_HOME") or Path.home() / ".local" / "share")
    return base / ID


def set_folders(root: Path) -> None:
    """Say where to keep things, unless a setting does already."""
    for name in ("incidents", "projects", "videos", "cache"):
        os.environ.setdefault(f"OFFSIDE_{name.upper()}_DIR", str(root / name))
    # The first is where the video of an imported project goes; it is the app's own.
    os.environ.setdefault("OFFSIDE_MEDIA_ROOTS", os.pathsep.join([str(root / "media"), str(Path.home() / "Videos")]))


def build_app(interface: Path = INTERFACE):
    """The backend's routes, and the interface at every other address."""
    from fastapi.staticfiles import StaticFiles

    from backend.api.features import EDITIONS
    from backend.api.main import create_app

    app = create_app(EDITIONS["desktop"])
    app.mount("/", StaticFiles(directory=interface, html=True), name="interface")
    return app


def already_running(port: int) -> bool:
    """Whether the desktop app is what answers at this port."""
    try:
        with urllib.request.urlopen(f"http://{HOST}:{port}/api/features", timeout=2) as answer:
            return json.load(answer).get("edition") == "desktop"
    except (OSError, ValueError, AttributeError):
        return False


def is_free(port: int) -> bool:
    with socket.socket() as s:
        try:
            s.bind((HOST, port))
        except OSError:
            return False
    return True


def main() -> int:
    parser = argparse.ArgumentParser(description=f"Starts {NAME}.")
    parser.add_argument("--port", type=int, default=PORT)
    parser.add_argument("--no-browser", action="store_true", help="only say the address")
    args = parser.parse_args()
    address = f"http://{HOST}:{args.port}/"

    if already_running(args.port):
        print(f"{NAME} is running already: {address}")
        if not args.no_browser:
            webbrowser.open(address)
        return 0
    if not is_free(args.port):
        print(f"Another program uses port {args.port}. Give another one with --port.", file=sys.stderr)
        return 1
    if not (INTERFACE / "index.html").is_file():
        print("The interface is not built yet. In apps/web, run: pnpm build", file=sys.stderr)
        return 1

    set_folders(home())
    import uvicorn

    server = uvicorn.Server(uvicorn.Config(build_app(), host=HOST, port=args.port, log_level="warning"))

    def announce() -> None:
        while not server.started:
            if server.should_exit:
                return
            time.sleep(0.1)
        print(f"{NAME} is running at {address} (Ctrl+C stops it)", flush=True)
        if not args.no_browser:
            webbrowser.open(address)

    threading.Thread(target=announce, daemon=True).start()
    server.run()
    return 0 if server.started else 1


if __name__ == "__main__":
    raise SystemExit(main())

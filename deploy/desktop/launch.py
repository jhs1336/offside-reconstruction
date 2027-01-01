"""Starts the desktop app: the backend and the built interface at one address
on this computer, opened in the browser.

    uv run --no-sync python deploy/desktop/launch.py

The installed app starts this with a Python of its own. It then also gets what
is still missing (``set_up``), says what goes on in a file instead of a window
(``log.txt`` in the app's folder), and ends by itself once its page is closed.

It keeps its projects in a folder of its own (``own_folder``), apart from the
repository's ``data/``. The ``OFFSIDE_..._DIR`` settings still say otherwise
where they are given.

Until the packages are there, only Python's own library can be used: what
needs more is imported in the functions that start the backend.
"""

from __future__ import annotations

import argparse
import contextlib
import os
import socket
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request
import webbrowser
from collections.abc import Iterator
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parents[1]
for needed in (HERE, REPO_ROOT):
    if str(needed) not in sys.path:
        sys.path.insert(0, str(needed))

from backend.api.own_folder import LOG, OLD_LOG, PARTS, CannotMove, OwnFolder  # noqa: E402
from backend.api.own_page import OwnPageOnly, hosts_at  # noqa: E402
from backend.app_name import ID, NAME  # noqa: E402
from set_up import SetUp  # noqa: E402
from waiting import Page, Stopped  # noqa: E402

INTERFACE = HERE / "dist"
HOST = "127.0.0.1"  # this computer only
#: Always the same where it can be: the browser keeps the user's choices by address.
PORT = 8765
OTHER_PORTS = range(PORT + 1, PORT + 20)
#: Without a page for this long, the installed app ends (s). A page that is
#: loaded again is away for a moment, and a browser that restarts for longer.
LEAVES_AFTER_S = 60.0
#: Nobody has come yet: the browser can take its time.
WAITS_FOR_THE_FIRST_S = 600.0


def home() -> Path:
    """Where the app keeps what is the user's, unless they chose another folder."""
    if sys.platform == "win32":
        base = Path(os.environ.get("LOCALAPPDATA") or Path.home() / "AppData" / "Local")
    else:
        base = Path(os.environ.get("XDG_DATA_HOME") or Path.home() / ".local" / "share")
    return base / ID


#: The settings that are from here, and not the user's own.
_ours: set[str] = set()


def set_folders(root: Path) -> None:
    """Say where to keep things, unless a setting does already."""
    wanted = {f"OFFSIDE_{name.upper()}_DIR": str(root / name) for name in PARTS if name != "media"}
    # The first is where the video of an imported project goes; it is the app's own.
    wanted["OFFSIDE_MEDIA_ROOTS"] = os.pathsep.join([str(root / "media"), str(Path.home() / "Videos")])
    for name, value in wanted.items():
        if name not in os.environ:
            os.environ[name] = value
            _ours.add(name)


def set_models(app: Path, root: Path) -> None:
    """The installed app has every model beside its code, and looks nowhere else."""
    os.environ["HF_HOME"] = str(app / "models" / "huggingface")
    os.environ["TORCH_HOME"] = str(app / "models" / "torch")
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["MPLCONFIGDIR"] = str(root / "cache" / "matplotlib")


def build_app(port: int = PORT, interface: Path = INTERFACE, this=None):
    """The backend's routes, and the interface at every other address, for the
    app's own page. ``this``: what the launcher tells it (``this_app``)."""
    from fastapi.staticfiles import StaticFiles

    from backend.api.features import EDITIONS
    from backend.api.main import create_app
    from backend.api.this_app import Counted

    app = create_app(EDITIONS["desktop"])
    app.state.this_app = this
    app.mount("/", StaticFiles(directory=interface, html=True), name="interface")
    if this is not None:
        app.add_middleware(Counted, this=this)
    app.add_middleware(OwnPageOnly, hosts=hosts_at(port))  # the last one added is the first one asked
    return app


def listen(port: int) -> socket.socket | None:
    """The one socket for everything that answers here (``None``: another
    program has the port)."""
    listener = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    try:
        if sys.platform == "win32":  # no other program can take the address as well
            listener.setsockopt(socket.SOL_SOCKET, socket.SO_EXCLUSIVEADDRUSE, 1)
        listener.bind((HOST, port))
        listener.listen(128)
        return listener
    except OSError:
        listener.close()
        return None


def address(port: int) -> str:
    return f"http://{HOST}:{port}/"


def answers(port: int) -> bool:
    with socket.socket() as line:
        line.settimeout(1)
        return line.connect_ex((HOST, port)) == 0


def running_at(folder: OwnFolder, wait_s: float = 10.0) -> int | None:
    """The port of the copy that holds the folder. It can have only just started."""
    until = time.monotonic() + wait_s
    while True:
        said = folder.running()
        if said is not None and answers(said[0]):
            return said[0]
        if time.monotonic() >= until:
            return None
        time.sleep(0.2)


def stop_running(folder: OwnFolder, wait_s: float = 30.0) -> bool:
    """End the copy that runs, if there is one, and wait until it has."""
    until, asked = time.monotonic() + wait_s, False
    while time.monotonic() < until:
        with folder.held() as alone:
            if alone:
                return True
        said = folder.running()
        if said is not None and not asked:
            with contextlib.suppress(OSError):
                urllib.request.urlopen(urllib.request.Request(f"{address(said[0])}api/app/stop", data=b"", method="POST"),
                                       timeout=5).close()
                asked = True
        time.sleep(0.3)
    return False


def tell(text: str, bad: bool = False) -> None:
    """Without a window to print in, in a box of its own where it is bad."""
    if sys.__stdout__ is not None:
        print(text, file=sys.stderr if bad else sys.stdout, flush=True)
    elif bad and sys.platform == "win32":
        import ctypes

        ctypes.windll.user32.MessageBoxW(None, text, NAME, 0x10 | 0x10000)


@contextlib.contextmanager
def written_down(folder: Path) -> Iterator[None]:
    """Without a window, everything that would be printed goes into a file."""
    if sys.__stdout__ is not None:
        yield
        return
    folder.mkdir(parents=True, exist_ok=True)
    log = folder / LOG
    with contextlib.suppress(OSError):
        os.replace(log, folder / OLD_LOG)
    with log.open("w", encoding="utf-8", errors="replace", buffering=1) as out:
        sys.stdout = sys.stderr = out
        try:
            yield
        finally:
            sys.stdout, sys.stderr = sys.__stdout__, sys.__stderr__


def prepare_folder(folder: OwnFolder, page: Page) -> None:
    """Move it if that was asked for, and do not start without it."""
    if (to := folder.moving_to) is not None:
        def progress(done: int, total: int) -> None:
            page.show("Moving your projects", [f"They go to {to}"], done, total)

        try:
            progress(0, 0)
            folder.move(progress)
        except CannotMove as exc:
            page.ask("Your projects stay where they are", [str(exc)], bad=True)
    else:
        folder.move()  # what a move before left behind
    while not folder.is_there():
        button, _ = page.ask("Your projects cannot be reached",
                             [f"They are in {folder.folder}, and that folder is not there. If it is on a drive that is not "
                              "connected, connect it and try again."], bad=True,
                             buttons=[("again", "Try again"), ("afresh", "Start without them")])
        if button == "afresh":
            folder.back_to_usual()


def serve(app, listener: socket.socket, this, stays: bool) -> None:
    """Until it is told to stop, or ``stays`` is false and nobody is there any more."""
    import uvicorn

    from backend.api.this_app import is_busy

    server = uvicorn.Server(uvicorn.Config(app, log_level="warning", timeout_graceful_shutdown=5))

    def watch() -> None:
        started = time.monotonic()
        while not server.should_exit:
            if this.stopping.wait(1.0):
                break
            patience = LEAVES_AFTER_S if this.seen else WAITS_FOR_THE_FIRST_S
            if (not stays and time.monotonic() - started > LEAVES_AFTER_S and this.unused_s() > patience
                    and not is_busy(app.state)):
                break
        this.stopping.set()
        server.should_exit = True

    threading.Thread(target=watch, daemon=True).start()
    server.run(sockets=[listener])
    this.stopping.set()


def start_again(port: int, set_up: bool) -> None:
    """A new process, which has none of the models in memory. The page that is open finds it."""
    args = [sys.executable, str(Path(__file__).resolve()), "--no-browser", "--port", str(port), *(["--set-up"] if set_up else [])]
    # Nothing is said of its input or output: with one of them given, Windows makes up the others where there is no
    # console, and the first thing it printed would end it.
    # It is not told where things are now: they can have been moved, and it would look in the old folder.
    subprocess.Popen(args, close_fds=True, env={k: v for k, v in os.environ.items() if k not in _ours})


def run(args: argparse.Namespace, folder: OwnFolder) -> int:
    setup = SetUp(REPO_ROOT)
    installed = setup.is_installed_copy
    wanted = [args.port] if args.port is not None else [PORT, *OTHER_PORTS]
    listener = next((found for port in wanted if (found := listen(port)) is not None), None)
    if listener is None:
        tell(f"Another program uses port {wanted[0]}. Give another one with --port.", bad=True)
        return 1
    port, then = listener.getsockname()[1], "end"
    with listener:
        folder.note_running(port)
        page = Page(listener, NAME)
        if not args.no_browser:
            webbrowser.open(address(port))
        try:
            if installed:
                setup.run(page, choose=args.set_up)
            prepare_folder(folder, page)
            page.show("Starting")
            set_folders(folder.folder)
            if installed:
                set_models(REPO_ROOT, folder.folder)
            from backend.api.this_app import ThisApp

            this = ThisApp(folder, setup.version, REPO_ROOT, setup.runs_on)
            app = build_app(port, this=this)
        except Stopped:
            return 0
        finally:
            page.close()
        tell(f"{NAME} is running at {address(port)}" + ("" if installed else " (Ctrl+C stops it)"))
        serve(app, listener, this, stays=not installed)
        then = this.then
    if then != "end":
        args.again = (port, then == "set up")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=f"Starts {NAME}.")
    parser.add_argument("--port", type=int, help=f"default: {PORT}, or the next one that is free")
    parser.add_argument("--no-browser", action="store_true", help="only say the address")
    parser.add_argument("--set-up", action="store_true", help="ask again what it should run on (the installed app)")
    parser.add_argument("--stop", action="store_true", help="end the copy that is running")
    parser.add_argument("--forget", choices=("cache", "everything"),
                        help="delete the cache, or the user's projects too (when the app is removed)")
    args = parser.parse_args()
    folder = OwnFolder(home(), ID)
    args.again = None
    if args.stop or args.forget:
        if folder.usual.is_dir() and not stop_running(folder):
            return 1
        if args.forget:
            folder.forget(projects=args.forget == "everything")
        return 0
    if not (INTERFACE / "index.html").is_file():
        tell("The interface is not built yet. In apps/web, run: pnpm build --mode desktop", bad=True)
        return 1
    with folder.held() as alone:
        if not alone:
            port = running_at(folder)
            if port is None:
                tell(f"{NAME} is running already, but it does not answer. End it in the Task Manager (python), or restart "
                     "the computer.", bad=True)
                return 1
            tell(f"{NAME} is running already: {address(port)}")
            if not args.no_browser:
                webbrowser.open(address(port))
            return 0
        with written_down(folder.usual):
            try:
                result = run(args, folder)
            except Exception as exc:  # noqa: BLE001 - nobody would see it otherwise
                if sys.__stdout__ is not None:
                    raise
                import traceback

                traceback.print_exc()
                tell(f"{NAME} could not start: {exc}\n\nMore about it is in {folder.usual / LOG}", bad=True)
                return 1
    if args.again is not None:
        start_again(*args.again)
    return result


if __name__ == "__main__":
    raise SystemExit(main())

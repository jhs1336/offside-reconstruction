"""Gets what the installed app needs: the packages for this computer's graphics
card, and the models.

The installer brings the app's own code and a Python, and ``downloads.json``
(made by ``build.py``): every file there is to get, with its size and its
checksum. What is there already is in ``installed.json``. So the first start
gets everything, the first one after an update gets only what has changed, and
any other start gets nothing.

- **Packages** go into the app's own Python (``python/``), from PyPI and
  PyTorch, as pip would put them there: pip does.
- **Models** go into ``models/`` beside the code, which an update leaves alone.
- A download that was cut off goes on where it was. A file counts only once
  its checksum is right.

Python's own library only: what it gets is what is missing.
"""

from __future__ import annotations

import hashlib
import http.client
import json
import os
import shutil
import ssl
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request
import zipfile
from collections.abc import Callable
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from dataclasses import dataclass, field
from pathlib import Path

from waiting import Page, Stopped

CONTENTS, INSTALLED, DOWNLOADS = "downloads.json", "installed.json", "downloads"
CHECK = Path(__file__).with_name("check.py")
#: What the packages can be made for (pyproject.toml's extras), in the order they are offered.
KINDS = {
    "cu128": ("NVIDIA graphics card", "GeForce RTX or GTX 16, or a newer one. The fastest."),
    "xpu": ("Intel Arc graphics", "A card, or a processor with Arc graphics in it."),
    "cpu": ("Another graphics card, or none", "Everything works, but it takes several times as long."),
}
#: Lines at a time, and what one of them gets at once.
LINES, PIECE = 8, 32 << 20
#: One that gets nowhere this often is given up.
TRIES = 6
PART = 1 << 18
#: Packages take this much more room once they are unpacked, and both are there for a while.
UNPACKED = 3.4
ROOM = 1_000_000_000


class SetUpFailed(RuntimeError):
    """Why, in words for the user."""


class DoesNotLoad(SetUpFailed):
    """Everything is there, and something of it does not work."""


# --- this computer --------------------------------------------------------------------


def graphics_cards() -> list[str]:
    """The names of those that are in this computer and on."""
    if sys.platform != "win32":
        return []
    import ctypes
    from ctypes import wintypes

    class Device(ctypes.Structure):
        _fields_ = [("cb", wintypes.DWORD), ("name", wintypes.WCHAR * 32), ("text", wintypes.WCHAR * 128),
                    ("flags", wintypes.DWORD), ("id", wintypes.WCHAR * 128), ("key", wintypes.WCHAR * 128)]

    found, n = [], 0
    device = Device(cb=ctypes.sizeof(Device))
    while ctypes.windll.user32.EnumDisplayDevicesW(None, n, ctypes.byref(device), 0):
        if device.text not in found:  # one for each screen it can have
            found.append(device.text)
        n += 1
    return found


def kind_for(cards: list[str]) -> tuple[str, str | None]:
    """What to get for these cards, and the one it is for."""
    for kind, maker, line in (("cu128", "nvidia", ""), ("xpu", "intel", "arc")):
        for card in cards:
            if maker in card.lower() and line in card.lower():
                return kind, card
    return "cpu", None


# --- what there is to do --------------------------------------------------------------


@dataclass(frozen=True)
class Piece:
    """A part of a file, which one line gets."""

    file: dict
    number: int
    start: int
    size: int

    @property
    def name(self) -> str:
        return f"{self.file['sha256']}.{self.number}"


@dataclass
class ToDo:
    packages: list[dict] = field(default_factory=list)
    models: list[dict] = field(default_factory=list)
    #: Names of packages that are not needed any more.
    left_over: list[str] = field(default_factory=list)

    @property
    def size(self) -> int:
        return sum(f["size"] for f in (*self.packages, *self.models))

    @property
    def room(self) -> int:
        """Bytes that have to be free: the largest file is there twice while its pieces are joined."""
        largest = max((f["size"] for f in (*self.packages, *self.models)), default=0)
        return int(sum(p["size"] for p in self.packages) * (1 + UNPACKED) + sum(m["size"] for m in self.models)) + largest + ROOM

    def __bool__(self) -> bool:
        return bool(self.packages or self.models or self.left_over)


def _read(path: Path) -> dict:
    try:
        said = json.loads(path.read_text(encoding="utf-8"))
        return said if isinstance(said, dict) else {}
    except (OSError, ValueError):
        return {}


class SetUp:
    def __init__(self, app: Path, python: Path | None = None) -> None:
        """``app``: where the installer put it. ``python``: the one to put the
        packages in (the app's own, which runs this)."""
        self.app, self.python = app, python or Path(sys.executable).with_name("python.exe")
        self.contents = _read(app / CONTENTS)
        self._ssl: ssl.SSLContext | None = None

    @property
    def is_installed_copy(self) -> bool:
        """Not the repository: there, ``uv`` sees to the packages."""
        return bool(self.contents)

    @property
    def version(self) -> str:
        return self.contents.get("version", "from the repository")

    @property
    def runs_on(self) -> str | None:
        kind = _read(self.app / INSTALLED).get("runs_on")
        return kind if kind in KINDS else None

    def to_do(self, kind: str) -> ToDo:
        """What is missing for this kind of computer."""
        there = _read(self.app / INSTALLED)
        packages, models = there.get("packages", {}), there.get("models", {})
        wanted = self.contents["packages"][kind]
        names = {p["name"] for p in wanted}
        return ToDo(
            packages=[p for p in wanted if packages.get(p["name"]) != p["sha256"]],
            models=[m for m in self.contents["models"] if models.get(m["file"]) != m["sha256"] or not self._is_there(m)],
            left_over=sorted(set(packages) - names))

    def _is_there(self, model: dict) -> bool:
        """An emptied folder is noticed; what is in the files was checked when they came."""
        return all((self.app / "models" / path).is_file() for path in model["paths"])

    def _note(self, **changes) -> None:
        said = {**_read(self.app / INSTALLED), **changes}
        temp = self.app / f"{INSTALLED}.part"
        temp.write_text(json.dumps(said, indent=1), encoding="utf-8")
        os.replace(temp, self.app / INSTALLED)

    # --- with the user ---------------------------------------------------------------

    def run(self, page: Page, choose: bool = False) -> None:
        """Get what is missing. Asks which card there is the first time, and
        with ``choose``. An update goes by what was chosen."""
        kind = self.runs_on
        if kind is not None and not choose and not self.to_do(kind) and _read(self.app / INSTALLED).get("works"):
            return
        if kind is None or choose:
            kind = self._ask_kind(page)
            if kind is None:
                return
        while True:
            try:
                self.get(kind, page)
                card = self.check(kind, page)
                self._note(runs_on=kind, works=True)
                if card is not None or kind == "cpu":
                    return
                kind = self._card_does_not_work(page, kind)
            except DoesNotLoad as exc:
                button, _ = page.ask("Something that was installed does not work", [str(exc)], bad=True,
                                     buttons=[("again", "Try again"), ("fresh", "Download the packages again")])
                if button == "fresh":
                    self._note(packages={})
            except SetUpFailed as exc:
                page.ask("That did not work", [str(exc), "Everything that was downloaded is kept."],
                         buttons=[("again", "Try again")], bad=True)

    def _ask_kind(self, page: Page) -> str | None:
        found, card = kind_for(graphics_cards())
        before = self.runs_on
        started = _read(self.app / INSTALLED).get("chosen")
        options = [{"id": kind, "name": name, "about": about, "size": self._left(kind)} for kind, (name, about) in KINDS.items()]
        text = [f"Found in this computer: {card}." if card else "No graphics card was found that the models can run on."]
        if before is None and started in KINDS:
            text = ["The download was interrupted. What had come is still there, and it goes on from there.", *text]
        elif before is None:
            text = ["Before the first start, the app downloads the models and what they need to run on this computer. "
                    "After that it works without the internet.", *text]
        buttons = [("go", "Use this" if before else "Go on" if started in KINDS else "Download"), *([("back", "Leave it as it is")] if before else [])]
        while True:
            button, kind = page.ask("What should it run on?", text, buttons=buttons, options=options,
                                    chosen=before or (started if started in KINDS else found))
            if button == "back":
                return None
            to_do, free = self.to_do(kind), shutil.disk_usage(self.app).free
            needs = to_do.room - (to_do.size - self._left(kind))
            if needs <= free:
                self._note(chosen=kind)
                return kind
            page.ask("There is not enough room", [f"It takes {needs / 1e9:.0f} GB while it is being set up, and there are "
                                                  f"{free / 1e9:.1f} GB free on {self.app.anchor}"],
                     buttons=[("again", "I have made room")], bad=True)

    def _left(self, kind: str) -> int:
        """Bytes still to come: not those of a download that was interrupted."""
        size, folder = 0, self.app / DOWNLOADS
        for f in (*(to_do := self.to_do(kind)).packages, *to_do.models):
            there = sum(part.stat().st_size for part in folder.glob(f"{f['sha256']}.*.part"))
            size += 0 if (folder / f"{f['sha256']}.ok").is_file() else max(f["size"] - there, 0)
        return size

    def _card_does_not_work(self, page: Page, kind: str) -> str:
        why = {"cu128": "Install the newest driver from nvidia.com and try again. Cards from before the GTX 16 series do "
                        "not work.",
               "xpu": "Install the newest graphics driver from intel.com and try again. Only Arc graphics work."}[kind]
        button, _ = page.ask("The graphics card cannot be used", [self._why or "It does not answer.", why], bad=True,
                             buttons=[("cpu", "Go on without it"), ("again", "Try again")])
        return "cpu" if button == "cpu" else kind

    # --- getting it ------------------------------------------------------------------

    def get(self, kind: str, page: Page) -> None:
        to_do = self.to_do(kind)
        if not to_do:
            return
        folder = self.app / DOWNLOADS
        folder.mkdir(exist_ok=True)
        wanted = {f["sha256"] for f in (*to_do.packages, *to_do.models)}
        for old in folder.iterdir():  # of a version that was never finished
            if old.is_file() and old.name.split(".")[0] not in wanted:
                old.unlink(missing_ok=True)
        self._download([*to_do.packages, *to_do.models], folder, page)
        for model in to_do.models:
            self._put_model(model, folder)
        if to_do.packages or to_do.left_over:
            self._install(to_do, folder, page)
        paths = sorted({path for m in self.contents["models"] for path in m["paths"]})
        for old in set(_read(self.app / INSTALLED).get("model_paths", [])) - set(paths):
            (self.app / "models" / old).unlink(missing_ok=True)
        self._note(model_paths=paths, models={m["file"]: m["sha256"] for m in self.contents["models"]})
        shutil.rmtree(folder, ignore_errors=True)

    def _download(self, files: list[dict], folder: Path, page: Page) -> None:
        """Every file, to ``<checksum>.ok``. A large one comes in pieces, over
        several lines: servers slow down each line by itself, and some to
        a crawl."""
        files = [f for f in files if not (folder / f"{f['sha256']}.ok").is_file()]
        pieces = [Piece(f, n, start, min(PIECE, f["size"] - start)) for f in files
                  for n, start in enumerate(range(0, f["size"], PIECE))]
        left = {f["sha256"]: sum(p.file is f for p in pieces) for f in files}
        got: dict[str, int] = {}
        total, stop = sum(f["size"] for f in files), threading.Event()
        with ThreadPoolExecutor(LINES) as pool:
            def start(some: list[Piece]) -> dict:
                return {pool.submit(self._fetch, p, folder, stop, lambda n, key=p.name: got.__setitem__(key, n)): p.file for p in some}

            # The large ones first, so that the last minutes are not one file's.
            running, again = start(sorted(pieces, key=lambda p: -p.file["size"])), set()
            try:
                while running:
                    page.show("Downloading", ["You can leave this page open and do something else. If it is interrupted, "
                                              "it goes on from there the next time."], min(sum(got.values()), total), total)
                    for future in wait(running, timeout=0.5, return_when=FIRST_COMPLETED)[0]:
                        file, whole = running.pop(future), future.result()
                        sha = file["sha256"]
                        if whole is None:  # a piece
                            left[sha] -= 1
                            if left[sha] == 0:
                                running[pool.submit(self._join, file, folder)] = file
                        elif not whole:
                            if sha in again:  # twice: it is not the line
                                raise SetUpFailed(f"{file['file']} is not what it should be. There may be a newer version "
                                                  "of the app.")
                            again.add(sha)
                            mine = start([p for p in pieces if p.file is file])
                            left[sha] = len(mine)
                            running |= mine
            except BaseException:
                stop.set()
                pool.shutdown(wait=True, cancel_futures=True)
                raise

    def _join(self, file: dict, folder: Path) -> bool:
        """The pieces as one file. False: it is not what it should be, and none of it is left."""
        pieces = [folder / f"{file['sha256']}.{n}.part" for n in range(-(-file["size"] // PIECE))]
        whole, sha = folder / f"{file['sha256']}.joined", hashlib.sha256()
        with whole.open("wb") as out:
            for piece in pieces:
                with piece.open("rb") as part:
                    while data := part.read(PART):
                        sha.update(data)
                        out.write(data)
        right = sha.hexdigest() == file["sha256"]
        if right:
            os.replace(whole, folder / f"{file['sha256']}.ok")
        else:
            whole.unlink()
        for piece in pieces:
            piece.unlink()
        return right

    def _context(self) -> ssl.SSLContext:
        """Windows' own certificates, and those that come with pip: a new
        Windows gets some of its own only when its browser first needs them."""
        if self._ssl is None:
            self._ssl = ssl.create_default_context()
            try:
                from pip._vendor import certifi

                self._ssl.load_verify_locations(certifi.where())
            except (ImportError, OSError):
                pass
        return self._ssl

    def _fetch(self, piece: Piece, folder: Path, stop: threading.Event, tell: Callable[[int], None]) -> None:
        """One piece. It goes on from what there is of it."""
        part, failed = folder / f"{piece.name}.part", 0
        while not stop.is_set():
            there = part.stat().st_size if part.is_file() else 0
            if there > piece.size:
                part.unlink()
                continue
            tell(there)
            if there == piece.size:
                return
            try:
                self._go_on(piece, part, there, stop, tell)
            except urllib.error.HTTPError as exc:
                if exc.code in (403, 404, 410):
                    raise SetUpFailed(f"{piece.file['file']} is not there any more. There may be a newer version of the app.") from exc
                failed += 1
            except (OSError, http.client.HTTPException) as exc:
                if getattr(exc, "errno", None) == 28 or getattr(exc, "winerror", None) in (39, 112):
                    raise SetUpFailed(f"The drive is full ({self.app.anchor}).") from exc
                # A line that brings something before it breaks is tried for as long as it does.
                failed = 1 if part.is_file() and part.stat().st_size > there else failed + 1
            if failed >= TRIES:
                raise SetUpFailed("The download stopped. Check the internet connection.")
            stop.wait(min(2.0**failed, 20.0) if failed else 0)

    def _go_on(self, piece: Piece, part: Path, there: int, stop: threading.Event, tell: Callable[[int], None]) -> None:
        url, at = piece.file["url"], piece.start + there
        request = urllib.request.Request(url, headers={"Range": f"bytes={at}-{piece.start + piece.size - 1}"})
        secure = {"context": self._context()} if url.startswith("https:") else {}
        with urllib.request.urlopen(request, timeout=30, **secure) as answer, part.open("ab") as out:
            skip = at if answer.status != 206 else 0  # it sends the whole file, whatever it was asked
            while not stop.is_set() and there < piece.size:
                data = answer.read(min(PART, skip or piece.size - there))
                if not data:  # cut off: it ends like a whole one, and says nothing
                    raise ConnectionError("It was cut off.")
                if skip:
                    skip -= len(data)
                    continue
                out.write(data)
                there += len(data)
                tell(there)

    # --- putting it in place ---------------------------------------------------------

    def _put_model(self, model: dict, folder: Path) -> None:
        models, ready = self.app / "models", folder / f"{model['sha256']}.ok"
        if model.get("unpack"):
            with zipfile.ZipFile(ready) as archive:
                for path in model["paths"]:
                    target = models / path
                    target.parent.mkdir(parents=True, exist_ok=True)
                    target.write_bytes(archive.read(path))
            return
        target = models / model["paths"][0]
        target.parent.mkdir(parents=True, exist_ok=True)
        os.replace(ready, target)
        # Written down at once: if something goes wrong later, it is not fetched again.
        self._note(models={**_read(self.app / INSTALLED).get("models", {}), model["file"]: model["sha256"]})

    def _install(self, to_do: ToDo, folder: Path, page: Page) -> None:
        text = ["Putting everything in place. This takes a few minutes."]
        page.show("Installing", text)
        there = _read(self.app / INSTALLED).get("packages", {})
        changing = {*to_do.left_over, *(p["name"] for p in to_do.packages)}
        # If this is cut off, nobody knows what is there of those: they are put there again.
        self._note(works=False, packages={name: sha for name, sha in there.items() if name not in changing})
        site = self.python.parent / "Lib" / "site-packages"
        for broken in site.glob("~*"):  # what pip left when it was cut off
            shutil.rmtree(broken, ignore_errors=True)
        wheels = folder / "wheels"
        shutil.rmtree(wheels, ignore_errors=True)
        wheels.mkdir()
        unpacked = 0
        for p in to_do.packages:
            try:
                os.link(folder / f"{p['sha256']}.ok", wheels / p["file"])  # pip goes by the name
            except OSError:  # a drive that cannot have one file under two names
                shutil.copyfile(folder / f"{p['sha256']}.ok", wheels / p["file"])
            with zipfile.ZipFile(wheels / p["file"]) as archive:
                unpacked += sum(i.file_size for i in archive.infolist())
        known = [name for name in to_do.left_over if name in there]
        if known:
            self._pip(["uninstall", "--yes", *known], wheels, page, text)
        if to_do.packages:
            self._pip(["install", "--no-index", "--no-deps", "--force-reinstall", "--no-compile", "--no-warn-script-location",
                       *(p["file"] for p in to_do.packages)], wheels, page, text, unpacked)
        shutil.rmtree(wheels, ignore_errors=True)
        self._note(packages={p["name"]: p["sha256"] for p in to_do.packages}
                   | {name: sha for name, sha in there.items() if name not in changing})

    def _pip(self, args: list[str], where: Path, page: Page, text: list[str], grows: int = 0) -> None:
        """Run the app's own pip. How far it is, is how much there is of what it unpacks."""
        log = self.app / DOWNLOADS / "pip.txt"
        before = _free(self.app)
        with log.open("wb") as out:
            process = subprocess.Popen(
                [str(self.python), "-m", "pip", "--disable-pip-version-check", "--no-input", "--no-cache-dir", *args],
                cwd=where, stdout=out, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL,
                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
            try:
                while (ended := process.poll()) is None:
                    if grows:  # other programs write too, so it is not exact, and never quite full
                        page.show("Installing", text, min(max(before - _free(self.app), 0), int(grows * 0.98)), grows)
                    else:
                        page.show("Installing", text)
                    time.sleep(0.5)
            except Stopped:
                process.kill()
                process.wait()
                raise
        if ended != 0:
            last = log.read_text(encoding="utf-8", errors="replace").strip().splitlines()[-1:] or ["no reason was given"]
            raise SetUpFailed(f"The packages could not be installed: {last[0]}")

    def check(self, kind: str, page: Page) -> str | None:
        """The card the models will run on (``None``: the processor). Raises
        when something that is needed does not load."""
        text = ["Trying out what was installed. The first time takes a minute or two, as Windows looks at every new file."]
        page.show("Checking", text)
        process = subprocess.Popen([str(self.python), str(CHECK), kind], stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                                   stdin=subprocess.DEVNULL, creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
        said: list[tuple[bytes, bytes]] = []
        reader = threading.Thread(target=lambda: said.append(process.communicate()), daemon=True)
        reader.start()
        while reader.is_alive():
            try:
                page.show("Checking", text)
            except Stopped:
                process.kill()
                raise
            reader.join(0.5)
        try:
            found = json.loads(said[0][0].decode("utf-8", "replace").strip().splitlines()[-1])
        except (ValueError, IndexError):
            found = {"works": False, "why": f"It ended without saying why ({process.returncode})."}
        if not found["works"]:
            raise DoesNotLoad(found["why"])
        self._why = found.get("why")
        return found["card"]

    _why: str | None = None


def _free(path: Path) -> int:
    return shutil.disk_usage(path).free

"""The folder the desktop app keeps its things in, and moving it.

What is the user's is never beside the app's own code: an update replaces
that, and removing the app deletes it. It is in ``%LOCALAPPDATA%\\<app id>``
(``usual``), or in a folder they chose since (``settings.json`` in the usual
one says which). In it is one folder for each of ``PARTS``, and nothing else
of anybody's is touched here, whatever is beside them.

It is moved while the app starts, when nothing of it is open. On the same
drive that is a new name for each part. To another drive everything is copied
first, and the copy counts only once it is complete: what goes wrong before
that leaves the old folder as it was, and in use.

Nothing here needs a package: it is also used while the app is set up, and
when it is removed.
"""

from __future__ import annotations

import json
import os
import shutil
import time
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

#: What of it is in ``OFFSIDE_<NAME>_DIR``; ``media`` has the videos that came with imported projects.
PARTS = ("incidents", "projects", "videos", "media", "cache")
#: Can be made again, so it goes with the app.
CACHE = "cache"
SETTINGS, RUNNING, LOCK, LOG = "settings.json", "running.json", "app.lock", "log.txt"
OLD_LOG = "log.old.txt"
#: A copy on its way, in the new folder.
UNFINISHED = ".moving"
#: Kept free beside what is moved (bytes).
ROOM = 500_000_000

Progress = Callable[[int, int], None]


class CannotMove(RuntimeError):
    """Why, in words for the user."""


@dataclass(frozen=True)
class Place:
    """A folder the app's things could be in."""

    folder: Path
    #: ``use``: there are some already, from before. ``move``: those here would go there.
    how: Literal["use", "move"]


def size_of(folder: Path) -> int:
    """Bytes of every file in it. One that goes meanwhile counts as nothing."""
    total = 0
    for where, _, names in os.walk(folder):
        for name in names:
            try:
                total += os.stat(os.path.join(where, name)).st_size
            except OSError:
                pass
    return total


def _inside(folder: Path, other: Path) -> bool:
    return folder == other or folder.is_relative_to(other)


class OwnFolder:
    def __init__(self, usual: Path, name: str) -> None:
        """``name``: what the app's folder is called where the user picks another one to put it in."""
        self.usual, self._name = usual, name

    # --- what is written down --------------------------------------------------------

    def _read(self, name: str) -> dict:
        try:
            said = json.loads((self.usual / name).read_text(encoding="utf-8"))
            return said if isinstance(said, dict) else {}
        except (OSError, ValueError):
            return {}

    def _write(self, name: str, said: dict) -> None:
        self.usual.mkdir(parents=True, exist_ok=True)
        temp = self.usual / f"{name}.part"
        temp.write_text(json.dumps(said, indent=2), encoding="utf-8")
        for again in range(40):  # what an antivirus is reading cannot be replaced
            try:
                os.replace(temp, self.usual / name)
                return
            except PermissionError:
                if again == 39:
                    raise
                time.sleep(0.05)

    def _set(self, **changes) -> None:
        said = {**self._read(SETTINGS), **changes}
        self._write(SETTINGS, {k: v for k, v in said.items() if v is not None})

    @property
    def folder(self) -> Path:
        """Where everything is now."""
        said = self._read(SETTINGS).get("folder")
        return Path(said) if isinstance(said, str) and said else self.usual

    @property
    def moving_to(self) -> Path | None:
        said = self._read(SETTINGS).get("moving_to")
        return Path(said) if isinstance(said, str) and said else None

    def is_there(self) -> bool:
        """A folder the user chose can be on a drive that is not connected.
        Taking a new one instead would look as if everything was lost."""
        return self.folder == self.usual or self.folder.is_dir()

    # --- only one at a time ----------------------------------------------------------

    @contextmanager
    def held(self) -> Iterator[bool]:
        """Whether this is the only copy of the app that runs here; it stays
        so for as long as this lasts. Nothing is left of it however it ends."""
        self.usual.mkdir(parents=True, exist_ok=True)
        with (self.usual / LOCK).open("a+b") as file:
            try:
                if os.name == "nt":
                    import msvcrt

                    file.seek(0)
                    msvcrt.locking(file.fileno(), msvcrt.LK_NBLCK, 1)
                else:
                    import fcntl

                    fcntl.flock(file, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except OSError:
                yield False
                return
            try:
                yield True
            finally:
                (self.usual / RUNNING).unlink(missing_ok=True)

    def note_running(self, port: int) -> None:
        self._write(RUNNING, {"port": port, "pid": os.getpid()})

    def running(self) -> tuple[int, int] | None:
        """The port and the process of the copy that runs, as it wrote them down."""
        said = self._read(RUNNING)
        port, pid = said.get("port"), said.get("pid")
        return (port, pid) if isinstance(port, int) and isinstance(pid, int) else None

    # --- another folder --------------------------------------------------------------

    def place_in(self, picked: Path, app: Path | None = None) -> Place:
        """What choosing this folder means. ``app``: where the program is."""
        try:
            picked = picked.resolve(strict=True)
        except OSError:
            raise CannotMove("That folder cannot be opened.") from None
        has_some = (picked / "projects" / "projects.db").is_file()
        to = picked if has_some or picked.name.lower() == self._name.lower() else picked / self._name
        if self.folder.resolve() in (to, picked):
            raise CannotMove("Your projects are in that folder already.")
        if app is not None and _inside(to, app.resolve()):
            raise CannotMove("The app itself is in that folder, and an update replaces what is there. Choose another one.")
        if any(_inside(to, (self.folder / part).resolve()) for part in PARTS):
            raise CannotMove("That folder is inside the one your projects are in. Choose another one.")
        if (to / "projects" / "projects.db").is_file():
            return Place(to, "use")
        if any((to / part).exists() for part in PARTS):
            raise CannotMove(f"There are other files in {to} with the names the app uses. Choose another folder.")
        try:  # not every folder can be written in; nothing stays there until it is used
            trial = picked / f".{os.getpid()}.part"
            trial.write_bytes(b"")
            trial.unlink()
        except OSError:
            raise CannotMove("Nothing can be saved in that folder. Choose another one.") from None
        if not self._same_drive(picked) and (needs := size_of_parts(self.folder) + ROOM) > (free := shutil.disk_usage(picked).free):
            raise CannotMove(f"There is not enough room: it takes {needs / 1e9:.1f} GB, and {free / 1e9:.1f} GB are free there.")
        return Place(to, "move")

    def go_to(self, place: Place) -> None:
        """Have the app be there when it starts next."""
        if place.how == "use":
            self._set(folder=str(place.folder), moving_to=None)
        else:
            self._set(moving_to=str(place.folder))

    def back_to_usual(self) -> None:
        """Leave a folder that is not there any more, and start afresh."""
        self._set(folder=None, moving_to=None)

    def _same_drive(self, to: Path) -> bool:
        try:
            return os.stat(self.folder).st_dev == os.stat(to).st_dev
        except OSError:
            return False

    def move(self, progress: Progress = lambda done, total: None) -> None:
        """What ``go_to`` asked for. Also goes on with one that was cut off."""
        self._clear_away()
        to, source = self.moving_to, self.folder
        if to is None:
            return
        try:
            to.mkdir(parents=True, exist_ok=True)
            if self._same_drive(to):
                self._rename(source, to)
                self._set(folder=str(to), moving_to=None)
                return
            self._copy(source, to, progress)
        except OSError as exc:
            shutil.rmtree(to / UNFINISHED, ignore_errors=True)
            self._set(moving_to=None)
            raise CannotMove(f"Your projects were not moved: {exc.strerror or exc}. They are where they were.") from exc
        # From here on the new ones count. What is left of the old goes now, or at the next start.
        self._set(folder=str(to), moving_to=None, left_behind=str(source))
        self._clear_away()

    def _rename(self, source: Path, to: Path) -> None:
        """All of them, or none. Cut off in between, some are there already, and the others follow."""
        try:
            for part in PARTS:
                if (source / part).exists() and not (to / part).exists():
                    os.rename(source / part, to / part)
        except OSError:
            for part in PARTS:  # there was none of these before (place_in)
                if (to / part).exists() and not (source / part).exists():
                    os.rename(to / part, source / part)
            raise

    def _copy(self, source: Path, to: Path, progress: Progress) -> None:
        unfinished = to / UNFINISHED
        if unfinished.exists():
            shutil.rmtree(unfinished)
        unfinished.mkdir()
        total, done = size_of_parts(source), 0
        progress(0, total)

        def copied(name: str, target: str) -> str:
            nonlocal done
            shutil.copy2(name, target)
            size = os.stat(target).st_size
            if size != os.stat(name).st_size:
                raise OSError(f"{name} was not copied whole")
            done += size
            progress(min(done, total), total)
            return target

        there = [part for part in PARTS if (source / part).is_dir()]
        for part in there:
            shutil.copytree(source / part, unfinished / part, copy_function=copied)
        for part in there:
            if (to / part).exists():  # from a copy that was cut off here: this one is the newer
                shutil.rmtree(to / part)
            os.rename(unfinished / part, to / part)
        unfinished.rmdir()

    def _clear_away(self) -> None:
        """Delete the old copies, once the new ones are in use."""
        said = self._read(SETTINGS).get("left_behind")
        if not isinstance(said, str) or not said or Path(said) == self.folder:
            return
        for part in PARTS:
            shutil.rmtree(Path(said) / part, ignore_errors=True)
        if not any((Path(said) / part).exists() for part in PARTS):
            self._set(left_behind=None)

    # --- removing the app ------------------------------------------------------------

    def forget(self, projects: bool) -> None:
        """Delete the cache, and with ``projects`` everything the user made
        here. Only what the app itself put there: a folder they chose can have
        other things in it."""
        folder = self.folder
        for part in PARTS if projects else (CACHE,):
            shutil.rmtree(folder / part, ignore_errors=True)
        for name in (RUNNING, LOG, OLD_LOG, LOCK, *((SETTINGS,) if projects else ())):
            try:
                (self.usual / name).unlink(missing_ok=True)
            except OSError:
                pass
        for empty in {folder, self.usual}:
            try:
                empty.rmdir()  # only when there is nothing in it
            except OSError:
                pass


def size_of_parts(folder: Path) -> int:
    return sum(size_of(folder / part) for part in PARTS)

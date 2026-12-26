"""Results of slow work, kept on disk so that the same work is never done twice.

An entry's key is a hash of **everything the result was made from**: the
picture's pixels, the boxes, the settings, which weights, and the source code
that does it. So nothing has to be told what became out of date. A changed
input gives another key, and only the work that rests on it is done again; an
input changed back gives the old key, and the old result is there. Moving the
offside line or a player's team changes no input of a model, so no model runs.

What this is not: the project. What a project is made of is saved with its
incident (``incident_store``) and in the project database (``database``).
Everything here can be made again, so the file can be deleted at any time, and
a cache that cannot be read or written only makes things slower: no error of
its own ever reaches the work.

It is one SQLite file rather than a file per entry: an incident has over a
thousand small ones (each frame's people, their keypoints, the ball). The
entries used longest ago go when it is over its limit (``OFFSIDE_CACHE_GB``,
``0`` turns the cache off).
"""

from __future__ import annotations

import dataclasses
import hashlib
import io
import json
import logging
import os
import sqlite3
import struct
import threading
import time
import weakref
from collections.abc import Callable, Mapping
from functools import lru_cache
from pathlib import Path
from typing import Any, TypeVar

import numpy as np
from pydantic import BaseModel

REPO_ROOT = Path(__file__).resolve().parents[2]
CACHE_LIMIT_ENV = "OFFSIDE_CACHE_GB"
DEFAULT_LIMIT_GB = 5.0
CACHE_NAME = "cache.db"
#: Part of every key: another way of hashing or packing starts afresh.
FORMAT = 1
#: When an entry was last used is noted at most this often (s): a hit is then
#: a read alone.
NOTE_USE_S = 3600.0
#: Over the limit, entries go until this share of it is left.
KEEP_SHARE = 0.9

log = logging.getLogger(__name__)
T = TypeVar("T")


# --- keys -----------------------------------------------------------------------------


def _feed(h, value: Any) -> None:
    """``value`` into the hash, with its type, so that ``1``, ``1.0``, ``"1"``
    and ``[1]`` differ. What it does not know is refused: a key that leaves
    something out would give a result made from something else."""
    if value is None or isinstance(value, (bool, int, str, Path)):
        text = str(value).encode("utf-8", "surrogatepass")
        name = "path" if isinstance(value, Path) else type(value).__name__
        h.update(f"{name}:{len(text)}:".encode() + text)
    elif isinstance(value, float):
        h.update(b"float:" + struct.pack("<d", value))
    elif isinstance(value, bytes):
        h.update(f"bytes:{len(value)}:".encode() + value)
    elif isinstance(value, np.ndarray):
        if value.dtype.hasobject:
            raise TypeError("An array of objects cannot be part of a cache key.")
        h.update(f"array:{value.dtype.str}:{value.shape}:".encode())
        h.update(np.ascontiguousarray(value).data if value.size else b"")
    elif isinstance(value, np.generic):
        _feed(h, value.item())
    elif isinstance(value, BaseModel):
        h.update(f"model:{type(value).__name__}:".encode())
        _feed(h, value.model_dump(mode="json"))
    elif dataclasses.is_dataclass(value) and not isinstance(value, type):
        h.update(f"dataclass:{type(value).__name__}:".encode())
        for f in dataclasses.fields(value):
            _feed(h, f.name)
            _feed(h, getattr(value, f.name))
    elif isinstance(value, Mapping):
        h.update(f"map:{len(value)}:".encode())
        for key in sorted(value, key=lambda k: (type(k).__name__, k)):
            _feed(h, key)
            _feed(h, value[key])
    elif isinstance(value, (list, tuple)):
        h.update(f"list:{len(value)}:".encode())
        for item in value:
            _feed(h, item)
    elif isinstance(value, (set, frozenset)):
        h.update(f"set:{len(value)}:".encode())
        for item in sorted(value, key=lambda k: (type(k).__name__, k)):
            _feed(h, item)
    else:
        raise TypeError(f"{type(value).__name__} cannot be part of a cache key.")


def digest(*parts: Any) -> str:
    """The key of everything given."""
    h = hashlib.sha256(f"offside-cache-{FORMAT};".encode())
    _feed(h, parts)
    return h.hexdigest()


#: Hashes of pictures still in memory: several models look at the same one.
_PIXELS: dict[int, tuple[weakref.ref, str]] = {}
_PIXELS_LOCK = threading.Lock()


def pixels(image: np.ndarray) -> str:
    """The hash of a picture. A picture that cannot change (as the frame
    reader's cannot) is hashed once."""
    fixed = not image.flags.writeable and image.base is None
    if fixed:
        with _PIXELS_LOCK:
            known = _PIXELS.get(id(image))
        if known is not None and known[0]() is image:
            return known[1]
    key = digest(image)
    if fixed:
        with _PIXELS_LOCK:
            if len(_PIXELS) > 256:
                for old in [i for i, (ref, _) in _PIXELS.items() if ref() is None]:
                    del _PIXELS[old]
            _PIXELS[id(image)] = (weakref.ref(image), key)
    return key


@lru_cache(maxsize=256)
def source_version(*paths: str) -> str:
    """The hash of source files (repository paths; a folder: every ``.py`` in
    it), so that a result made by other code is not taken for this code's."""
    h = hashlib.sha256()
    for name in paths:
        path = REPO_ROOT / name
        files = sorted(path.rglob("*.py")) if path.is_dir() else [path]
        if not files:
            raise FileNotFoundError(f"No source files at {path}.")
        for file in files:
            text = file.read_bytes().replace(b"\r", b"")  # the same file checked out on another system
            h.update(file.relative_to(REPO_ROOT).as_posix().encode() + b"\0" + text + b"\0")
    return h.hexdigest()


def file_version(path: str | Path) -> tuple[str, int, int] | None:
    """Which file this is, without reading it (weights are hundreds of
    megabytes): its name, size and time. ``None``: there is none."""
    try:
        stat = Path(path).stat()
    except OSError:
        return None
    return Path(path).name, stat.st_size, stat.st_mtime_ns


# --- entries --------------------------------------------------------------------------


def pack(meta: Any = None, arrays: Mapping[str, np.ndarray] | None = None) -> bytes:
    """``meta`` (anything JSON holds) and arrays as bytes, exactly: every array
    comes back with its type and values. 64-bit numbers that 32 bits hold
    without loss, as what a network gave does, are stored in 32."""
    narrowed = []
    stored = {}
    for name, array in (arrays or {}).items():
        array = np.asarray(array)
        if array.dtype == np.float64:
            with np.errstate(over="ignore"):
                small = array.astype(np.float32)
            if np.array_equal(small.astype(np.float64), array, equal_nan=True):
                array = small
                narrowed.append(name)
        stored[f"a.{name}"] = array
    head = json.dumps({"meta": meta, "narrowed": narrowed}, separators=(",", ":"), default=_plain).encode("utf-8")
    out = io.BytesIO()
    np.savez(out, head=np.frombuffer(head, np.uint8), **stored)
    return out.getvalue()


def _plain(value: Any) -> Any:
    """A NumPy number among JSON's own."""
    if isinstance(value, np.generic):
        return value.item()
    raise TypeError(f"{type(value).__name__} cannot be kept.")


def unpack(data: bytes) -> tuple[Any, dict[str, np.ndarray]]:
    with np.load(io.BytesIO(data), allow_pickle=False) as archive:
        head = json.loads(archive["head"].tobytes().decode("utf-8"))
        arrays = {name[2:]: archive[name] for name in archive.files if name.startswith("a.")}
    for name in head["narrowed"]:
        arrays[name] = arrays[name].astype(np.float64)
    return head["meta"], arrays


@dataclasses.dataclass
class _Count:
    hits: int = 0
    misses: int = 0


class StageUse(BaseModel):
    """What one stage keeps, and how it did since the backend started."""

    stage: str
    entries: int
    size_bytes: int
    hits: int
    misses: int


class StageCache:
    def __init__(self, root: Path, limit_bytes: int | None = None) -> None:
        """``limit_bytes``: ``None`` reads ``OFFSIDE_CACHE_GB``; 0: keep
        nothing. The file is made on the first use, not here."""
        self.path = root / CACHE_NAME
        self.limit_bytes = _limit_from_environment() if limit_bytes is None else limit_bytes
        self._db: sqlite3.Connection | None = None
        self._lock = threading.RLock()
        self._broken = False
        self._counts: dict[str, _Count] = {}
        self._size = 0

    @property
    def on(self) -> bool:
        return self.limit_bytes > 0 and not self._broken

    def close(self) -> None:
        with self._lock:
            if self._db is not None:
                self._db.close()
                self._db = None

    # --- the file ---------------------------------------------------------------------

    def _open(self) -> sqlite3.Connection:
        if self._db is None:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            try:
                self._db = self._connect()
            except sqlite3.DatabaseError as exc:
                if isinstance(exc, sqlite3.OperationalError):  # in use, no room: not the file's fault
                    raise
                log.warning("The cache file was damaged and is started afresh: %s", exc)
                for suffix in ("", "-wal", "-shm"):
                    Path(f"{self.path}{suffix}").unlink(missing_ok=True)
                self._db = self._connect()
        return self._db

    def _connect(self) -> sqlite3.Connection:
        db = sqlite3.connect(self.path, timeout=10, isolation_level=None, check_same_thread=False)
        try:
            db.execute("PRAGMA auto_vacuum = INCREMENTAL")  # before the first table: what goes gives its room back
            db.execute("PRAGMA journal_mode = WAL")
            db.execute("PRAGMA synchronous = OFF")  # a cache may lose its last entries with the power
            db.execute("CREATE TABLE IF NOT EXISTS entries (stage TEXT NOT NULL, key TEXT NOT NULL, "
                       "made_at REAL NOT NULL, used_at REAL NOT NULL, size INTEGER NOT NULL, data BLOB NOT NULL, "
                       "PRIMARY KEY (stage, key))")
            db.execute("CREATE INDEX IF NOT EXISTS by_use ON entries (used_at, size)")
            self._size = db.execute("SELECT COALESCE(SUM(size), 0) FROM entries").fetchone()[0]
        except BaseException:
            db.close()
            raise
        return db

    def _give_up(self, exc: Exception) -> None:
        """An error of the cache itself: go on without it."""
        if isinstance(exc, sqlite3.OperationalError) and "locked" in str(exc):
            return  # another backend is writing: this once
        log.warning("The cache is not used until the backend restarts: %s", exc)
        self._broken = True
        try:
            self.close()
        except sqlite3.Error:
            self._db = None

    # --- use --------------------------------------------------------------------------

    def get(self, stage: str, key: str) -> bytes | None:
        if not self.on:
            return None
        with self._lock:
            count = self._counts.setdefault(stage, _Count())
            try:
                db = self._open()
                row = db.execute("SELECT data, used_at FROM entries WHERE stage = ? AND key = ?", (stage, key)).fetchone()
                if row is not None and time.time() - row[1] > NOTE_USE_S:
                    db.execute("UPDATE entries SET used_at = ? WHERE stage = ? AND key = ?", (time.time(), stage, key))
            except (sqlite3.Error, OSError) as exc:
                self._give_up(exc)
                row = None
            if row is None:
                count.misses += 1
                return None
            count.hits += 1
            return row[0]

    def put(self, stage: str, key: str, data: bytes) -> None:
        if not self.on or len(data) > self.limit_bytes:
            return
        now = time.time()
        with self._lock:
            try:
                db = self._open()
                old = db.execute("SELECT size FROM entries WHERE stage = ? AND key = ?", (stage, key)).fetchone()
                db.execute("INSERT OR REPLACE INTO entries VALUES (?, ?, ?, ?, ?, ?)",
                           (stage, key, now, now, len(data), data))
                self._size += len(data) - (old[0] if old else 0)
                if self._size > self.limit_bytes:
                    self._make_room(db)
            except (sqlite3.Error, OSError) as exc:
                self._give_up(exc)

    def _make_room(self, db: sqlite3.Connection) -> None:
        """Drop what was used longest ago."""
        # Another backend may have added or dropped some.
        self._size = db.execute("SELECT COALESCE(SUM(size), 0) FROM entries").fetchone()[0]
        over = self._size - KEEP_SHARE * self.limit_bytes
        gone, freed = [], 0
        for rowid, size in db.execute("SELECT rowid, size FROM entries ORDER BY used_at"):
            if freed >= over:
                break
            gone.append((rowid,))
            freed += size
        db.execute("BEGIN")
        db.executemany("DELETE FROM entries WHERE rowid = ?", gone)
        db.execute("COMMIT")
        self._shrink(db)
        self._size -= freed

    @staticmethod
    def _shrink(db: sqlite3.Connection) -> None:
        """Give the room of what went back to the disk (as a script:
        ``execute`` stops after the first page)."""
        db.executescript("PRAGMA incremental_vacuum")

    def through(self, stage: str, key: str | None, make: Callable[[], T], encode: Callable[[T], bytes],
                decode: Callable[[bytes], T]) -> T:
        """The entry, else what ``make`` gives, kept for next time. Without a
        ``key`` it is made every time."""
        if key is None or not self.on:
            return make()
        found = self.read(stage, key, decode)
        if found is not None:
            return found
        value = make()
        self.write(stage, key, value, encode)
        return value

    def read(self, stage: str, key: str, decode: Callable[[bytes], T]) -> T | None:
        """The entry, or ``None``."""
        data = self.get(stage, key)
        if data is None:
            return None
        try:
            return decode(data)
        except Exception as exc:  # noqa: BLE001 - whatever is wrong with it, it can be made again
            log.warning("A cached %s could not be read and is made again: %s", stage, exc)
            return None

    def write(self, stage: str, key: str, value: T, encode: Callable[[T], bytes]) -> None:
        if not self.on:
            return
        try:
            data = encode(value)
        except Exception as exc:  # noqa: BLE001 - the value itself is fine
            log.warning("A %s could not be kept: %s", stage, exc)
            return
        self.put(stage, key, data)

    # --- looking after it -------------------------------------------------------------

    def use(self) -> list[StageUse]:
        """What is kept, by stage."""
        rows: dict[str, tuple[int, int]] = {}
        with self._lock:
            if self.on and (self._db is not None or self.path.is_file()):
                try:
                    rows = {s: (n, size) for s, n, size in self._open().execute(
                        "SELECT stage, COUNT(*), SUM(size) FROM entries GROUP BY stage")}
                except (sqlite3.Error, OSError) as exc:
                    self._give_up(exc)
            counts = {s: _Count(c.hits, c.misses) for s, c in self._counts.items()}
        return [StageUse(stage=s, entries=rows.get(s, (0, 0))[0], size_bytes=rows.get(s, (0, 0))[1],
                         hits=counts.get(s, _Count()).hits, misses=counts.get(s, _Count()).misses)
                for s in sorted({*rows, *counts})]

    def clear(self, stage: str | None = None) -> int:
        """Forget everything, or one stage; the bytes that were kept."""
        with self._lock:
            if not self.on or (self._db is None and not self.path.is_file()):
                return 0
            where, args = ("", ()) if stage is None else (" WHERE stage = ?", (stage,))
            try:
                db = self._open()
                size = db.execute(f"SELECT COALESCE(SUM(size), 0) FROM entries{where}", args).fetchone()[0]
                db.execute(f"DELETE FROM entries{where}", args)
                self._shrink(db)
            except (sqlite3.Error, OSError) as exc:
                self._give_up(exc)
                return 0
            self._size -= size
            return size


#: Keeps nothing: what a service uses when it is given no cache.
NO_CACHE = StageCache(Path("."), limit_bytes=0)


def _limit_from_environment() -> int:
    raw = os.environ.get(CACHE_LIMIT_ENV, "").strip()
    try:
        gigabytes = float(raw) if raw else DEFAULT_LIMIT_GB
    except ValueError:
        log.warning("%s is not a number (%r): %g is used.", CACHE_LIMIT_ENV, raw, DEFAULT_LIMIT_GB)
        gigabytes = DEFAULT_LIMIT_GB
    return max(0, int(gigabytes * 2**30))

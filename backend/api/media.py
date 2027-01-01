"""Which local files the backend may read, and how a video source is resolved.

The backend only reads videos inside its allowed media folders. Without this
check, any program able to reach the local API could make it read any file
on the machine. By default the only allowed folder is the repository's
``data/`` folder. Set ``OFFSIDE_MEDIA_ROOTS`` to a list of folders separated
by the OS path separator (``;`` on Windows, ``:`` elsewhere) to change it.

Every way of adding a video (a local path, or an upload, which
:func:`store_upload` saves in one of those folders) must end in
:func:`resolve_local_path`, so all inputs get the same checks.
"""

from __future__ import annotations

import os
import re
import shutil
import uuid
from collections.abc import Callable
from pathlib import Path
from typing import BinaryIO

from backend.vision.video import fingerprint_file

from .files import move_into_place

REPO_ROOT = Path(__file__).resolve().parents[2]
MEDIA_ROOTS_ENV = "OFFSIDE_MEDIA_ROOTS"


class MediaAccessError(PermissionError):
    """The path is outside every allowed media folder."""


class MediaPathError(ValueError):
    """The path is not usable (relative, missing, or not a file)."""


def default_media_roots() -> list[Path]:
    raw = os.environ.get(MEDIA_ROOTS_ENV, "")
    roots = [Path(p.strip()) for p in raw.split(os.pathsep) if p.strip()]
    if not roots:
        roots = [REPO_ROOT / "data"]
    return [root.expanduser().resolve() for root in roots]


#: What a video file is called.
VIDEO_SUFFIXES = frozenset({".mkv", ".mp4", ".mov", ".m4v", ".avi", ".webm", ".ts", ".mts"})


def list_video_files(roots: list[Path], limit: int = 500) -> list[Path]:
    """The video files inside the allowed folders, by path, at most ``limit``.
    Hidden folders are left out, and links to folders are not followed. One of
    ``roots`` can also be a single video (``chosen_videos``)."""
    found: list[Path] = []
    for root in roots:
        if root.is_file():
            found.append(root)
            if len(found) >= limit:
                return found
            continue
        for folder, folders, names in os.walk(root):
            folders[:] = sorted(f for f in folders if not f.startswith("."))
            for name in sorted(names):
                if os.path.splitext(name)[1].lower() in VIDEO_SUFFIXES:
                    found.append(Path(folder, name))
                    if len(found) >= limit:
                        return found
    return found


def find_video(roots: list[Path], video_id: str, last_seen: str | None = None,
               size_bytes: int | None = None) -> Path | None:
    """The video with this content, wherever it is in the allowed folders
    and whatever it is called now. It is looked for where it was
    ``last_seen`` first, then among the files of that name, then among all.
    With its size, only files of that size are read."""
    def is_it(path: Path) -> bool:
        try:
            if size_bytes is not None and path.stat().st_size != size_bytes:
                return False
            return fingerprint_file(path).video_id == video_id
        except OSError:
            return False

    name = (last_seen or "").replace("\\", "/").rsplit("/", 1)[-1].lower()
    if last_seen:
        try:
            path = resolve_local_path(last_seen, roots)
            if is_it(path):
                return path
        except (MediaAccessError, MediaPathError):
            pass
    files = sorted(list_video_files(roots, limit=20_000), key=lambda p: p.name.lower() != name)
    found = next((path for path in files if is_it(path)), None)
    if found is None:
        return None
    try:
        return resolve_local_path(str(found), roots)
    except (MediaAccessError, MediaPathError):  # a link to somewhere else
        return None


def store_upload(source: BinaryIO, name: str, folder: Path, check: Callable[[Path], None] = lambda _: None) -> Path:
    """Save an uploaded video in ``folder`` under its own name and return its
    path. ``check`` sees the saved file before it is kept and may raise. The
    same video uploaded again is not kept twice."""
    base = name.replace("\\", "/").rsplit("/", 1)[-1]
    stem, suffix = os.path.splitext(base)
    if suffix.lower() not in VIDEO_SUFFIXES:
        raise MediaPathError(f"{base or 'The upload'} is not a video file ({', '.join(sorted(VIDEO_SUFFIXES))}).")
    # Letters and digits of any language, and what is safe in a file name.
    stem = re.sub(r"[^\w ()\[\].-]+", "_", stem).strip(" .")[:120] or "video"
    folder.mkdir(parents=True, exist_ok=True)
    temp = folder / f".{uuid.uuid4().hex}.part"
    try:
        with temp.open("xb") as out:
            shutil.copyfileobj(source, out, 1 << 20)
        check(temp)
        target, n = folder / f"{stem}{suffix}", 2
        while target.exists():
            if fingerprint_file(target) == fingerprint_file(temp):
                return target
            target, n = folder / f"{stem} ({n}){suffix}", n + 1
        move_into_place(temp, target)
        return target
    finally:
        temp.unlink(missing_ok=True)


def resolve_local_path(path: str, roots: list[Path]) -> Path:
    """Return the real, absolute path of a video inside an allowed folder, or
    of one that is allowed itself.

    ``resolve()`` follows symbolic links before the check, so a link inside
    an allowed folder that points outside it is rejected.
    """
    candidate = Path(path.strip().strip('"')).expanduser()
    if not candidate.is_absolute():
        raise MediaPathError("Use an absolute path to the video file.")
    try:
        resolved = candidate.resolve(strict=True)
    except FileNotFoundError:
        raise MediaPathError(f"File not found: {candidate}") from None
    except OSError as exc:
        raise MediaPathError(f"Cannot read {candidate}: {exc.strerror or exc}") from None
    if not any(resolved.is_relative_to(root) for root in roots):
        allowed = ", ".join(str(root) for root in roots if not root.is_file())
        raise MediaAccessError(
            f"{resolved} is outside the allowed media folders ({allowed}). "
            f"Move the file into one of them or set {MEDIA_ROOTS_ENV}."
        )
    if not resolved.is_file():
        raise MediaPathError(f"Not a file: {resolved}")
    return resolved

"""Which local files the backend may read, and how a video source is resolved.

The backend only reads videos inside its allowed media folders. Without this
check, any program able to reach the local API could make it read any file
on the machine. By default the only allowed folder is the repository's
``data/`` folder. Set ``OFFSIDE_MEDIA_ROOTS`` to a list of folders separated
by the OS path separator (``;`` on Windows, ``:`` elsewhere) to change it.

Every way of adding a video (a local path today; a browser upload later)
must end in :func:`resolve_local_path`, so all inputs get the same checks.
"""

from __future__ import annotations

import os
from pathlib import Path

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


def resolve_local_path(path: str, roots: list[Path]) -> Path:
    """Return the real, absolute path of a video inside an allowed folder.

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
        allowed = ", ".join(str(root) for root in roots)
        raise MediaAccessError(
            f"{resolved} is outside the allowed media folders ({allowed}). "
            f"Move the file into one of them or set {MEDIA_ROOTS_ENV}."
        )
    if not resolved.is_file():
        raise MediaPathError(f"Not a file: {resolved}")
    return resolved

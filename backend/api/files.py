"""Moving finished files into place on Windows."""

from __future__ import annotations

import os
import time
from pathlib import Path


def move_into_place(source: Path, target: Path, patience_s: float = 3.0) -> None:
    """``os.replace``, tried again for a moment while access is denied: an
    antivirus or the search indexer often opens what has just been written,
    and Windows does not move what is open."""
    deadline = time.monotonic() + patience_s
    while True:
        try:
            os.replace(source, target)
            return
        except PermissionError:
            if time.monotonic() >= deadline:
                raise
            time.sleep(0.05)

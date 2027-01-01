"""The videos the user chose themselves, in Windows' own dialog.

The backend reads videos in its media folders only (``media``). One that the
user picked in the dialog may be read as well, wherever it is: nobody but them
can have done that. It is written down in the project database, so that an
incident finds its video again after a restart.

So what may be read (``readable``) is a list of folders and of single files.
"""

from __future__ import annotations

from pathlib import Path

from .database import ProjectDatabase
from .incident_store import now_utc


class ChosenVideos:
    def __init__(self, database: ProjectDatabase) -> None:
        self.database = database

    def add(self, path: Path) -> None:
        with self.database.changing() as db:
            db.execute("INSERT OR REPLACE INTO chosen_videos (path, chosen_at) VALUES (?, ?)",
                       (str(path), now_utc().isoformat()))

    def paths(self) -> list[Path]:
        """The last one chosen first, also those that are gone now: their
        drive can be connected again."""
        return [Path(row["path"]) for row in self.database.rows("SELECT path FROM chosen_videos ORDER BY chosen_at DESC")]


def readable(state) -> list[Path]:
    """Every folder videos may be read from, the app's own first, and every
    file that may be read beside them."""
    return [*state.media_roots, *state.chosen_videos.paths()]

"""What opening a video found, kept in the project database.

Telling the time of every frame means decoding all of them: minutes for half a
match. The answer only depends on the file and on the code that reads it, so
it is kept, and a video opened before is ready at once. A file with other
content is another video (``video.fingerprint``); one with the same sampled
content but another size or time is read again.
"""

from __future__ import annotations

import json
import logging
import sqlite3
import zlib
from pathlib import Path

import av
import numpy as np

from backend.vision.video import VideoProbe

from .database import ProjectDatabase
from .incident_store import now_utc
from .stage_cache import source_version

#: Stands for a frame without a timestamp.
_NO_PTS = np.iinfo(np.int64).min

log = logging.getLogger(__name__)


def reader_version() -> str:
    """The decoder and the code that measures with it."""
    source = source_version("backend/vision/video/probe.py", "backend/vision/video/timing.py",
                            "backend/vision/video/models.py")
    return f"pyav {av.__version__}, {source[:16]}"


class VideoIndex:
    def __init__(self, database: ProjectDatabase) -> None:
        self.database = database

    def get(self, video_id: str, path: Path) -> VideoProbe | None:
        """What was found in this very file, or ``None``. It never raises:
        the video can always be read again."""
        try:
            stat = path.stat()
            rows = self.database.rows(
                "SELECT probe, pts FROM videos WHERE video_id = ? AND size_bytes = ? AND modified_ns = ? AND reader = ?",
                (video_id, stat.st_size, stat.st_mtime_ns, reader_version()))
            if not rows:
                return None
            probe = json.loads(rows[0]["probe"])
            pts = np.frombuffer(zlib.decompress(rows[0]["pts"]), np.int64).tolist()
            probe["frame_timing"]["pts"] = [None if p == _NO_PTS else p for p in pts]
            probe["source"]["path"] = str(path.resolve())  # it may have been moved
            return VideoProbe.model_validate(probe)
        except (sqlite3.Error, OSError, ValueError, KeyError, zlib.error) as exc:
            log.warning("What was found in %s before could not be read: %s", path.name, exc)
            return None

    def save(self, video_id: str, path: Path, modified_ns: int, probe: VideoProbe) -> None:
        """``modified_ns``: the file's time from before it was read."""
        data = probe.model_dump(mode="json")
        pts = np.array([_NO_PTS if p is None else p for p in data["frame_timing"].pop("pts")], np.int64)
        try:
            with self.database.changing() as db:
                db.execute("INSERT OR REPLACE INTO videos (video_id, file_name, size_bytes, modified_ns, reader, "
                           "probed_at, probe, pts) VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
                           (video_id, path.name, probe.source.size_bytes, modified_ns, reader_version(),
                            now_utc().isoformat(), json.dumps(data), zlib.compress(pts.tobytes())))
        except (sqlite3.Error, OSError) as exc:  # the video is open all the same
            log.warning("What was found in %s could not be kept: %s", path.name, exc)

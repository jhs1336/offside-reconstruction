"""In-memory registry of videos opened in this backend process.

Registering a video returns immediately; probing (which decodes every frame
to measure its PTS) runs on a worker thread, because it can take minutes for
a full match half. Nothing is persisted: the registry is empty after a
restart. Project storage comes in a later phase.
"""

from __future__ import annotations

import threading
import uuid
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal

from backend.vision.video import (
    FrameCache,
    FrameReader,
    VideoProbe,
    VideoProbeError,
    probe_video,
)

VideoStatus = Literal["probing", "ready", "failed"]
SourceKind = Literal["local_path"]


@dataclass
class VideoEntry:
    id: str
    path: Path
    source_kind: SourceKind
    status: VideoStatus = "probing"
    error: str | None = None
    probe: VideoProbe | None = None
    reader: FrameReader | None = field(default=None, repr=False)


class VideoNotFoundError(KeyError):
    pass


class VideoNotReadyError(RuntimeError):
    pass


class VideoRegistry:
    def __init__(self, cache: FrameCache | None = None, max_workers: int = 2) -> None:
        self.cache = cache if cache is not None else FrameCache()
        self._entries: dict[str, VideoEntry] = {}
        self._lock = threading.Lock()
        self._executor = ThreadPoolExecutor(max_workers=max_workers, thread_name_prefix="probe")

    def register(self, path: Path, source_kind: SourceKind) -> VideoEntry:
        """Add a video and start probing it. Re-registering the same file
        returns the existing entry unless its probe failed."""
        with self._lock:
            for entry in self._entries.values():
                if entry.path == path and entry.status != "failed":
                    return entry
            entry = VideoEntry(id=uuid.uuid4().hex, path=path, source_kind=source_kind)
            self._entries[entry.id] = entry
        self._executor.submit(self._probe, entry)
        return entry

    def get(self, video_id: str) -> VideoEntry:
        with self._lock:
            entry = self._entries.get(video_id)
        if entry is None:
            raise VideoNotFoundError(video_id)
        return entry

    def ready(self, video_id: str) -> VideoEntry:
        entry = self.get(video_id)
        if entry.status != "ready" or entry.reader is None:
            raise VideoNotReadyError(f"Video {video_id} is {entry.status}.")
        return entry

    def close(self) -> None:
        self._executor.shutdown(wait=False, cancel_futures=True)
        with self._lock:
            entries = list(self._entries.values())
        for entry in entries:
            if entry.reader is not None:
                entry.reader.close()

    def _probe(self, entry: VideoEntry) -> None:
        try:
            probe = probe_video(entry.path)
            reader = FrameReader(probe, cache=self.cache, cache_key=entry.id)
        except VideoProbeError as exc:
            entry.error = str(exc)
            entry.status = "failed"
            return
        except Exception as exc:  # report, never leave an entry stuck "probing"
            entry.error = f"Unexpected error while probing: {exc}"
            entry.status = "failed"
            return
        entry.probe = probe
        entry.reader = reader
        entry.status = "ready"  # set last, after probe and reader exist

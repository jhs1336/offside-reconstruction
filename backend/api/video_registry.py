"""In-memory registry of videos opened in this backend process.

Registering a video returns immediately; probing (which decodes every frame
to measure its PTS) runs on a worker thread, because it can take minutes for
a full match half. What it found is kept (``video_index``), so a video that
was opened before is ready at once. The registry itself is empty after a
restart, but video IDs come from the file's content (see ``fingerprint.py``),
so the same file gets the same ID every time and stored incidents can refer
to it.
"""

from __future__ import annotations

import threading
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal

from backend.vision.video import (
    FrameCache,
    FrameReader,
    VideoFingerprint,
    VideoProbe,
    VideoProbeError,
    fingerprint_file,
    probe_video,
)

from .video_index import VideoIndex

VideoStatus = Literal["probing", "ready", "failed"]
SourceKind = Literal["local_path"]


@dataclass
class VideoEntry:
    id: str
    path: Path
    source_kind: SourceKind
    fingerprint: VideoFingerprint
    status: VideoStatus = "probing"
    error: str | None = None
    probe: VideoProbe | None = None
    reader: FrameReader | None = field(default=None, repr=False)


class VideoNotFoundError(KeyError):
    pass


class VideoNotReadyError(RuntimeError):
    pass


class VideoRegistry:
    def __init__(self, cache: FrameCache | None = None, max_workers: int = 2, known: VideoIndex | None = None) -> None:
        """``known``: what was found in videos opened before; ``None``: every
        video is probed."""
        self._known = known
        self.cache = cache if cache is not None else FrameCache()
        self._entries: dict[str, VideoEntry] = {}
        self._lock = threading.Lock()
        self._executor = ThreadPoolExecutor(max_workers=max_workers, thread_name_prefix="probe")

    def register(self, path: Path, source_kind: SourceKind) -> VideoEntry:
        """Add a video and start probing it.

        Registering a file whose content is already registered returns the
        existing entry, unless its probe failed. Raises OSError if the file
        cannot be read.
        """
        fingerprint = fingerprint_file(path)
        video_id = fingerprint.video_id
        with self._lock:
            existing = self._entries.get(video_id)
            if existing is not None and existing.status != "failed":
                return existing
            entry = VideoEntry(
                id=video_id, path=path, source_kind=source_kind, fingerprint=fingerprint
            )
            self._entries[video_id] = entry
        if existing is not None:
            self.cache.discard_source(video_id)
        probe = self._known.get(video_id, path) if self._known is not None else None
        if probe is not None:
            self._ready(entry, probe)
        else:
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
            modified_ns = entry.path.stat().st_mtime_ns
            probe = probe_video(entry.path)
            self._ready(entry, probe)
        except VideoProbeError as exc:
            entry.error = str(exc)
            entry.status = "failed"
            return
        except Exception as exc:  # report, never leave an entry stuck "probing"
            entry.error = f"Unexpected error while probing: {exc}"
            entry.status = "failed"
            return
        if self._known is not None:
            self._known.save(entry.id, entry.path, modified_ns, probe)

    def _ready(self, entry: VideoEntry, probe: VideoProbe) -> None:
        entry.reader = FrameReader(probe, cache=self.cache, cache_key=entry.id)
        entry.probe = probe
        entry.status = "ready"  # set last, after probe and reader exist

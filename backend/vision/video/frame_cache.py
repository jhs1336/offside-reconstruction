"""Size-limited, thread-safe cache of decoded frames.

Keys are ``(source_key, pts)`` so one cache can be shared by every open
video. Entries are evicted least-recently-used first once the total size
of the cached images exceeds ``max_bytes``.
"""

from __future__ import annotations

import threading
from collections import OrderedDict
from collections.abc import Hashable

import numpy as np

#: 512 MiB holds roughly 80 decoded 1920x1080 RGB frames.
DEFAULT_MAX_BYTES = 512 * 1024 * 1024

CacheKey = tuple[Hashable, int]


class FrameCache:
    def __init__(self, max_bytes: int = DEFAULT_MAX_BYTES) -> None:
        if max_bytes <= 0:
            raise ValueError("max_bytes must be positive.")
        self.max_bytes = max_bytes
        self._entries: OrderedDict[CacheKey, np.ndarray] = OrderedDict()
        self._nbytes = 0
        self._lock = threading.Lock()
        self.hits = 0
        self.misses = 0

    def __len__(self) -> int:
        with self._lock:
            return len(self._entries)

    def __contains__(self, key: CacheKey) -> bool:
        with self._lock:
            return key in self._entries

    @property
    def nbytes(self) -> int:
        with self._lock:
            return self._nbytes

    def get(self, key: CacheKey) -> np.ndarray | None:
        with self._lock:
            image = self._entries.get(key)
            if image is None:
                self.misses += 1
                return None
            self._entries.move_to_end(key)
            self.hits += 1
            return image

    def put(self, key: CacheKey, image: np.ndarray) -> np.ndarray:
        """Store ``image`` and return the stored, read-only array.

        Images larger than the whole cache are returned without being
        stored. Callers must not rely on an entry staying cached.
        """
        stored = image if not image.flags.writeable else image.copy()
        stored.setflags(write=False)  # cached frames are shared; never mutate
        with self._lock:
            if key in self._entries:
                self._nbytes -= self._entries.pop(key).nbytes
            if stored.nbytes > self.max_bytes:
                return stored
            self._entries[key] = stored
            self._nbytes += stored.nbytes
            while self._nbytes > self.max_bytes:
                _, evicted = self._entries.popitem(last=False)
                self._nbytes -= evicted.nbytes
        return stored

    def discard_source(self, source_key: Hashable) -> None:
        """Drop every cached frame of one video."""
        with self._lock:
            for key in [k for k in self._entries if k[0] == source_key]:
                self._nbytes -= self._entries.pop(key).nbytes

    def clear(self) -> None:
        with self._lock:
            self._entries.clear()
            self._nbytes = 0

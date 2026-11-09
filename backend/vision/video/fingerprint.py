"""Content fingerprint and stable ID for a video file.

The ID comes from the file's size and SHA-256 hashes of its first and last
4 MiB. It stays the same across backend restarts and changes when the file
is replaced, re-encoded or cut. It is a *sampled* fingerprint: an edit
confined to the middle of a file that keeps its size would not change it.
Stored records therefore also keep the file's modification time and a hash
of the decoded frame pixels, which are checked when a record is reopened.
"""

from __future__ import annotations

import hashlib
import os
from pathlib import Path

from pydantic import BaseModel, ConfigDict

FINGERPRINT_METHOD = "sampled-sha256-v1"
SAMPLE_BYTES = 4 * 1024 * 1024


class VideoFingerprint(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    method: str = FINGERPRINT_METHOD
    size_bytes: int
    sample_bytes: int
    head_sha256: str
    tail_sha256: str

    @property
    def video_id(self) -> str:
        key = (
            f"{self.method}:{self.size_bytes}:{self.sample_bytes}:"
            f"{self.head_sha256}:{self.tail_sha256}"
        )
        return "vid_" + hashlib.sha256(key.encode("ascii")).hexdigest()[:32]


def fingerprint_file(path: str | Path, sample_bytes: int = SAMPLE_BYTES) -> VideoFingerprint:
    """Fingerprint a file by reading at most ``2 * sample_bytes`` of it."""
    if sample_bytes <= 0:
        raise ValueError("sample_bytes must be positive.")
    with Path(path).open("rb") as handle:
        size = os.fstat(handle.fileno()).st_size
        head = handle.read(sample_bytes)
        handle.seek(max(size - sample_bytes, 0))
        tail = handle.read(sample_bytes)
    return VideoFingerprint(
        size_bytes=size,
        sample_bytes=sample_bytes,
        head_sha256=hashlib.sha256(head).hexdigest(),
        tail_sha256=hashlib.sha256(tail).hexdigest(),
    )

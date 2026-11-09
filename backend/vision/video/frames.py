"""Decode individual frames by exact presentation timestamp (PTS).

A :class:`FrameReader` serves one video. It finds frames through a
:class:`FrameIndex` built from the probe, so a requested frame is always one
the decoder really produces, at the time its PTS says.

Decoding strategy
-----------------
* Cached frames are returned without decoding.
* If the requested frame is a short way ahead of the frame last decoded,
  decoding simply continues (cheap sequential playback and stepping).
* Otherwise the reader seeks to the keyframe at or before the target and
  decodes forward until it reaches the exact PTS.

Only frames close to the target are cached during a seek. Broadcast video
can have hundreds of frames between keyframes, and caching all of them
would evict frames the user is more likely to revisit.

PyAV containers are not thread-safe, so every decode holds a lock.
"""

from __future__ import annotations

import threading
from collections.abc import Hashable, Iterator
from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path

import av
import numpy as np
from av.error import FFmpegError

from .frame_cache import FrameCache
from .frame_index import FrameIndex, TimeLike
from .models import VideoProbe

#: Continue decoding instead of seeking when the target is this close ahead.
SEQUENTIAL_LOOKAHEAD = 48
#: Frames before the target that are cached while decoding towards it.
CACHE_BEHIND = 8
#: How far before the target a retry seek starts, in seconds.
RETRY_SEEK_MARGIN_S = 10


class FrameDecodeError(RuntimeError):
    """The decoder could not produce the requested frame."""


@dataclass(frozen=True)
class DecodedFrame:
    pts: int
    #: Exact presentation time in seconds (pts * time_base).
    time: Fraction
    #: Position in presentation order, 0 = first frame of the stream.
    position: int
    #: H x W x 3 uint8 RGB in the stored pixel size. Read-only.
    image: np.ndarray

    @property
    def time_s(self) -> float:
        return float(self.time)


class FrameReader:
    def __init__(
        self,
        probe: VideoProbe,
        *,
        cache: FrameCache | None = None,
        cache_key: Hashable | None = None,
    ) -> None:
        self.probe = probe
        self.index = FrameIndex.from_probe(probe)
        self.cache = cache if cache is not None else FrameCache()
        self.cache_key = cache_key if cache_key is not None else probe.source.path
        self._path = Path(probe.source.path)
        self._stream_index = probe.video.index
        self._lock = threading.Lock()
        self._container = None
        self._stream = None
        self._frames: Iterator | None = None
        #: PTS of the frame the live decoder produced most recently.
        self._last_pts: int | None = None

    # -- lifecycle -------------------------------------------------------

    def close(self) -> None:
        with self._lock:
            self._reset_decoder()

    def __enter__(self) -> FrameReader:
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()

    def _reset_decoder(self) -> None:
        if self._container is not None:
            self._container.close()
        self._container = None
        self._stream = None
        self._frames = None
        self._last_pts = None

    def _open(self) -> None:
        if self._container is not None:
            return
        try:
            self._container = av.open(str(self._path), mode="r")
        except FFmpegError as exc:
            raise FrameDecodeError(f"Could not open {self._path.name}: {exc}") from exc
        self._stream = self._container.streams[self._stream_index]
        self._stream.codec_context.thread_type = "AUTO"

    # -- public API ------------------------------------------------------

    def frame(self, pts: int) -> DecodedFrame:
        """The frame with exactly this PTS. Raises FrameNotFoundError."""
        position = self.index.position_of(pts)
        image = self.cache.get((self.cache_key, pts))
        if image is None:
            with self._lock:
                image = self._decode(pts, position)
        return DecodedFrame(pts, self.index.time_of(pts), position, image)

    def frame_at_time(self, seconds: TimeLike) -> DecodedFrame:
        """The frame on screen at ``seconds`` (last PTS at or before it)."""
        return self.frame(self.index.frame_at_time(seconds))

    def next_frame(self, pts: int) -> DecodedFrame | None:
        nxt = self.index.step(pts, 1)
        return None if nxt is None else self.frame(nxt)

    def previous_frame(self, pts: int) -> DecodedFrame | None:
        prev = self.index.step(pts, -1)
        return None if prev is None else self.frame(prev)

    def sequence(self, pts: int, before: int, after: int) -> list[DecodedFrame]:
        """Frames around ``pts`` in presentation order, clipped at the ends."""
        return [self.frame(p) for p in self.index.window(pts, before, after)]

    # -- decoding --------------------------------------------------------

    def _decode(self, target: int, target_position: int) -> np.ndarray:
        cached = self.cache.get((self.cache_key, target))
        if cached is not None:  # another thread decoded it while we waited
            return cached
        try:
            if not self._can_continue(target_position):
                self._seek(target)
            image = self._decode_until(target, target_position)
            if image is None:
                # The seek landed after the target; retry from further back.
                self._seek(target - self._ticks(RETRY_SEEK_MARGIN_S))
                image = self._decode_until(target, target_position)
        except FFmpegError as exc:
            self._reset_decoder()
            raise FrameDecodeError(f"Decoding PTS {target} failed: {exc}") from exc
        if image is None:
            self._reset_decoder()
            raise FrameDecodeError(
                f"The decoder never produced PTS {target}. The file may have "
                "changed since it was probed."
            )
        return image

    def _ticks(self, seconds: float) -> int:
        return int(Fraction(seconds) / self.index.time_base)

    def _can_continue(self, target_position: int) -> bool:
        if self._frames is None or self._last_pts is None:
            return False
        if not self.index.contains(self._last_pts):
            return False
        ahead = target_position - self.index.position_of(self._last_pts)
        return 0 < ahead <= SEQUENTIAL_LOOKAHEAD

    def _seek(self, pts: int) -> None:
        self._open()
        offset = max(pts, self.index.first_pts)
        self._container.seek(offset, stream=self._stream, backward=True, any_frame=False)
        self._frames = self._container.decode(self._stream)
        self._last_pts = None

    def _frame_pts(self, frame) -> int | None:
        """Frame PTS in the stream time base, matching how probe_video records it."""
        if frame.pts is None:
            return None
        frame_tb = Fraction(frame.time_base) if frame.time_base else self.index.time_base
        if frame_tb == self.index.time_base:
            return frame.pts
        return round(frame.pts * frame_tb / self.index.time_base)

    def _decode_until(self, target: int, target_position: int) -> np.ndarray | None:
        """Decode forward to ``target``. None if it is passed without a match."""
        for frame in self._frames:
            pts = self._frame_pts(frame)
            if pts is None:
                continue
            self._last_pts = pts
            if pts > target:
                return None
            if not self.index.contains(pts):
                continue
            near = self.index.position_of(pts) >= target_position - CACHE_BEHIND
            if pts == target or near:
                stored = self.cache.put((self.cache_key, pts), frame.to_ndarray(format="rgb24"))
                if pts == target:
                    return stored
        self._frames = None  # end of stream
        return None

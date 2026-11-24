"""Where the frames come from, and the small images the analysis works on.

The tracker reads frames by video frame index (presentation order) through
a :class:`FrameSource`: :class:`ReaderFrames` wraps the video package's
:class:`~backend.vision.video.FrameReader` (exact frames by PTS, as the app
uses), :class:`ArrayFrames` a list of images (tests, synthetic clips).
Frames are RGB, ``uint8``, at the source size.

Each frame is reduced once to what the passes need (:func:`prepare`): a
grey image at :data:`WORKING_WIDTH` for feature tracking, and a coarse
hue-saturation histogram for comparing shots.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Protocol

import cv2
import numpy as np

#: Feature tracking runs at this width (px); the project's pixel thresholds
#: are quoted at it too (``hybrid_calibration.evidence.REFERENCE_WIDTH``).
WORKING_WIDTH = 960
#: Width of the images compared for shot boundaries and broadcast graphics.
SMALL_WIDTH = 320
HIST_BINS = (16, 8)


class FrameSource(Protocol):
    width: int
    height: int

    def __len__(self) -> int: ...

    def pts(self, index: int) -> int: ...

    def time_s(self, index: int) -> float: ...

    def image(self, index: int) -> np.ndarray:
        """The frame as RGB ``uint8`` at the source size."""
        ...


class ReaderFrames:
    """Frames of a probed video, by index, through its frame reader."""

    def __init__(self, reader) -> None:  # backend.vision.video.FrameReader
        self.reader = reader
        self.index = reader.index
        video = reader.probe.video
        self.width, self.height = int(video.width), int(video.height)

    def __len__(self) -> int:
        return len(self.index)

    def pts(self, index: int) -> int:
        return self.index.pts_at(index)

    def time_s(self, index: int) -> float:
        return self.index.seconds_of(self.index.pts_at(index))

    def image(self, index: int) -> np.ndarray:
        return self.reader.frame(self.index.pts_at(index)).image

    @property
    def frame_rate(self) -> float | None:
        return self.reader.probe.frame_timing.measured_frame_rate


class ArrayFrames:
    """Frames held in memory, at a constant frame rate."""

    def __init__(self, images: Sequence[np.ndarray], fps: float = 25.0, first_pts: int = 0,
                 pts_step: int = 1) -> None:
        if not len(images):
            raise ValueError("No frames.")
        self.images = list(images)
        self.fps = fps
        self.first_pts = first_pts
        self.pts_step = pts_step
        self.height, self.width = self.images[0].shape[:2]

    def __len__(self) -> int:
        return len(self.images)

    def pts(self, index: int) -> int:
        return self.first_pts + index * self.pts_step

    def time_s(self, index: int) -> float:
        return index / self.fps

    def image(self, index: int) -> np.ndarray:
        return self.images[index]

    @property
    def frame_rate(self) -> float:
        return self.fps


@dataclass(frozen=True)
class Prepared:
    """One frame reduced for the analysis."""

    #: Grey, at the working size.
    gray: np.ndarray
    #: Grey, at the small size.
    small: np.ndarray
    #: Normalised hue-saturation histogram (``float32``).
    hist: np.ndarray
    #: Players, referees and the ball (things on the pitch that move by
    #: themselves), at the working size; ``None`` when no pitch is seen.
    movers: np.ndarray | None = None


#: Grass: hue (OpenCV, 0-180), minimum saturation and value.
GRASS_HUE = (28, 95)
GRASS_SAT = 35
GRASS_VAL = 30


def movers_mask(rgb: np.ndarray) -> np.ndarray | None:
    """Thick things that are not grass, on the grass: the players, the
    referees and the ball. The painted lines are not grass either, but they
    are thin and an opening removes them; the stands are not on the grass.
    ``None`` when too little grass is seen to say where the pitch is."""
    h, w = rgb.shape[:2]
    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
    grass = ((hsv[:, :, 0] >= GRASS_HUE[0]) & (hsv[:, :, 0] <= GRASS_HUE[1]) & (hsv[:, :, 1] >= GRASS_SAT)
             & (hsv[:, :, 2] >= GRASS_VAL)).astype(np.uint8)
    if grass.mean() < 0.2:
        return None
    # The pitch: in each column, everything below where the grass starts
    # (players and lines included), which keeps the stands out.
    k = max(3, (w // 64) | 1)
    dense = cv2.blur(grass.astype(np.float32), (k * 3, k * 3)) > 0.5
    first = np.where(dense.any(axis=0), np.argmax(dense, axis=0), h)
    pitch = np.arange(h)[:, None] >= first[None, :]
    other = (1 - grass).astype(np.uint8) & pitch.astype(np.uint8)
    thick = max(3, (w // 120) | 1)
    blobs = cv2.morphologyEx(other, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (thick, thick)))
    grow = max(3, (w // 100) | 1)
    return cv2.dilate(blobs, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (grow, grow))).astype(bool)


def working_scale(width: int) -> float:
    """Working pixels per source pixel."""
    return min(1.0, WORKING_WIDTH / width)


def _resize(image: np.ndarray, width: int) -> np.ndarray:
    h, w = image.shape[:2]
    if w == width:
        return image
    return cv2.resize(image, (width, max(1, round(h * width / w))), interpolation=cv2.INTER_AREA)


def prepare(rgb: np.ndarray) -> Prepared:
    w = rgb.shape[1]
    work = _resize(rgb, round(w * working_scale(w)))
    gray = cv2.cvtColor(work, cv2.COLOR_RGB2GRAY)
    small_rgb = _resize(work, min(SMALL_WIDTH, work.shape[1]))
    small = cv2.cvtColor(small_rgb, cv2.COLOR_RGB2GRAY)
    hsv = cv2.cvtColor(small_rgb, cv2.COLOR_RGB2HSV)
    hist = cv2.calcHist([hsv], [0, 1], None, list(HIST_BINS), [0, 180, 0, 256]).ravel()
    hist = (hist / max(float(hist.sum()), 1.0)).astype(np.float32)
    return Prepared(gray, small, hist, movers_mask(work))


def histogram_distance(a: np.ndarray, b: np.ndarray) -> float:
    """Bhattacharyya distance of two normalised histograms: 0 for the same
    colours, 1 for none in common."""
    return float(cv2.compareHist(a, b, cv2.HISTCMP_BHATTACHARYYA))

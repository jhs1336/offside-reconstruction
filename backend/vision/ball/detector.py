"""Ball detectors: one frame in, the ball's candidates out.

Every detector takes an 8-bit RGB frame at its original resolution and
returns its candidates as an ``(N, 5)`` array of ``x, y, width, height,
score`` in that frame's pixels (centre, apparent size, confidence), most
confident first. ``BallDetection`` (``models``) adds the timestamp.

Detectors that look at neighbouring frames (``heatmap.HeatmapBallDetector``
with ``frames=3``) also take the frames before and after; a detector that
does not, ignores them.

``RFDetrBallDetector`` is an RF-DETR network's ball class, read from every
query's ball score (not only the queries whose best class is the ball: a
ball at a player's feet often scores higher as a "player"). With
``tiles``, the frame is also cut into overlapping tiles that are run at
the network's input size, so a distant ball is seen at close to its full
resolution (as in SAHI); the candidates of the whole frame and the tiles
are pooled and the near-duplicates merged (``merge``).

The choice between them is measured in docs/experiments/ball-detection.md.
"""

from __future__ import annotations

import threading
from dataclasses import dataclass
from typing import Protocol

import numpy as np

#: Candidates scoring below this are dropped.
KEEP_THRESHOLD = 0.05


class BallDetector(Protocol):
    def detect(self, image_rgb: np.ndarray, previous: np.ndarray | None = None,
               following: np.ndarray | None = None) -> np.ndarray:
        """``(N, 5)`` candidates ``x, y, width, height, score``."""
        ...

    def info(self) -> dict: ...


def merge(candidates: np.ndarray, distance_px: float = 6.0) -> np.ndarray:
    """Greedy non-maximum suppression by centre distance: a candidate whose
    centre is within ``distance_px`` (or half the kept one's size, if more)
    of a more confident one is dropped. Sorted by score."""
    if len(candidates) == 0:
        return np.zeros((0, 5))
    order = candidates[np.argsort(-candidates[:, 4], kind="stable")]
    kept: list[np.ndarray] = []
    for c in order:
        if any(np.hypot(c[0] - k[0], c[1] - k[1]) <= max(distance_px, 0.5 * max(k[2], k[3])) for k in kept):
            continue
        kept.append(c)
    return np.array(kept)


def tile_grid(width: int, height: int, columns: int, rows: int, overlap: float) -> list[tuple[int, int, int, int]]:
    """``(x0, y0, x1, y1)`` tiles covering the frame, ``columns`` x
    ``rows``, neighbours overlapping by ``overlap`` of a tile's size."""
    tw = int(np.ceil(width / (columns - (columns - 1) * overlap)))
    th = int(np.ceil(height / (rows - (rows - 1) * overlap)))
    xs = np.linspace(0, width - tw, columns).round().astype(int) if columns > 1 else [0]
    ys = np.linspace(0, height - th, rows).round().astype(int) if rows > 1 else [0]
    return [(int(x), int(y), int(x) + tw, int(y) + th) for y in ys for x in xs]


@dataclass(frozen=True)
class RFDetrBallSettings:
    variant: str = "RFDETRMedium"
    #: ``None``: COCO-pretrained weights ("sports ball").
    weights: str | None = None
    shape: tuple[int, int] | None = None
    #: ``(columns, rows)`` of tiles besides the whole frame; ``None``: the
    #: whole frame only.
    tiles: tuple[int, int] | None = None
    overlap: float = 0.15
    keep_threshold: float = KEEP_THRESHOLD
    device: str | None = None


class RFDetrBallDetector:
    def __init__(self, settings: RFDetrBallSettings | None = None) -> None:
        self.settings = settings or RFDetrBallSettings()
        self._loaded = None
        self._lock = threading.Lock()

    def load(self):
        with self._lock:
            if self._loaded is None:
                from pathlib import Path

                from ..detection.detector import ModelSpec, _Loaded, pick_device

                s = self.settings
                spec = ModelSpec(s.variant, Path(s.weights) if s.weights else None, s.shape)
                self._loaded = _Loaded(spec, pick_device(s.device))
            return self._loaded

    def info(self) -> dict:
        loaded = self.load()
        s = self.settings
        return {"name": "rf-detr-ball", "weights": loaded.weights.name, "variant": s.variant,
                "tiles": s.tiles, "overlap": s.overlap, "keep_threshold": s.keep_threshold}

    def _ball_queries(self, image: np.ndarray) -> np.ndarray:
        loaded = self.load()
        boxes, scores, labels = loaded.predict_queries(np.ascontiguousarray(image))
        from ..detection.classes import class_map

        mapping = class_map(labels)
        cols = [k for k, name in enumerate(labels) if mapping.get(name) == "ball"]
        if not cols:
            return np.zeros((0, 5))
        score = scores[:, cols].max(axis=1)
        keep = score >= self.settings.keep_threshold
        b = boxes[keep]
        return np.stack([(b[:, 0] + b[:, 2]) / 2, (b[:, 1] + b[:, 3]) / 2, b[:, 2] - b[:, 0], b[:, 3] - b[:, 1],
                         score[keep]], axis=1) if keep.any() else np.zeros((0, 5))

    def detect(self, image_rgb: np.ndarray, previous: np.ndarray | None = None,
               following: np.ndarray | None = None) -> np.ndarray:
        height, width = image_rgb.shape[:2]
        found = [self._ball_queries(image_rgb)]
        if self.settings.tiles is not None:
            for x0, y0, x1, y1 in tile_grid(width, height, *self.settings.tiles, self.settings.overlap):
                c = self._ball_queries(image_rgb[y0:y1, x0:x1])
                if len(c):
                    # Drop candidates cut by the tile's inner edges.
                    inner = np.ones(len(c), bool)
                    margin = 2.0
                    if x0 > 0:
                        inner &= c[:, 0] - c[:, 2] / 2 > margin
                    if y0 > 0:
                        inner &= c[:, 1] - c[:, 3] / 2 > margin
                    if x1 < width:
                        inner &= c[:, 0] + c[:, 2] / 2 < (x1 - x0) - margin
                    if y1 < height:
                        inner &= c[:, 1] + c[:, 3] / 2 < (y1 - y0) - margin
                    c = c[inner]
                    c[:, 0] += x0
                    c[:, 1] += y0
                    found.append(c)
        pooled = np.concatenate([f for f in found if len(f)], axis=0) if any(len(f) for f in found) else np.zeros((0, 5))
        return merge(pooled)

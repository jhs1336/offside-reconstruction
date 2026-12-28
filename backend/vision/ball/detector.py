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
resolution (as in SAHI), all in one batch; the candidates of the whole frame
and the tiles are pooled and the near-duplicates merged (``merge``).

The two find different balls, the second more of those at someone's feet:
``fuse`` puts their candidates together, near the incident, where its time is
worth spending.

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


@dataclass(frozen=True)
class FuseSettings:
    """How a second detector's candidates are put together with the first's
    (``fuse``); chosen on ``valid`` around touches (docs/experiments/ball-detection.md)."""

    #: The second detector's log-odds count this much, about a candidate it
    #: scores at ``neutral``.
    weight: float = 0.25
    neutral: float = 0.1
    #: What a candidate it does not have counts as scored by it.
    unseen: float = 0.03
    #: What one only it has counts as scored by the first, from ``min_alone`` on.
    alone: float = 0.25
    min_alone: float = 0.1
    #: Centres this near (pixels, or half the ball's size if more) are one candidate.
    distance_px: float = 8.0


def fuse(first: np.ndarray, second: np.ndarray, settings: FuseSettings = FuseSettings()) -> np.ndarray:
    """``first``'s candidates, surer where ``second`` has them too and less
    sure where it does not, and those only ``second`` has. Sorted by score."""
    s = settings
    a, b = np.asarray(first, float).reshape(-1, 5).copy(), np.asarray(second, float).reshape(-1, 5)

    def logit(p):
        p = np.clip(p, 1e-3, 1 - 1e-3)
        return np.log(p / (1 - p))

    def score(base, other):
        return 1 / (1 + np.exp(-(logit(base) + s.weight * (logit(other) - logit(s.neutral)))))

    used = np.zeros(len(b), bool)
    for c in a:
        near = np.flatnonzero(~used & (np.hypot(b[:, 0] - c[0], b[:, 1] - c[1]) <= max(s.distance_px, (c[2] + c[3]) / 4)))
        other = s.unseen
        if len(near):
            best = near[np.argmax(b[near, 4])]
            used[best] = True
            other = max(float(b[best, 4]), s.unseen)
        c[4] = score(c[4], other)
    alone = b[~used & (b[:, 4] >= s.min_alone)].copy()
    alone[:, 4] = score(s.alone, alone[:, 4])
    out = np.concatenate([a, alone])
    return out[np.argsort(-out[:, 4], kind="stable")]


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

    def _ball_queries(self, image: np.ndarray, parts: list[tuple[int, int, int, int]]) -> list[np.ndarray]:
        """Each part's candidates, in the whole image's pixels.

        The parts may differ in size: each is resized to the network's input,
        prepared as ``_Loaded.predict_parts`` prepares it, and all are run as
        one batch, at half precision on a GPU. That takes a third of the time
        of one after another at full precision and finds the ball as well
        (docs/experiments/ball-detection.md)."""
        import torch
        import torch.nn.functional as F
        from rfdetr.utilities.tensors import NestedTensor

        from ..detection.classes import class_map

        loaded = self.load()
        context = loaded.model._prediction_context()
        names = context.class_id_to_name
        mapping = class_map(list(names.values()))
        columns = [slot for slot, name in sorted(names.items()) if mapping.get(name) == "ball"]
        if not columns:
            return [np.zeros((0, 5)) for _ in parts]
        net = loaded.model.model.model
        net.eval()
        device = next(net.parameters()).device
        size = loaded.input_size
        with self._lock, torch.no_grad():
            whole = torch.from_numpy(np.ascontiguousarray(image)).to(device).permute(2, 0, 1)
            x = torch.cat([F.interpolate(whole[None, :, y0:y1, x0:x1].float().div_(255), size=size, mode="bilinear",
                                         align_corners=False, antialias=False) for x0, y0, x1, y1 in parts])
            x = ((x - torch.tensor(context.means, device=device)[None, :, None, None])
                 / torch.tensor(context.stds, device=device)[None, :, None, None])
            mask = torch.zeros((len(parts), *size), dtype=torch.bool, device=device)
            with torch.autocast(device.type, dtype=torch.float16, enabled=device.type != "cpu"):
                out = net(NestedTensor(x, mask))
            scores = out["pred_logits"].float().sigmoid()[..., columns].amax(-1).cpu().numpy()
            boxes = out["pred_boxes"].float().cpu().numpy()
        found = []
        for (x0, y0, x1, y1), box, score in zip(parts, boxes, scores):
            keep = score >= self.settings.keep_threshold
            cx, cy, w, h = box[keep].T
            width, height = x1 - x0, y1 - y0
            found.append(np.stack([cx * width + x0, cy * height + y0, w * width, h * height, score[keep]], axis=1))
        return found

    def detect(self, image_rgb: np.ndarray, previous: np.ndarray | None = None,
               following: np.ndarray | None = None) -> np.ndarray:
        height, width = image_rgb.shape[:2]
        parts = [(0, 0, width, height)]
        if self.settings.tiles is not None:
            parts += tile_grid(width, height, *self.settings.tiles, self.settings.overlap)
        found = []
        for (x0, y0, x1, y1), c in zip(parts, self._ball_queries(image_rgb, parts)):
            # Drop candidates cut by a tile's inner edges.
            inner = np.ones(len(c), bool)
            margin = 2.0
            if x0 > 0:
                inner &= c[:, 0] - c[:, 2] / 2 > x0 + margin
            if y0 > 0:
                inner &= c[:, 1] - c[:, 3] / 2 > y0 + margin
            if x1 < width:
                inner &= c[:, 0] + c[:, 2] / 2 < x1 - margin
            if y1 < height:
                inner &= c[:, 1] + c[:, 3] / 2 < y1 - margin
            found.append(c[inner])
        return merge(np.concatenate(found))

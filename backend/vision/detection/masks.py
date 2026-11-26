"""Binary masks as uncompressed COCO run-length encoding, and box geometry.

The encoding is COCO's: runs alternate 0, 1, 0, ... starting with a run of
zeros (possibly empty), over the pixels in column-major order. It is
readable by ``pycocotools.mask.frPyObjects`` without conversion.
"""

from __future__ import annotations

import numpy as np

from .models import BoundingBox, SegmentationMask


def encode(mask: np.ndarray) -> SegmentationMask:
    """RLE of a 2D boolean (or 0/1) mask."""
    mask = np.asarray(mask)
    if mask.ndim != 2:
        raise ValueError(f"A mask must be 2D, not shape {mask.shape}.")
    height, width = mask.shape
    flat = mask.astype(bool).ravel(order="F")
    if flat.size == 0:
        return SegmentationMask(size=(height, width), counts=[], area=0)
    # Indices where the value changes, then run lengths between them.
    change = np.flatnonzero(flat[1:] != flat[:-1]) + 1
    bounds = np.concatenate(([0], change, [flat.size]))
    runs = np.diff(bounds).tolist()
    if flat[0]:
        runs.insert(0, 0)
    return SegmentationMask(size=(height, width), counts=[int(r) for r in runs], area=int(flat.sum()))


def decode(rle: SegmentationMask) -> np.ndarray:
    """The boolean mask, shape ``(height, width)``."""
    height, width = rle.size
    if sum(rle.counts) != height * width:
        raise ValueError(f"RLE covers {sum(rle.counts)} pixels, not {height * width}.")
    values = np.zeros(len(rle.counts), dtype=bool)
    values[1::2] = True
    flat = np.repeat(values, rle.counts)
    return flat.reshape((height, width), order="F")


def mask_box(mask: np.ndarray) -> BoundingBox | None:
    """Tight box around the mask's pixels (pixel edges), or ``None`` if empty."""
    ys, xs = np.nonzero(mask)
    if xs.size == 0:
        return None
    return BoundingBox(x_min=float(xs.min()), y_min=float(ys.min()),
                       x_max=float(xs.max() + 1), y_max=float(ys.max() + 1))


def iou(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Pairwise intersection over union of boxes ``a`` (N, 4) and ``b`` (M, 4),
    as ``x_min, y_min, x_max, y_max``. Returns (N, M)."""
    a = np.asarray(a, dtype=np.float64).reshape(-1, 4)
    b = np.asarray(b, dtype=np.float64).reshape(-1, 4)
    lo = np.maximum(a[:, None, :2], b[None, :, :2])
    hi = np.minimum(a[:, None, 2:], b[None, :, 2:])
    inter = np.prod(np.clip(hi - lo, 0, None), axis=2)
    area_a = np.prod(np.clip(a[:, 2:] - a[:, :2], 0, None), axis=1)
    area_b = np.prod(np.clip(b[:, 2:] - b[:, :2], 0, None), axis=1)
    union = area_a[:, None] + area_b[None, :] - inter
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(union > 0, inter / union, 0.0)


def match_greedy(scores: np.ndarray, minimum: float) -> list[tuple[int, int]]:
    """One-to-one pairs ``(row, column)`` of a score matrix, best first,
    each scoring at least ``minimum``."""
    scores = np.asarray(scores, dtype=np.float64)
    if scores.size == 0:
        return []
    order = np.argsort(-scores, axis=None)
    rows, cols = np.unravel_index(order, scores.shape)
    used_r: set[int] = set()
    used_c: set[int] = set()
    pairs = []
    for r, c in zip(rows.tolist(), cols.tolist()):
        if scores[r, c] < minimum:
            break
        if r in used_r or c in used_c:
            continue
        used_r.add(r)
        used_c.add(c)
        pairs.append((r, c))
    return pairs

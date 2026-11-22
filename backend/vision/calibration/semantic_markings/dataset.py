"""SoccerNet calibration frames as training samples, with augmentation.

Splits: the evaluation package holds out about 20% of matches as ``test``.
Training uses the remaining ``dev`` matches, minus about 10% of them kept for
validation (checkpoint selection and decoding thresholds), so nothing tuned
here ever sees a test match.

Augmentation, applied in this order:

- left-right mirroring, which swaps every left and right class;
- a random zoom (crop) of up to ``max_zoom``, sometimes with a small
  rotation, never showing anything outside the frame;
- colour jitter, contrast, blur and noise.

:class:`ThreadedLoader` batches samples with a thread pool.
"""

from __future__ import annotations

import hashlib
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass

import cv2
import numpy as np
import torch
from torch.utils.data import Dataset

from backend.vision.evaluation.soccernet_calibration import SoccerNetCalibrationSet, split_of

from .labels import SemanticLabels, from_soccernet
from .targets import render

#: Share of ``dev`` matches kept for validation.
VAL_FRACTION = 0.1


def is_validation_match(match: str) -> bool:
    digest = hashlib.sha1(f"val:{match}".encode("utf-8")).digest()
    return digest[0] / 256 < VAL_FRACTION


def training_names(source: SoccerNetCalibrationSet, part: str) -> list[str]:
    """Frame names of ``part``: ``"train"`` or ``"val"`` (both from ``dev``)."""
    if part not in ("train", "val"):
        raise ValueError(f"Unknown part {part!r}")
    want_val = part == "val"
    return [
        n for n in source.names()
        if split_of(m := source.match_of(n)) == "dev" and is_validation_match(m) == want_val
    ]


@dataclass(frozen=True)
class SampleGeometry:
    """Network input width (height follows the frame's aspect ratio) and
    output stride, plus the heatmap widths in output pixels."""

    input_width: int = 640
    stride: int = 2
    line_sigma: float = 1.0
    point_sigma: float = 1.5

    def input_size(self, width: int, height: int) -> tuple[int, int]:
        return self.input_width, int(round(height * self.input_width / width))

    def output_size(self, width: int, height: int) -> tuple[int, int]:
        iw, ih = self.input_size(width, height)
        return -(-iw // self.stride), -(-ih // self.stride)


@dataclass(frozen=True)
class Augmentation:
    flip: float = 0.5
    geometric: float = 0.6
    max_zoom: float = 1.5
    rotate: float = 0.3
    max_rotation_deg: float = 3.0
    colour: float = 0.8
    contrast: float = 0.3
    blur: float = 0.2
    noise: float = 0.2


def index_affine(m: np.ndarray) -> np.ndarray:
    """Convert an affine map between continuous coordinates (pixel centres at
    ``+0.5``) to the pixel-index form ``cv2.warpAffine`` expects."""
    a, t = m[:, :2], m[:, 2]
    return np.column_stack([a, a @ np.array([0.5, 0.5]) + t - 0.5])


def random_affine(rng: np.random.Generator, size: tuple[int, int], out: tuple[int, int],
                  aug: Augmentation) -> np.ndarray:
    """Source -> input map in continuous coordinates: plain resize, or a
    random crop (zoom) with an optional small rotation."""
    sw, sh = size
    base = out[0] / sw
    if rng.random() >= aug.geometric:
        return np.array([[base, 0, 0], [0, out[1] / sh, 0]], dtype=np.float64)
    zoom = rng.uniform(1.0, aug.max_zoom)
    angle = np.radians(rng.uniform(-aug.max_rotation_deg, aug.max_rotation_deg)) if rng.random() < aug.rotate else 0.0
    c, s = abs(np.cos(angle)), abs(np.sin(angle))
    while True:
        half_w, half_h = sw / (2 * zoom), sh / (2 * zoom)
        ex, ey = half_w * c + half_h * s, half_w * s + half_h * c
        if ex <= sw / 2 and ey <= sh / 2:
            break
        zoom *= 1.05
    centre = np.array([rng.uniform(ex, sw - ex), rng.uniform(ey, sh - ey)])
    k = base * zoom
    rot = np.array([[np.cos(angle), -np.sin(angle)], [np.sin(angle), np.cos(angle)]]) * k
    t = np.array(out, dtype=np.float64) / 2 - rot @ centre
    return np.column_stack([rot, t])


def photometric(image: np.ndarray, rng: np.random.Generator, aug: Augmentation) -> np.ndarray:
    out = image
    if rng.random() < aug.colour:
        hsv = cv2.cvtColor(out, cv2.COLOR_BGR2HSV).astype(np.float32)
        hsv[..., 0] = (hsv[..., 0] + rng.uniform(-6, 6)) % 180
        hsv[..., 1] *= rng.uniform(0.7, 1.3)
        hsv[..., 2] = hsv[..., 2] * rng.uniform(0.7, 1.25) + rng.uniform(-15, 15)
        out = cv2.cvtColor(np.clip(hsv, 0, 255).astype(np.uint8), cv2.COLOR_HSV2BGR)
    if rng.random() < aug.contrast:
        mean = out.mean(axis=(0, 1), keepdims=True)
        out = np.clip((out - mean) * rng.uniform(0.7, 1.3) + mean, 0, 255).astype(np.uint8)
    if rng.random() < aug.blur:
        out = cv2.GaussianBlur(out, (0, 0), rng.uniform(0.3, 1.0))
    if rng.random() < aug.noise:
        noise = rng.normal(0, rng.uniform(2, 6), out.shape)
        out = np.clip(out + noise, 0, 255).astype(np.uint8)
    return out


def prepare(image: np.ndarray, labels: SemanticLabels, geometry: SampleGeometry,
            rng: np.random.Generator | None, aug: Augmentation | None) -> tuple[np.ndarray, np.ndarray]:
    """Network input (``h, w, 3`` uint8 BGR) and targets (``c, h', w'``
    float32) for one frame. ``rng=None`` means no augmentation."""
    sh, sw = image.shape[:2]
    in_size = geometry.input_size(sw, sh)
    out_size = geometry.output_size(sw, sh)
    augment = rng is not None and aug is not None
    if augment and rng.random() < aug.flip:
        image, labels = image[:, ::-1], labels.mirrored()
    if augment:
        m = random_affine(rng, (sw, sh), in_size, aug)
        image = cv2.warpAffine(np.ascontiguousarray(image), index_affine(m), in_size,
                               flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT_101)
        image = photometric(image, rng, aug)
    else:
        m = np.array([[in_size[0] / sw, 0, 0], [0, in_size[1] / sh, 0]], dtype=np.float64)
        image = cv2.resize(image, in_size, interpolation=cv2.INTER_AREA)
    to_out = np.array([[1 / geometry.stride, 0, 0], [0, 1 / geometry.stride, 0]]) @ np.vstack([m, [0, 0, 1]])
    labels = labels.transformed(to_out, *out_size)
    return image, render(labels, *out_size, geometry.line_sigma, geometry.point_sigma)


class SoccerNetSemanticDataset(Dataset):
    """Samples as ``(image uint8 3xHxW RGB, targets uint8 CxH'xW')``.

    Targets are quantised to uint8 (value * 255) to keep batches small.
    Augmentation draws from a generator seeded by ``(seed, epoch, index)``,
    so a sample is reproducible and safe to prepare from any thread; call
    :meth:`set_epoch` to vary it between epochs.
    """

    def __init__(self, source: SoccerNetCalibrationSet, names: list[str], geometry: SampleGeometry,
                 augmentation: Augmentation | None = None, seed: int = 0) -> None:
        self.source = source
        self.names = list(names)
        self.geometry = geometry
        self.augmentation = augmentation
        self.seed = seed
        self.epoch = 0

    def __len__(self) -> int:
        return len(self.names)

    def set_epoch(self, epoch: int) -> None:
        self.epoch = epoch

    def __getitem__(self, index: int) -> tuple[torch.Tensor, torch.Tensor]:
        frame = self.source.load(self.names[index])
        image = frame.read_image()
        labels = from_soccernet(frame.polylines, frame.width, frame.height)
        rng = None
        if self.augmentation is not None:
            rng = np.random.default_rng([self.seed, self.epoch, index])
        image, target = prepare(image, labels, self.geometry, rng, self.augmentation)
        rgb = np.ascontiguousarray(image[..., ::-1].transpose(2, 0, 1))
        quantised = np.round(target * 255).astype(np.uint8)
        return torch.from_numpy(rgb), torch.from_numpy(quantised)


class ThreadedLoader:
    """Batches from a dataset, prepared by a pool of threads.

    Preparing a sample is OpenCV and NumPy work that mostly releases the
    GIL, so threads run it in parallel without worker processes, each of
    which would load its own copy of PyTorch. That memory matters on an
    integrated GPU, which takes its memory from the same RAM.
    """

    def __init__(self, dataset: SoccerNetSemanticDataset, batch_size: int, shuffle: bool = False,
                 drop_last: bool = False, threads: int = 4, seed: int = 0, prefetch_batches: int = 3) -> None:
        self.dataset, self.batch_size, self.shuffle, self.drop_last = dataset, batch_size, shuffle, drop_last
        self.threads, self.seed, self.prefetch_batches = max(1, threads), seed, prefetch_batches
        self.epoch = 0

    def __len__(self) -> int:
        n = len(self.dataset)
        return n // self.batch_size if self.drop_last else -(-n // self.batch_size)

    def __iter__(self):
        n = len(self.dataset)
        order = np.arange(n)
        if self.shuffle:
            order = np.random.default_rng([self.seed, self.epoch]).permutation(n)
            self.dataset.set_epoch(self.epoch)
            self.epoch += 1
        batches = [order[k * self.batch_size:(k + 1) * self.batch_size] for k in range(len(self))]
        with ThreadPoolExecutor(self.threads) as pool:
            pending: deque = deque()
            upcoming = iter(batches)

            def submit() -> None:
                batch = next(upcoming, None)
                if batch is not None:
                    pending.append([pool.submit(self.dataset.__getitem__, int(i)) for i in batch])

            for _ in range(self.prefetch_batches):
                submit()
            while pending:
                futures = pending.popleft()
                submit()
                samples = [f.result() for f in futures]
                yield torch.stack([s[0] for s in samples]), torch.stack([s[1] for s in samples])

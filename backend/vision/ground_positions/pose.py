"""2D body keypoints of each detected person (top-down pose estimation).

Each person's box is cut out of the frame, scaled to the network's input
(192x256, the box padded by a quarter and widened to that shape), and the
network gives one heatmap per keypoint. The keypoint is the heatmap's peak,
refined to a fraction of a heatmap cell with DARK (a second-order Taylor
step on the log of the blurred heatmap, as ViTPose's own test setting
does), and mapped back to source pixels; its confidence is the peak's
height, roughly 0 (not seen) to 1.

The network is SynthPose ViTPose-B (``stanfordmimi/synthpose-vitpose-base-hf``,
Apache-2.0), which gives foot markers as well as the COCO keypoints
(``skeleton``). The weights are downloaded from the Hugging Face hub into
``models/pose`` on first use. On a GPU (CUDA or Intel XPU) it runs in half
precision: about 180 people a second on an Arc GPU, against 25 in single
precision.
"""

from __future__ import annotations

import hashlib
import time
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from .models import PoseModelInfo
from .skeleton import FLIP_INDEX, KEYPOINTS

REPO_ROOT = Path(__file__).resolve().parents[3]
MODELS_DIR = REPO_ROOT / "models" / "pose"
DEFAULT_REPO = "stanfordmimi/synthpose-vitpose-base-hf"

INPUT_W, INPUT_H = 192, 256
MEAN = np.array([0.485, 0.456, 0.406], np.float32)
STD = np.array([0.229, 0.224, 0.225], np.float32)


@dataclass(frozen=True)
class PoseSettings:
    repo: str = DEFAULT_REPO
    #: ``None``: CUDA, then XPU, then CPU.
    device: str | None = None
    #: Half precision; ``None``: on a GPU only.
    half: bool | None = None
    #: Also run the mirrored crop and average the heatmaps (twice the time).
    flip: bool = False
    #: The box is padded by this factor before cropping, as in training.
    padding: float = 1.25
    batch: int = 64
    #: DARK's blur kernel (heatmap cells); its sigma is OpenCV's default.
    dark_kernel: int = 11


def crop_geometry(box: np.ndarray, padding: float) -> tuple[float, float, float, float]:
    """Centre and size ``(cx, cy, w, h)`` of the region cut out for a box
    ``x_min, y_min, x_max, y_max``: the box widened or heightened to the
    input's 3:4 shape and padded."""
    x0, y0, x1, y1 = (float(v) for v in box)
    cx, cy, w, h = (x0 + x1) / 2, (y0 + y1) / 2, max(x1 - x0, 1.0), max(y1 - y0, 1.0)
    aspect = INPUT_W / INPUT_H
    if w > aspect * h:
        h = w / aspect
    else:
        w = h * aspect
    return cx, cy, w * padding, h * padding


def crop_matrix(geometry: tuple[float, float, float, float]) -> np.ndarray:
    """2x3 affine from source pixels to the input crop (unbiased: the
    region's ends map to the first and last pixel centres)."""
    cx, cy, w, h = geometry
    sx, sy = (INPUT_W - 1) / w, (INPUT_H - 1) / h
    return np.array([[sx, 0.0, sx * (w / 2 - cx)], [0.0, sy, sy * (h / 2 - cy)]], np.float32)


def heatmap_to_source(xy: np.ndarray, geometry: tuple[float, float, float, float], hm_w: int, hm_h: int) -> np.ndarray:
    """Heatmap coordinates ``(K, 2)`` to source pixels."""
    cx, cy, w, h = geometry
    out = np.empty_like(xy)
    out[:, 0] = xy[:, 0] * w / (hm_w - 1) + cx - w / 2
    out[:, 1] = xy[:, 1] * h / (hm_h - 1) + cy - h / 2
    return out


def decode_heatmaps(heatmaps: np.ndarray, kernel: int = 11) -> tuple[np.ndarray, np.ndarray]:
    """Peaks of ``(N, K, H, W)`` heatmaps, refined with DARK: ``(N, K, 2)``
    heatmap coordinates and ``(N, K)`` peak heights."""
    n, k, h, w = heatmaps.shape
    flat = heatmaps.reshape(n, k, -1)
    idx = flat.argmax(axis=2)
    scores = np.take_along_axis(flat, idx[..., None], axis=2)[..., 0]
    x = (idx % w).astype(np.float64)
    y = (idx // w).astype(np.float64)
    blurred = np.empty_like(heatmaps, dtype=np.float32)
    for i in range(n):
        for j in range(k):
            blurred[i, j] = cv2.GaussianBlur(heatmaps[i, j].astype(np.float32), (kernel, kernel), 0)
    logs = np.log(np.clip(blurred, 1e-3, 50.0))
    pad = np.pad(logs, ((0, 0), (0, 0), (1, 1), (1, 1)), mode="edge")
    xi, yi = x.astype(int) + 1, y.astype(int) + 1
    ii, jj = np.meshgrid(np.arange(n), np.arange(k), indexing="ij")

    def at(dy: int, dx: int) -> np.ndarray:
        return pad[ii, jj, yi + dy, xi + dx]

    c = at(0, 0)
    dx = 0.5 * (at(0, 1) - at(0, -1))
    dy = 0.5 * (at(1, 0) - at(-1, 0))
    dxx = at(0, 1) - 2 * c + at(0, -1)
    dyy = at(1, 0) - 2 * c + at(-1, 0)
    dxy = 0.25 * (at(1, 1) - at(1, -1) - at(-1, 1) + at(-1, -1))
    det = dxx * dyy - dxy * dxy
    ok = (np.abs(det) > 1e-9) & (dxx < 0) & (dyy < 0)
    with np.errstate(divide="ignore", invalid="ignore"):
        step_x = np.where(ok, (dyy * dx - dxy * dy) / det, 0.0)
        step_y = np.where(ok, (dxx * dy - dxy * dx) / det, 0.0)
    # A step of more than a cell means the peak is not a smooth bump.
    step_x, step_y = np.clip(step_x, -1, 1), np.clip(step_y, -1, 1)
    return np.stack([x - step_x, y - step_y], axis=-1), scores.astype(np.float64)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


class PoseEstimator:
    """SynthPose on person boxes. Loads on first use."""

    def __init__(self, settings: PoseSettings | None = None) -> None:
        self.settings = settings or PoseSettings()
        self._model = None
        self._info: PoseModelInfo | None = None

    def weights_dir(self) -> Path:
        return MODELS_DIR / self.settings.repo.split("/")[-1]

    def load(self) -> None:
        if self._model is not None:
            return
        import torch
        from transformers import VitPoseForPoseEstimation

        from backend.vision.detection.detector import pick_device

        folder = self.weights_dir()
        if not (folder / "config.json").is_file():
            from huggingface_hub import snapshot_download

            folder.mkdir(parents=True, exist_ok=True)
            snapshot_download(self.settings.repo, local_dir=folder,
                              allow_patterns=["config.json", "model.safetensors", "preprocessor_config.json"])
        device = pick_device(self.settings.device)
        half = self.settings.half if self.settings.half is not None else device != "cpu"
        model = VitPoseForPoseEstimation.from_pretrained(folder)
        labels = [model.config.id2label[i] for i in range(len(model.config.id2label))]
        if tuple(labels) != KEYPOINTS:
            raise ValueError(f"{self.settings.repo} does not give SynthPose's keypoints.")
        model = model.to(device, dtype=torch.float16 if half else torch.float32).eval()
        self._torch, self._device, self._half, self._model = torch, device, half, model
        weights = folder / "model.safetensors"
        self._info = PoseModelInfo(
            architecture="ViTPose-B (SynthPose)", weights=f"{self.settings.repo}",
            weights_sha256=_sha256(weights) if weights.is_file() else None,
            trained_on="COCO, then synthetic people with anatomical markers (Stanford MIMI)",
            input_size=(INPUT_H, INPUT_W), device=device, half_precision=half, flip_test=self.settings.flip,
            keypoints=list(KEYPOINTS))

    @property
    def info(self) -> PoseModelInfo:
        self.load()
        assert self._info is not None
        return self._info

    def estimate(self, image_rgb: np.ndarray, boxes: np.ndarray) -> np.ndarray:
        """Keypoints of the people in ``boxes`` (``(N, 4)``, ``x_min, y_min,
        x_max, y_max`` source pixels): ``(N, K, 3)`` of ``u, v, confidence``."""
        boxes = np.asarray(boxes, np.float64).reshape(-1, 4)
        if len(boxes) == 0:
            return np.zeros((0, len(KEYPOINTS), 3))
        self.load()
        torch = self._torch
        s = self.settings
        geometry = [crop_geometry(b, s.padding) for b in boxes]
        crops = np.stack([cv2.warpAffine(image_rgb, crop_matrix(g), (INPUT_W, INPUT_H), flags=cv2.INTER_LINEAR,
                                         borderMode=cv2.BORDER_CONSTANT, borderValue=(0, 0, 0)) for g in geometry])
        x = (crops.astype(np.float32) / 255.0 - MEAN) / STD
        x = torch.from_numpy(x.transpose(0, 3, 1, 2).copy())
        maps = []
        dtype = torch.float16 if self._half else torch.float32
        with torch.no_grad():
            for i in range(0, len(x), s.batch):
                xb = x[i:i + s.batch].to(self._device, dtype=dtype)
                hm = self._model(pixel_values=xb).heatmaps.float()
                if s.flip:
                    hf = self._model(pixel_values=torch.flip(xb, dims=[3])).heatmaps.float()
                    # Unbiased cropping maps cell j to cell W-1-j exactly.
                    hf = torch.flip(hf, dims=[3])[:, list(FLIP_INDEX)]
                    hm = (hm + hf) / 2
                maps.append(hm.cpu().numpy())
        heatmaps = np.concatenate(maps)
        xy, scores = decode_heatmaps(heatmaps, s.dark_kernel)
        hm_h, hm_w = heatmaps.shape[2:]
        out = np.empty((len(boxes), len(KEYPOINTS), 3))
        for i, g in enumerate(geometry):
            out[i, :, :2] = heatmap_to_source(xy[i], g, hm_w, hm_h)
            out[i, :, 2] = np.clip(scores[i], 0.0, 1.0)
        return out


def timed_estimate(estimator: PoseEstimator, image_rgb: np.ndarray, boxes: np.ndarray) -> tuple[np.ndarray, float]:
    start = time.perf_counter()
    return estimator.estimate(image_rgb, boxes), time.perf_counter() - start

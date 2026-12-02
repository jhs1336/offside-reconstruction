"""Appearance embeddings of people, for telling them apart across frames.

Box overlap and motion follow a person while they are seen; they cannot say
who came out of a crowd, nor who walked back into the picture. An
appearance embedding can: a vector per detection, close for two crops of
one person and far for two different people.

``Embedder`` crops each person's box from the frame (with a little
margin, resized to ``INPUT_H`` x ``INPUT_W``) and runs a general image
model, DINOv2 ViT-S/14 (``facebook/dinov2-small``, self-supervised on
LVD-142M, downloaded once to ``models/reid/``). The embedding is its class
token and its mean patch token, each L2-normalised, side by side
(768 values); with a ``head`` (``ReidHead``, trained on SoccerNet GSR
identities, ``reid_train``) that is projected to a shorter vector that
tells teammates apart better. Every embedding is L2-normalised, so the
cosine distance is ``1 - a @ b`` (0 to 2) and ``cosine_distance`` halves
it (0 to 1).

Which of these the tracker uses, and how, was measured on SoccerNet GSR
(docs/experiments/tracking-occlusion.md).
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[3]
MODELS_DIR = REPO_ROOT / "models" / "reid"
#: The re-identification head the app uses (``evaluation.reid_train``).
DEFAULT_HEAD = MODELS_DIR / "reid-head.npz"
INPUT_H, INPUT_W = 224, 112
MEAN = np.array([0.485, 0.456, 0.406], np.float32)
STD = np.array([0.229, 0.224, 0.225], np.float32)


@dataclass(frozen=True)
class AppearanceSettings:
    repo: str = "facebook/dinov2-small"
    #: Each box is grown by this fraction of its width and height per side.
    margin: float = 0.05
    batch: int = 64
    device: str | None = None
    #: fp16 on a GPU (``None``: on any device but the CPU).
    half: bool | None = None
    #: A trained ``ReidHead`` (``.npz``); ``None`` for the raw features.
    head: Path | None = None


def crop_people(image_rgb: np.ndarray, boxes: np.ndarray, margin: float = 0.05) -> np.ndarray:
    """``(N, INPUT_H, INPUT_W, 3)`` uint8 crops of ``boxes`` (source
    pixels), each grown by ``margin`` and stretched to the input size."""
    boxes = np.asarray(boxes, np.float64).reshape(-1, 4)
    h, w = image_rgb.shape[:2]
    out = np.zeros((len(boxes), INPUT_H, INPUT_W, 3), np.uint8)
    for i, (x0, y0, x1, y1) in enumerate(boxes):
        bw, bh = x1 - x0, y1 - y0
        x0, x1 = x0 - margin * bw, x1 + margin * bw
        y0, y1 = y0 - margin * bh, y1 + margin * bh
        # The crop as an affine map, so boxes running off the frame are padded, not squashed.
        sx, sy = INPUT_W / max(x1 - x0, 1.0), INPUT_H / max(y1 - y0, 1.0)
        matrix = np.array([[sx, 0, -x0 * sx], [0, sy, -y0 * sy]], np.float64)
        out[i] = cv2.warpAffine(image_rgb, matrix, (INPUT_W, INPUT_H), flags=cv2.INTER_AREA
                                if sx < 1 and sy < 1 else cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT)
    return out


def cosine_distance(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Pairwise cosine distance of L2-normalised rows, halved to 0..1."""
    a = np.asarray(a, np.float64).reshape(len(a), -1)
    b = np.asarray(b, np.float64).reshape(len(b), -1)
    if not len(a) or not len(b):
        return np.ones((len(a), len(b)))
    return np.clip((1.0 - a @ b.T) / 2.0, 0.0, 1.0)


def normalise(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, np.float32)
    return x / np.maximum(np.linalg.norm(x, axis=-1, keepdims=True), 1e-12)


class Embedder:
    """DINOv2 features of person crops, and optionally a trained head. Loads on first use."""

    def __init__(self, settings: AppearanceSettings | None = None) -> None:
        self.settings = settings or AppearanceSettings()
        self._model = None
        self._head = None

    def weights_dir(self) -> Path:
        return MODELS_DIR / self.settings.repo.split("/")[-1]

    def load(self) -> None:
        if self._model is not None:
            return
        import torch
        from transformers import AutoModel

        from ..detection.detector import pick_device

        folder = self.weights_dir()
        if not (folder / "config.json").is_file():
            from huggingface_hub import snapshot_download

            folder.mkdir(parents=True, exist_ok=True)
            snapshot_download(self.settings.repo, local_dir=folder, allow_patterns=["config.json", "model.safetensors"])
        device = pick_device(self.settings.device)
        half = self.settings.half if self.settings.half is not None else device != "cpu"
        model = AutoModel.from_pretrained(folder).to(device, dtype=torch.float16 if half else torch.float32).eval()
        self._torch, self._device, self._half, self._model = torch, device, half, model
        if self.settings.head is not None:
            from .reid_head import ReidHead

            self._head = ReidHead.load(self.settings.head)

    @property
    def dimension(self) -> int:
        self.load()
        return self._head.out_dim if self._head is not None else 2 * self._model.config.hidden_size

    def features(self, crops: np.ndarray) -> np.ndarray:
        """``(N, 768)`` raw features (class token and mean patch token,
        each normalised) of ``(N, INPUT_H, INPUT_W, 3)`` uint8 crops."""
        self.load()
        torch = self._torch
        if len(crops) == 0:
            return np.zeros((0, 2 * self._model.config.hidden_size), np.float32)
        x = (crops.astype(np.float32) / 255.0 - MEAN) / STD
        x = torch.from_numpy(np.ascontiguousarray(x.transpose(0, 3, 1, 2)))
        dtype = torch.float16 if self._half else torch.float32
        out = []
        with torch.no_grad():
            for i in range(0, len(x), self.settings.batch):
                tokens = self._model(pixel_values=x[i:i + self.settings.batch].to(self._device, dtype=dtype)
                                     ).last_hidden_state.float()
                cls = torch.nn.functional.normalize(tokens[:, 0], dim=-1)
                patches = torch.nn.functional.normalize(tokens[:, 1:].mean(1), dim=-1)
                out.append(torch.cat([cls, patches], dim=-1).cpu().numpy())
        return np.concatenate(out).astype(np.float32)

    def embed(self, image_rgb: np.ndarray, boxes: np.ndarray) -> np.ndarray:
        """``(N, D)`` L2-normalised embeddings of the people in ``boxes``."""
        raw = self.features(crop_people(image_rgb, boxes, self.settings.margin))
        return self.project(raw)

    def project(self, raw: np.ndarray) -> np.ndarray:
        if self._head is None:
            return normalise(raw)
        return self._head.apply(raw)

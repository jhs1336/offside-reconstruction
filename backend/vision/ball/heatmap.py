"""A small ball-only detector at full resolution: a centre heatmap network.

**Why a separate detector.** The role detector (RF-DETR) sees a 1080p frame
shrunk to 960x544, where a ball 12 px across becomes 6 px; it finds
about two thirds of the balls (docs/experiments/ball-detection.md). This
network looks for nothing but the ball, at the frame's own resolution,
and optionally at the frames before and after too: a moving ball changes
place between them while a white line, the penalty spot or a player's
sock does not move with it, and a ball blurred into a streak in one frame
is often sharper in the next.

**Network** (``BallNet``). ResNet-18 (ImageNet weights) up to its third
stage, with a small feature pyramid back to a quarter of the input
resolution, and three heads, as in CenterNet: a heatmap of ball centres,
the centre's offset within its cell, and the ball's width and height. With
``frames=3`` the three RGB frames are stacked as 9 input channels; the
first convolution starts from the ImageNet weights for the middle frame
and zero for the others, so it starts out as the single-frame network and
learns what the neighbours add.

**Output.** Peaks of the heatmap (local maxima in 3x3 cells) scoring at
least the keep threshold, most confident first, as ``x, y, width,
height, score`` in source pixels: the ball's centre, its apparent size and
the network's confidence (``detector``).

Trained by ``python -m backend.vision.ball.train``.
"""

from __future__ import annotations

import json
import threading
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[3]
MODELS_DIR = REPO_ROOT / "models" / "ball"
#: The app's ball detector, when trained.
DEFAULT_CHECKPOINT = MODELS_DIR / "ball-heatmap.pt"
STRIDE = 4
MEAN = (0.485, 0.456, 0.406)
STD = (0.229, 0.224, 0.225)
KEEP_THRESHOLD = 0.05
MAX_CANDIDATES = 20


def build_net(frames: int = 3, pretrained: bool = True):
    import torch
    from torch import nn
    import torchvision

    class BallNet(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            weights = torchvision.models.ResNet18_Weights.IMAGENET1K_V1 if pretrained else None
            r = torchvision.models.resnet18(weights=weights)
            conv = nn.Conv2d(3 * frames, 64, 7, 2, 3, bias=False)
            with torch.no_grad():
                conv.weight.zero_()
                middle = frames // 2
                conv.weight[:, 3 * middle:3 * middle + 3] = r.conv1.weight
            self.frames = frames
            self.stem = nn.Sequential(conv, r.bn1, r.relu, r.maxpool)
            self.layer1, self.layer2, self.layer3 = r.layer1, r.layer2, r.layer3
            self.lat2 = nn.Conv2d(128, 64, 1)
            self.lat3 = nn.Conv2d(256, 64, 1)
            self.smooth = nn.Sequential(nn.Conv2d(64, 64, 3, padding=1), nn.BatchNorm2d(64), nn.ReLU(inplace=True),
                                        nn.Conv2d(64, 64, 3, padding=1), nn.BatchNorm2d(64), nn.ReLU(inplace=True))

            def head(out: int, bias: float = 0.0) -> nn.Module:
                h = nn.Sequential(nn.Conv2d(64, 64, 3, padding=1), nn.ReLU(inplace=True), nn.Conv2d(64, out, 1))
                nn.init.constant_(h[-1].bias, bias)
                return h

            self.heat = head(1, -4.6)  # sigmoid(-4.6) ~ 0.01: few balls
            self.offset = head(2)
            self.size = head(2, float(np.log(14.0 / STRIDE)))

        def forward(self, x):
            import torch.nn.functional as F

            c1 = self.layer1(self.stem(x))
            c2 = self.layer2(c1)
            c3 = self.layer3(c2)
            p = self.lat3(c3)
            p = F.interpolate(p, size=c2.shape[-2:], mode="nearest") + self.lat2(c2)
            p = F.interpolate(p, size=c1.shape[-2:], mode="nearest") + c1
            p = self.smooth(p)
            return self.heat(p), self.offset(p), self.size(p)

    return BallNet()


def normalise(images: list[np.ndarray], device: str = "cpu"):
    """RGB uint8 ``(H, W, 3)`` frames -> a ``(1, 3F, H, W)`` float tensor, made
    on ``device``: a graphics card is far quicker at it than the processor."""
    import torch

    x = torch.cat([torch.from_numpy(np.array(image)).to(device).permute(2, 0, 1) for image in images]).float().div_(255)
    mean = torch.tensor(MEAN * len(images), device=device)[:, None, None]
    std = torch.tensor(STD * len(images), device=device)[:, None, None]
    return ((x - mean) / std)[None]


def decode(heat, offset, size, keep: float, top: int = MAX_CANDIDATES, scale: float = 1.0) -> np.ndarray:
    """Peaks of one heatmap ``(1, 1, h, w)`` (logits) as ``(N, 5)``
    candidates in input pixels divided by ``scale``."""
    import torch
    import torch.nn.functional as F

    prob = heat.float().sigmoid()
    peaks = (prob == F.max_pool2d(prob, 3, 1, 1)) & (prob >= keep)
    flat = (prob * peaks).flatten()
    k = min(top, int(peaks.sum()))
    if k == 0:
        return np.zeros((0, 5))
    scores, idx = torch.topk(flat, k)
    w = prob.shape[-1]
    ys, xs = (idx // w).cpu().numpy(), (idx % w).cpu().numpy()
    off = offset[0].float().cpu().numpy()
    sz = size[0].float().cpu().numpy()
    out = np.zeros((k, 5))
    out[:, 0] = (xs + off[0, ys, xs]) * STRIDE / scale
    out[:, 1] = (ys + off[1, ys, xs]) * STRIDE / scale
    out[:, 2] = np.exp(sz[0, ys, xs]) * STRIDE / scale
    out[:, 3] = np.exp(sz[1, ys, xs]) * STRIDE / scale
    out[:, 4] = scores.cpu().numpy()
    return out


class HeatmapBallDetector:
    """``BallNet`` behind the ``BallDetector`` interface. Loads lazily;
    inference is serialised."""

    def __init__(self, checkpoint: Path | str | None = None, device: str | None = None,
                 scale: float | None = None, keep_threshold: float = KEEP_THRESHOLD) -> None:
        self.checkpoint = Path(checkpoint) if checkpoint else DEFAULT_CHECKPOINT
        self._device_name = device
        self._scale = scale
        self.keep_threshold = keep_threshold
        self._net = None
        #: The last frames as the network takes them: each is looked at three
        #: times, as the one before, the one itself and the one after.
        self._ready: list[tuple[np.ndarray, object]] = []
        self._record: dict = {}
        self._lock = threading.Lock()

    @property
    def temporal(self) -> bool:
        self.load()
        return self._net.frames > 1

    @property
    def record(self) -> dict:
        self.load()
        return self._record

    def load(self) -> None:
        with self._lock:
            if self._net is not None:
                return
            import torch

            from ..detection.detector import pick_device

            if not self.checkpoint.is_file():
                raise FileNotFoundError(f"Ball detector weights not found: {self.checkpoint}")
            state = torch.load(self.checkpoint, map_location="cpu", weights_only=False)
            record_path = self.checkpoint.with_suffix(".json")
            self._record = json.loads(record_path.read_text(encoding="utf-8")) if record_path.is_file() else {}
            net = build_net(int(state["frames"]), pretrained=False)
            net.load_state_dict(state["model"])
            self._device = pick_device(self._device_name)
            self._net = net.to(self._device).eval()
            if self._scale is None:
                self._scale = float(state.get("scale", 1.0))

    def info(self) -> dict:
        self.load()
        return {"name": "ball-heatmap", "weights": self.checkpoint.name, "frames": self._net.frames,
                "scale": self._scale, "keep_threshold": self.keep_threshold,
                "threshold": self._record.get("threshold"), "trained_on": self._record.get("trained_on"),
                "device": self._device}

    def _prepared(self, image: np.ndarray):
        for held, x in self._ready:
            if held is image:
                return x
        x = normalise([image], self._device)
        self._ready.append((image, x))
        return x

    def detect(self, image_rgb: np.ndarray, previous: np.ndarray | None = None,
               following: np.ndarray | None = None) -> np.ndarray:
        import cv2
        import torch
        import torch.nn.functional as F

        self.load()
        if self._net.frames == 3:
            images = [previous if previous is not None else image_rgb, image_rgb,
                      following if following is not None else image_rgb]
        else:
            images = [image_rgb]
        if self._scale != 1.0:
            images = [cv2.resize(im, None, fx=self._scale, fy=self._scale, interpolation=cv2.INTER_AREA)
                      for im in images]
        with self._lock, torch.no_grad():
            x = torch.cat([self._prepared(image) for image in images], dim=1)
            del self._ready[:-3]
            h, w = x.shape[-2:]
            ph, pw = (-h) % 32, (-w) % 32
            x = F.pad(x, (0, pw, 0, ph))
            with torch.autocast(device_type=self._device.split(":")[0], dtype=torch.bfloat16,
                                enabled=self._device != "cpu"):
                heat, offset, size = self._net(x)
            found = decode(heat, offset, size, self.keep_threshold, scale=self._scale)
        height, width = image_rgb.shape[:2]
        inside = (found[:, 0] >= 0) & (found[:, 0] <= width) & (found[:, 1] >= 0) & (found[:, 1] <= height)
        return found[inside]

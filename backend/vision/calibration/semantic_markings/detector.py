"""Run a trained checkpoint on frames, and match its output to the template.

Checkpoints are plain ``torch.save`` dictionaries holding only tensors and
primitive values, so they load with ``weights_only=True``. Weights are not
committed; train one with ``python -m backend.vision.calibration.semantic_markings train``.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import fields
from pathlib import Path

import cv2
import numpy as np
import torch

from ..models import CalibrationFit, Correspondence, PitchDimensions
from ..pitch_model import DEFAULT_PITCH, landmark_map
from ..solver import solve
from .classes import KEYPOINT_IDS, LINE_BY_ID, LINE_IDS, line_pitch_points
from .dataset import SampleGeometry
from .decode import DecodeSettings, decode
from .models import SemanticDetection
from .network import SemanticMarkingNet, normalise

REPO_ROOT = Path(__file__).resolve().parents[4]
DEFAULT_CHECKPOINT = REPO_ROOT / "models" / "semantic_markings" / "semantic_markings.pt"
CHECKPOINT_FORMAT = "semantic_markings/1"


def pick_device(name: str | None = None) -> torch.device:
    """``name`` if given, else CUDA, then Intel XPU, then CPU."""
    if name:
        return torch.device(name)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if hasattr(torch, "xpu") and torch.xpu.is_available():
        return torch.device("xpu")
    return torch.device("cpu")


def build_network(config: dict, pretrained: bool = False) -> SemanticMarkingNet:
    return SemanticMarkingNet(len(LINE_IDS), len(KEYPOINT_IDS), config["backbone"], pretrained=pretrained,
                              context_layers=config["context_layers"])


def save_checkpoint(path: Path, net: torch.nn.Module, config: dict, extra: dict | None = None) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    state = {k: v.detach().cpu() for k, v in net.state_dict().items()}
    payload = {"format": CHECKPOINT_FORMAT, "config": config, "line_ids": list(LINE_IDS),
               "keypoint_ids": list(KEYPOINT_IDS), "state_dict": state, **(extra or {})}
    tmp = path.with_suffix(path.suffix + ".tmp")
    torch.save(payload, tmp)
    tmp.replace(path)


def load_checkpoint(path: Path, device: torch.device) -> tuple[SemanticMarkingNet, dict]:
    payload = torch.load(path, map_location="cpu", weights_only=True)
    if payload.get("format") != CHECKPOINT_FORMAT:
        raise ValueError(f"{path} is not a {CHECKPOINT_FORMAT} checkpoint")
    if tuple(payload["line_ids"]) != LINE_IDS or tuple(payload["keypoint_ids"]) != KEYPOINT_IDS:
        raise ValueError(f"{path} was trained for different classes than this code defines")
    net = build_network(payload["config"])
    net.load_state_dict(payload["state_dict"])
    return net.to(device).eval(), payload


class SemanticMarkingDetector:
    def __init__(self, checkpoint: Path = DEFAULT_CHECKPOINT, device: str | None = None,
                 settings: DecodeSettings | None = None) -> None:
        self.checkpoint = Path(checkpoint)
        if not self.checkpoint.is_file():
            raise FileNotFoundError(
                f"No checkpoint at {self.checkpoint}. Train one with "
                "`python -m backend.vision.calibration.semantic_markings train`."
            )
        self.device = pick_device(device)
        self.net, payload = load_checkpoint(self.checkpoint, self.device)
        config = payload["config"]
        self.geometry = SampleGeometry(input_width=config["input_width"], stride=config["stride"])
        known = {f.name for f in fields(DecodeSettings)}
        tuned = {k: v for k, v in payload.get("decode", {}).items() if k in known}
        self.settings = settings or DecodeSettings(**tuned)
        self.training = payload.get("training", {})

    def _autocast(self):
        enabled = self.device.type in ("cuda", "xpu")
        return torch.autocast(self.device.type, dtype=torch.bfloat16, enabled=enabled)

    def heatmaps(self, images: Sequence[np.ndarray]) -> list[tuple[np.ndarray, tuple[float, float]]]:
        """Probabilities ``(lines + keypoints, h, w)`` for same-sized BGR
        uint8 frames, each with the scale from heatmap to source pixels."""
        h, w = images[0].shape[:2]
        for image in images:
            if image.dtype != np.uint8 or image.ndim != 3 or image.shape[2] != 3 or image.shape[:2] != (h, w):
                raise ValueError("Expected same-sized uint8 BGR images of shape (h, w, 3).")
        size = self.geometry.input_size(w, h)
        batch = np.stack([cv2.resize(im, size, interpolation=cv2.INTER_AREA)[..., ::-1].transpose(2, 0, 1)
                          for im in images])
        x = normalise(torch.from_numpy(np.ascontiguousarray(batch)).to(self.device))
        with torch.no_grad(), self._autocast():
            probs = torch.sigmoid(self.net(x).float()).cpu().numpy()
        stride = self.geometry.stride
        scale = (stride * w / size[0], stride * h / size[1])
        return [(p, scale) for p in probs]

    def detect(self, image: np.ndarray) -> SemanticDetection:
        return self.detect_batch([image])[0]

    def detect_batch(self, images: Sequence[np.ndarray]) -> list[SemanticDetection]:
        h, w = images[0].shape[:2]
        return [self.decode(probs, scale, w, h) for probs, scale in self.heatmaps(images)]

    def decode(self, probs: np.ndarray, scale: tuple[float, float], width: int, height: int) -> SemanticDetection:
        """Detection from one frame's :meth:`heatmaps` output."""
        iw, ih = self.geometry.input_size(width, height)
        keypoints, lines = decode(probs, scale, self.settings, frame=(width, height))
        warnings = []
        if len(keypoints) < 4:
            warnings.append(f"Only {len(keypoints)} landmarks found; a homography needs at least 4.")
        return SemanticDetection(model=self.checkpoint.name, image_width=width, image_height=height,
                                 input_width=iw, input_height=ih, keypoints=keypoints, lines=lines,
                                 warnings=warnings)


#: Line crossings used as extra correspondences must meet at least this
#: steeply in the image and lie within this many frame sizes of the frame.
CROSSING_MIN_ANGLE_DEG = 20.0
CROSSING_MAX_OUTSIDE = 0.5


def _line_through(points) -> tuple[np.ndarray, np.ndarray]:
    a, b = np.asarray(points[0], dtype=float), np.asarray(points[-1], dtype=float)
    return a, (b - a) / max(float(np.hypot(*(b - a))), 1e-12)


def _cross(a: np.ndarray, d: np.ndarray, b: np.ndarray, e: np.ndarray) -> np.ndarray | None:
    det = d[0] * e[1] - d[1] * e[0]
    if abs(det) < 1e-12:
        return None
    w = b - a
    return a + d * (w[0] * e[1] - w[1] * e[0]) / det


def line_crossings(detection: SemanticDetection, dimensions: PitchDimensions = DEFAULT_PITCH,
                   min_confidence: float = 0.0) -> list[Correspondence]:
    """Correspondences where two detected straight markings cross.

    Lines meet in the image where their template lines meet on the pitch,
    whether or not anything is painted there and even outside the frame, so
    every pair of non-parallel template lines gives a point. Crossings that
    are already detected landmarks are left to the keypoints. IDs are
    ``"cross:<line>+<line>"``.
    """
    w, h = detection.image_width, detection.image_height
    margin_u, margin_v = CROSSING_MAX_OUTSIDE * w, CROSSING_MAX_OUTSIDE * h
    min_sin = np.sin(np.radians(CROSSING_MIN_ANGLE_DEG))
    found = {k.landmark_id for k in detection.keypoints if k.confidence >= min_confidence}
    landmarks = {(round(lm.x, 6), round(lm.z, 6)): lm.id for lm in landmark_map(dimensions).values()}
    straight = [ln for ln in detection.lines if ln.kind == "straight" and ln.confidence >= min_confidence]
    out = []
    for i, a in enumerate(straight):
        for b in straight[i + 1:]:
            pa = line_pitch_points(LINE_BY_ID[a.class_id], dimensions)
            pb = line_pitch_points(LINE_BY_ID[b.class_id], dimensions)
            pitch = _cross(*_line_through(pa), *_line_through(pb))
            (ia, da), (ib, db) = _line_through(a.points), _line_through(b.points)
            if pitch is None or abs(da[0] * db[1] - da[1] * db[0]) < min_sin:
                continue
            image = _cross(ia, da, ib, db)
            if image is None or not (-margin_u <= image[0] <= w + margin_u and -margin_v <= image[1] <= h + margin_v):
                continue
            if landmarks.get((round(pitch[0], 6), round(pitch[1], 6))) in found:
                continue
            out.append(Correspondence(landmark_id=f"cross:{a.class_id}+{b.class_id}", u=float(image[0]),
                                      v=float(image[1]), x=float(pitch[0]), z=float(pitch[1])))
    return out


def correspondences(detection: SemanticDetection, dimensions: PitchDimensions = DEFAULT_PITCH,
                    min_confidence: float = 0.0, use_lines: bool = False) -> list[Correspondence]:
    """The detected landmarks as image-to-template correspondences, plus
    the crossings of detected lines when ``use_lines`` is set."""
    template = landmark_map(dimensions)
    out = [
        Correspondence(landmark_id=k.landmark_id, u=k.u, v=k.v, x=template[k.landmark_id].x,
                       z=template[k.landmark_id].z)
        for k in detection.keypoints
        if k.confidence >= min_confidence
    ]
    if use_lines:
        out += line_crossings(detection, dimensions, min_confidence)
    return out


def calibrate(detection: SemanticDetection, dimensions: PitchDimensions = DEFAULT_PITCH,
              min_confidence: float = 0.0, use_lines: bool = False) -> CalibrationFit:
    """Fit the homography from the detections with the manual-calibration solver."""
    return solve(correspondences(detection, dimensions, min_confidence, use_lines), detection.image_width,
                 detection.image_height, dimensions)

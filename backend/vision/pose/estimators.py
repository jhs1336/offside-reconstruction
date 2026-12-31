"""Top-down 2D pose models: each person's box in, their keypoints out.

Two families, both run on a crop of each box (padded by a quarter and
widened to the network's aspect ratio):

- **heatmap** models (ViTPose, ViTPose++ and SynthPose, through
  ``transformers``): one heatmap per keypoint, its peak refined to a
  fraction of a cell with DARK (``ground_positions.pose.decode_heatmaps``);
  confidence is the peak's height. Half precision on a GPU.
- **SimCC** models (RTMPose and RTMW, exported to ONNX by OpenMMLab and run
  with ONNX Runtime): one 1D distribution per keypoint and axis, at twice
  the input's resolution; the keypoint is the two arg-maxes and its
  confidence the smaller of the two peaks, as MMPose decodes them. On CUDA
  or DirectML (any Windows GPU) when available: which of them there is
  depends on the ONNX Runtime package installed (pyproject.toml).

``MODELS`` lists the models compared in docs/experiments/pose-2d.md; each
gives its own keypoints (``PoseModelSpec.keypoints``), which
``landmarks.to_landmarks`` maps to the canonical landmarks.
"""

from __future__ import annotations

import json
import time
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from .landmarks import FORMAT_SIZE, LANDMARKS, KeypointFormat, native_flip_index, to_landmarks
from .models import LandmarkModelInfo

REPO_ROOT = Path(__file__).resolve().parents[3]
MODELS_DIR = REPO_ROOT / "models" / "pose"


@dataclass(frozen=True)
class PoseModelSpec:
    name: str
    family: str  # "heatmap" or "simcc"
    #: Hugging Face repo (heatmap) or the folder under ``models/pose`` (SimCC).
    weights: str
    keypoints: KeypointFormat
    #: Network input (width, height).
    input_size: tuple[int, int]
    licence: str
    trained_on: str
    #: ViTPose++ expert (``dataset_index``): 0 is COCO.
    dataset_index: int | None = None
    #: Where the ONNX file can be downloaded from (SimCC).
    source: str | None = None
    #: Confidence at or above which a landmark counts as seen
    #: (``pose_benchmark.confidence_threshold``: 95% of seen COCO-WholeBody
    #: landmarks at 100 px within 10% of the height).
    confidence_threshold: float = 0.5


_RTM = "https://huggingface.co/Tau-J/RTMPose/resolve/main/"
_RTMPOSE_L = "rtmpose-l_simcc-body7_pt-body7-halpe26_700e-256x192-2abb7558_20230605"
_RTMPOSE_X = "rtmpose-x_simcc-body7_pt-body7-halpe26_700e-384x288-7fb6e239_20230606"
_RTMW_X = "rtmw-x_simcc-cocktail13_pt-ucoco_270e-384x288-0949e3a9_20230925"
_SYNTH = "COCO, then synthetic people with anatomical markers"
_BODY7 = "Body7 (COCO, AIC, CrowdPose, MPII, sub-JHMDB, Halpe, PoseTrack18)"

#: Thresholds: ``pose_benchmark.confidence_threshold`` on COCO-WholeBody at
#: 100 px (docs/experiments/pose-2d.md).
MODELS: dict[str, PoseModelSpec] = {
    spec.name: spec
    for spec in (
        PoseModelSpec("synthpose-b", "heatmap", "stanfordmimi/synthpose-vitpose-base-hf", "synthpose52", (192, 256),
                      "Apache-2.0", _SYNTH, confidence_threshold=0.81),
        PoseModelSpec("synthpose-h", "heatmap", "stanfordmimi/synthpose-vitpose-huge-hf", "synthpose52", (192, 256),
                      "Apache-2.0", _SYNTH, confidence_threshold=0.80),
        PoseModelSpec("vitpose++-h", "heatmap", "usyd-community/vitpose-plus-huge", "coco17", (192, 256),
                      "Apache-2.0", "COCO, AIC, MPII, AP-10K, APT-36K, COCO-WholeBody (COCO expert)",
                      dataset_index=0, confidence_threshold=0.75),
        PoseModelSpec("rtmpose-l-halpe26", "simcc", _RTMPOSE_L, "halpe26", (192, 256), "Apache-2.0", _BODY7,
                      source=f"{_RTM}rtmposev1/onnx_sdk/{_RTMPOSE_L}.zip", confidence_threshold=0.65),
        PoseModelSpec("rtmpose-x-halpe26", "simcc", _RTMPOSE_X, "halpe26", (288, 384), "Apache-2.0", _BODY7,
                      source=f"{_RTM}rtmposev1/onnx_sdk/{_RTMPOSE_X}.zip", confidence_threshold=0.67),
        PoseModelSpec("rtmw-x", "simcc", _RTMW_X, "wholebody133", (288, 384), "Apache-2.0",
                      "Cocktail13 (COCO-WholeBody, UBody, Halpe, ...)",
                      source=f"{_RTM}rtmw/onnx_sdk/{_RTMW_X}.zip", confidence_threshold=0.63),
    )
}


def crop_geometry(box: np.ndarray, input_size: tuple[int, int], padding: float = 1.25) -> tuple[float, float, float, float]:
    """Centre and size ``(cx, cy, w, h)`` of the region cut out for a box
    ``x_min, y_min, x_max, y_max``: widened or heightened to the input's
    aspect ratio, then padded."""
    x0, y0, x1, y1 = (float(v) for v in box)
    cx, cy, w, h = (x0 + x1) / 2, (y0 + y1) / 2, max(x1 - x0, 1.0), max(y1 - y0, 1.0)
    aspect = input_size[0] / input_size[1]
    if w > aspect * h:
        h = w / aspect
    else:
        w = h * aspect
    return cx, cy, w * padding, h * padding


def _crops(image: np.ndarray, geometry: list[tuple[float, float, float, float]], input_size: tuple[int, int],
           unbiased: bool) -> np.ndarray:
    """Cut each region out of ``image``, scaled to ``input_size``.
    ``unbiased``: the region's ends land on the first and last pixel
    centres (ViTPose's convention); otherwise on the input's edges
    (MMPose's, for RTMPose)."""
    W, H = input_size
    out = []
    for cx, cy, w, h in geometry:
        if unbiased:
            sx, sy = (W - 1) / w, (H - 1) / h
            m = np.array([[sx, 0.0, sx * (w / 2 - cx)], [0.0, sy, sy * (h / 2 - cy)]], np.float32)
        else:
            sx, sy = W / w, H / h
            m = np.array([[sx, 0.0, sx * (w / 2 - cx)], [0.0, sy, sy * (h / 2 - cy)]], np.float32)
        out.append(cv2.warpAffine(image, m, (W, H), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT,
                                  borderValue=(0, 0, 0)))
    return np.stack(out)


class PoseModel:
    """A pose model, loaded on first use."""

    def __init__(self, spec: PoseModelSpec, device: str | None = None, half: bool | None = None, flip: bool = False,
                 batch: int = 32, padding: float = 1.25) -> None:
        self.spec, self.device, self.half, self.flip, self.batch, self.padding = spec, device, half, flip, batch, padding
        self.keypoint_count = FORMAT_SIZE[spec.keypoints]
        self._loaded = False

    def load(self) -> None:
        raise NotImplementedError

    def _run(self, crops: np.ndarray) -> np.ndarray:
        """Keypoints in input-crop pixels ``(N, K, 3)``."""
        raise NotImplementedError

    unbiased = False

    def estimate(self, image_rgb: np.ndarray, boxes: np.ndarray) -> np.ndarray:
        """Keypoints of the people in ``boxes`` (``(N, 4)``, ``x_min, y_min,
        x_max, y_max`` source pixels): ``(N, K, 3)`` of ``u, v, confidence``."""
        boxes = np.asarray(boxes, np.float64).reshape(-1, 4)
        if len(boxes) == 0:
            return np.zeros((0, self.keypoint_count, 3))
        self.load()
        W, H = self.spec.input_size
        geometry = [crop_geometry(b, self.spec.input_size, self.padding) for b in boxes]
        crops = _crops(image_rgb, geometry, self.spec.input_size, self.unbiased)
        out = np.concatenate([self._run(crops[i:i + self.batch]) for i in range(0, len(crops), self.batch)])
        div_w, div_h = (W - 1, H - 1) if self.unbiased else (W, H)
        for i, (cx, cy, w, h) in enumerate(geometry):
            out[i, :, 0] = out[i, :, 0] * w / div_w + cx - w / 2
            out[i, :, 1] = out[i, :, 1] * h / div_h + cy - h / 2
        return out

    def info(self) -> LandmarkModelInfo:
        self.load()
        _, sources = to_landmarks(np.zeros((0, self.keypoint_count, 3)), self.spec.keypoints)
        return LandmarkModelInfo(
            name=self.spec.name, family=self.spec.family, weights=self.spec.weights, licence=self.spec.licence,
            trained_on=self.spec.trained_on, keypoint_format=self.spec.keypoints, input_size=self.spec.input_size,
            device=self.device_name, flip_test=self.flip, landmarks=list(LANDMARKS), sources=sources,
            confidence_threshold=self.spec.confidence_threshold)

    @property
    def device_name(self) -> str:
        return getattr(self, "_device_name", str(self.device or "auto"))

    def timed(self, image_rgb: np.ndarray, boxes: np.ndarray) -> tuple[np.ndarray, float]:
        start = time.perf_counter()
        return self.estimate(image_rgb, boxes), time.perf_counter() - start


class HeatmapPoseModel(PoseModel):
    """ViTPose, ViTPose++ or SynthPose through ``transformers``."""

    unbiased = True
    MEAN = np.array([0.485, 0.456, 0.406], np.float32)
    STD = np.array([0.229, 0.224, 0.225], np.float32)

    def load(self) -> None:
        if self._loaded:
            return
        import torch
        from transformers import VitPoseForPoseEstimation

        from backend.vision.detection.detector import pick_device

        folder = MODELS_DIR / self.spec.weights.split("/")[-1]
        if not (folder / "config.json").is_file():
            from huggingface_hub import snapshot_download

            snapshot_download(self.spec.weights, local_dir=folder,
                              allow_patterns=["config.json", "model.safetensors", "preprocessor_config.json"])
        device = pick_device(self.device)
        half = self.half if self.half is not None else device != "cpu"
        model = VitPoseForPoseEstimation.from_pretrained(folder)
        names = tuple(model.config.id2label[i] for i in range(len(model.config.id2label)))
        if len(names) != self.keypoint_count:
            raise ValueError(f"{self.spec.weights} gives {len(names)} keypoints, not {self.keypoint_count}.")
        self._flip_index = list(native_flip_index(self.spec.keypoints, names))
        self._model = model.to(device, dtype=torch.float16 if half else torch.float32).eval()
        self._torch, self._device, self._dtype = torch, device, torch.float16 if half else torch.float32
        self._device_name = f"{device}{' fp16' if half else ''}"
        self._loaded = True

    def _run(self, crops: np.ndarray) -> np.ndarray:
        from backend.vision.ground_positions.pose import decode_heatmaps

        torch = self._torch
        x = (crops.astype(np.float32) / 255.0 - self.MEAN) / self.STD
        x = torch.from_numpy(x.transpose(0, 3, 1, 2).copy()).to(self._device, dtype=self._dtype)
        kwargs = {}
        if self.spec.dataset_index is not None:
            kwargs["dataset_index"] = torch.full((len(x),), self.spec.dataset_index, device=self._device)
        with torch.no_grad():
            hm = self._model(pixel_values=x, **kwargs).heatmaps.float()
            if self.flip:
                hf = self._model(pixel_values=torch.flip(x, dims=[3]), **kwargs).heatmaps.float()
                hm = (hm + torch.flip(hf, dims=[3])[:, self._flip_index]) / 2
        heatmaps = hm.cpu().numpy()
        xy, scores = decode_heatmaps(heatmaps)
        hm_h, hm_w = heatmaps.shape[2:]
        W, H = self.spec.input_size
        out = np.empty((len(crops), self.keypoint_count, 3))
        out[..., 0] = xy[..., 0] * (W - 1) / (hm_w - 1)
        out[..., 1] = xy[..., 1] * (H - 1) / (hm_h - 1)
        out[..., 2] = np.clip(scores, 0.0, 1.0)
        return out


def download_onnx(url: str, folder: Path) -> None:
    """Fetch an OpenMMLab ONNX export (a zip) and unpack it into ``folder``."""
    import shutil
    import tempfile
    import urllib.request
    import zipfile

    folder.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as tmp:
        archive = Path(tmp) / "model.zip"
        with urllib.request.urlopen(url) as response, archive.open("wb") as out:
            shutil.copyfileobj(response, out)
        with zipfile.ZipFile(archive) as z:
            for member in z.namelist():
                target = (folder / member).resolve()
                if not target.is_relative_to(folder.resolve()):
                    raise ValueError(f"{url} holds a file outside its folder: {member}")
            z.extractall(folder)


#: ONNX Runtime's way to each kind of GPU, the preferred first, and what a
#: result says it was made on.
_GPU_PROVIDERS = {"CUDAExecutionProvider": "cuda", "DmlExecutionProvider": "DirectML"}
#: The devices that can be asked for by name, and which of them serve each.
#: PyTorch calls an Intel GPU ``xpu``; ONNX Runtime reaches it through DirectML.
_PROVIDERS_FOR = {"auto": tuple(_GPU_PROVIDERS), "gpu": tuple(_GPU_PROVIDERS), "cuda": ("CUDAExecutionProvider",),
                  "dml": ("DmlExecutionProvider",), "xpu": ("DmlExecutionProvider",)}


def onnx_providers(device: str | None, available: Sequence[str]) -> list[str]:
    """What to run an ONNX model on, of what this ONNX Runtime has: the GPU
    asked for (``None``: any), then the processor."""
    wanted = _PROVIDERS_FOR.get((device or "auto").split(":")[0], ())
    return [p for p in wanted if p in available][:1] + ["CPUExecutionProvider"]


class SimccPoseModel(PoseModel):
    """RTMPose or RTMW, an OpenMMLab ONNX export, through ONNX Runtime."""

    unbiased = False

    def load(self) -> None:
        if self._loaded:
            return
        import onnxruntime as ort

        folder = MODELS_DIR / self.spec.weights
        found = sorted(folder.rglob("end2end.onnx"))
        if not found and self.spec.source:
            download_onnx(self.spec.source, folder)
            found = sorted(folder.rglob("end2end.onnx"))
        if not found:
            raise FileNotFoundError(f"No end2end.onnx under {folder}; download and unzip {self.spec.source} there.")
        pipeline = json.loads((found[0].parent / "pipeline.json").read_text(encoding="utf-8"))
        norm = next(t for t in pipeline["pipeline"]["tasks"][0]["transforms"] if t["type"] == "Normalize")
        self._mean = np.array(norm["mean"], np.float32)
        self._std = np.array(norm["std"], np.float32)
        self._to_rgb = bool(norm.get("to_rgb", False))
        providers = onnx_providers(self.device, ort.get_available_providers())
        if providers[0] == "CUDAExecutionProvider":
            # CUDA's libraries come with Python packages, where the system does not look for them.
            ort.preload_dlls()
        options = ort.SessionOptions()
        options.log_severity_level = 3
        self._session = ort.InferenceSession(str(found[0]), options, providers=providers)
        self._input = self._session.get_inputs()[0].name
        # The export's pipeline.json can carry another model's input size
        # (RTMPose-x's says 192x256); the network's own shape decides.
        shape = self._session.get_inputs()[0].shape
        if tuple(shape[2:]) != (self.spec.input_size[1], self.spec.input_size[0]):
            raise ValueError(f"{self.spec.name} takes {shape[3]}x{shape[2]}, not {self.spec.input_size}.")
        self._providers = self._session.get_providers()
        # What it runs on in the end: a GPU that cannot be used is passed over with a message in the log.
        self._device_name = _GPU_PROVIDERS.get(self._providers[0], "cpu")
        self._loaded = True

    def _run(self, crops: np.ndarray) -> np.ndarray:
        # Crops are RGB; MMPose's Normalize converts BGR to RGB when to_rgb.
        x = crops.astype(np.float32) if self._to_rgb else crops[..., ::-1].astype(np.float32)
        x = ((x - self._mean) / self._std).transpose(0, 3, 1, 2).copy()
        simcc_x, simcc_y = self._session.run(None, {self._input: x})
        ratio = simcc_x.shape[-1] / self.spec.input_size[0]
        ix, iy = simcc_x.argmax(-1), simcc_y.argmax(-1)
        vx, vy = simcc_x.max(-1), simcc_y.max(-1)
        out = np.empty((len(crops), self.keypoint_count, 3))
        out[..., 0] = ix / ratio
        out[..., 1] = iy / ratio
        out[..., 2] = np.minimum(vx, vy)
        return out


#: The app's model: within a point of RTMPose-x and two of ViTPose++-H at
#: broadcast size, every canonical landmark (feet, neck, top of the head)
#: from the network itself, the steadier feet on GSR, and three times
#: RTMPose-x's speed (docs/experiments/pose-2d.md).
DEFAULT_MODEL = "rtmpose-l-halpe26"
#: A little more accurate and more landmarks seen on GSR, a third the speed.
ACCURATE_MODEL = "rtmpose-x-halpe26"


def load_model(name: str, **kwargs) -> PoseModel:
    spec = MODELS[name]
    cls = HeatmapPoseModel if spec.family == "heatmap" else SimccPoseModel
    return cls(spec, **kwargs)

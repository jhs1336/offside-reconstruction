"""The detector interface, and its RF-DETR implementation.

Any detector takes one RGB frame at its original resolution and returns a
``FrameDetections`` in that frame's pixels. The rest of the pipeline
depends only on that contract, so RF-DETR can be swapped for another model.

``RFDetrDetector`` runs a detection network and, optionally, a separate
segmentation network for masks. Each of the network's queries is one
candidate; candidates of the same kind whose boxes overlap by IoU 0.6 or
more are merged into one detection (``duplicates``). With the role
detector, the network's roles are then checked against the kits in the
frame (``roles``): a group of people in one kit is not officials, and a
kit neither team wears is not an outfield player. With ``closer``, the frame's parts are then looked at larger, and whoever only
they show is given apart from the others. When the detection
network is itself a segmentation variant its own masks are used.
Otherwise each person or ball box is given the mask of the segmentation
network's detection of the same kind that overlaps it best (IoU at least
``mask_match_iou``); a box with no such match has no mask. PyTorch and ``rfdetr`` are imported only when a
model is first loaded.
"""

from __future__ import annotations

import hashlib
import json
import threading
import time
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from importlib import metadata
from pathlib import Path
from typing import TYPE_CHECKING, Any, Protocol

import numpy as np

from .classes import DETECTION_CLASSES, PERSON_CLASSES, ROLE_CLASSES, DetectionClass, class_map
from .closer import CloserLook, only_closer, parts_of
from .duplicates import DUPLICATE_IOU, merge_and_keep
from .masks import encode, iou, match_greedy
from .models import (
    BoundingBox,
    Detection,
    DetectorInfo,
    FrameDetections,
    ImageInfo,
    KitCheckInfo,
    ModelInfo,
)
from .roles import DEFAULT_KIT_CHECK, ROLES, KitCheckSettings, PitchFrame, check_roles

if TYPE_CHECKING:
    import supervision as sv

    from .closer import Part

REPO_ROOT = Path(__file__).resolve().parents[3]
MODELS_DIR = REPO_ROOT / "models" / "rf_detr"
#: The fine-tuned role detector, when it has been trained (see ``training``).
ROLE_CHECKPOINT = MODELS_DIR / "rf-detr-roles.pth"
#: The role detector retrained with kit recolouring on six matches
#: (``train --recolour 0.6 --extra-split valid``); preferred when installed.
ROLE_CHECKPOINT_V2 = MODELS_DIR / "rf-detr-roles-v2.pth"
#: Role checkpoints in order of preference.
ROLE_CHECKPOINTS = (ROLE_CHECKPOINT_V2, ROLE_CHECKPOINT)
#: Detections scoring below this are not kept at all. Lower than any
#: measured display threshold, so the user can still lower the threshold.
KEEP_THRESHOLD = 0.15

#: Display thresholds of the COCO-pretrained RF-DETR Medium, chosen by best
#: F1 (IoU 0.5) on SoccerNet GSR ``valid`` frames, one per second of each
#: clip: people regardless of role, and the ball.
#: See docs/experiments/player-detection.md.
PRETRAINED_THRESHOLDS = {"person": 0.36, "ball": 0.44}

NO_ROLES_WARNING = ("This model does not tell players, goalkeepers and referees apart: every person is "
                    "labelled 'person'. Install the fine-tuned role detector to get roles.")


class PlayerDetector(Protocol):
    """Finds the people and the ball in one frame. ``pitch``, for a
    calibrated frame, places image points on the pitch (used to tell
    goalkeepers from referees)."""

    def detect(self, image_rgb: np.ndarray, pitch: PitchFrame | None = None) -> FrameDetections: ...


def pick_device(name: str | None = None) -> str:
    """``name`` if given, else CUDA, then Intel XPU, then CPU."""
    if name:
        return name
    import torch

    if torch.cuda.is_available():
        return "cuda"
    if hasattr(torch, "xpu") and torch.xpu.is_available():
        return "xpu"
    return "cpu"


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


@dataclass(frozen=True)
class ModelSpec:
    """One RF-DETR network: its class (``RFDETRMedium``, ``RFDETRSegMedium``,
    ...) and weights. Without ``weights`` the COCO-pretrained checkpoint
    is downloaded into ``models/rf_detr`` on first use."""

    variant: str
    weights: Path | None = None
    #: Inference ``(height, width)``; ``None`` is the network's square size.
    #: Both must be multiples of the patch size times the window count.
    shape: tuple[int, int] | None = None

    @property
    def is_segmentation(self) -> bool:
        return self.variant.startswith("RFDETRSeg")


@dataclass(frozen=True)
class RFDetrSettings:
    detection: ModelSpec = ModelSpec("RFDETRMedium")
    #: A separate network for masks; ``None`` for none (or when
    #: ``detection`` is a segmentation variant, whose own masks are used).
    segmentation: ModelSpec | None = None
    keep_threshold: float = KEEP_THRESHOLD
    #: Same-kind boxes overlapping by at least this IoU are one detection
    #: (``duplicates``); ``None`` keeps every query (benchmark reports).
    duplicate_iou: float | None = DUPLICATE_IOU
    #: Check the network's roles against the kits in the frame (``roles``);
    #: ``None`` leaves them as they are. Applies only to a model with roles.
    kit_check: KitCheckSettings | None = DEFAULT_KIT_CHECK
    #: Look at the frame's parts again, larger, for the people missed; ``None``:
    #: once, as a whole. Not for a segmentation variant.
    closer: CloserLook | None = None
    mask_match_iou: float = 0.5
    #: False skips masks entirely (no segmentation network, no encoding),
    #: e.g. for benchmarking boxes.
    masks: bool = True
    #: At most this many detections of a class per frame (e.g. referees);
    #: the rest take their next most likely class. ``None``: no limits.
    #: Not applied together with the kit check, which replaces them.
    role_limits: dict[str, int] | None = None
    #: Display thresholds measured by experiment, per class.
    thresholds: dict[str, float] | None = None
    #: What the weights were trained on, for provenance.
    trained_on: str = "COCO-pretrained (Roboflow)"
    device: str | None = None
    extra: dict[str, Any] = field(default_factory=dict)


def role_checkpoint() -> Path | None:
    """The preferred installed role checkpoint (with its record), if any."""
    for path in ROLE_CHECKPOINTS:
        if path.is_file() and path.with_suffix(".json").is_file():
            return path
    return None


def role_settings(checkpoint: Path | None = None, device: str | None = None,
                  use_kit_check: bool | None = None) -> RFDetrSettings:
    """Settings for a fine-tuned role detector (by default the preferred
    installed one), with masks from the COCO-pretrained segmentation
    network. Its training record (beside the checkpoint) supplies the
    variant, input shape, measured thresholds and whether the kit check
    (``roles``) helps it (``kit_check``, measured with the thresholds; on
    when not recorded). The kit check replaces the per-frame role limits,
    which are used only without it."""
    checkpoint = checkpoint or role_checkpoint() or ROLE_CHECKPOINT
    record = json.loads(checkpoint.with_suffix(".json").read_text(encoding="utf-8"))
    if use_kit_check is None:
        use_kit_check = bool(record.get("kit_check", True))
    kit_check = DEFAULT_KIT_CHECK if use_kit_check else None
    return RFDetrSettings(
        detection=ModelSpec(record["variant"], checkpoint, tuple(record["shape"]) if record.get("shape") else None),
        segmentation=ModelSpec("RFDETRSegMedium"),
        thresholds=record.get("thresholds"),
        role_limits=None if kit_check is not None else record.get("role_limits"),
        kit_check=kit_check,
        closer=CloserLook(),
        trained_on=record.get("trained_on", "fine-tuned"),
        device=device,
    )


def default_settings(device: str | None = None) -> RFDetrSettings:
    """The preferred role detector when one is installed, else the
    COCO-pretrained one."""
    checkpoint = role_checkpoint()
    if checkpoint is not None:
        return role_settings(checkpoint, device=device)
    return pretrained_settings(device)


def pretrained_settings(device: str | None = None) -> RFDetrSettings:
    """RF-DETR's COCO weights: boxes from the benchmarked detection network,
    masks from the segmentation network. People only, no roles."""
    return RFDetrSettings(detection=ModelSpec("RFDETRMedium"), segmentation=ModelSpec("RFDETRSegMedium"),
                          thresholds=dict(PRETRAINED_THRESHOLDS), device=device)


class _Loaded:
    def __init__(self, spec: ModelSpec, device: str) -> None:
        import rfdetr

        cls = getattr(rfdetr, spec.variant, None)
        if cls is None or not isinstance(cls, type):
            raise ValueError(f"Unknown RF-DETR variant {spec.variant!r}.")
        if spec.weights is not None:
            if not spec.weights.is_file():
                raise FileNotFoundError(f"RF-DETR weights not found: {spec.weights}")
            self.model = cls.from_checkpoint(str(spec.weights), device=device)
            weights = spec.weights
        else:
            # Name the pretrained file the way rfdetr registers it (so it can
            # download it), but keep it in this repository's models folder.
            MODELS_DIR.mkdir(parents=True, exist_ok=True)
            weights = MODELS_DIR / _pretrained_name(cls)
            self.model = cls(pretrain_weights=str(weights), device=device)
        self.spec = spec
        self.weights = weights
        self.weights_sha256 = file_sha256(weights) if weights.is_file() else None
        self.labels = list(self.model.class_names)
        self.resolution = int(self.model.model_config.resolution)

    @property
    def input_size(self) -> tuple[int, int]:
        return self.spec.shape or (self.resolution, self.resolution)

    def predict(self, image_rgb: np.ndarray, threshold: float) -> sv.Detections:
        """RF-DETR's own post-processing (used for segmentation masks)."""
        kwargs: dict[str, Any] = {"threshold": threshold, "include_source_image": False}
        if self.spec.shape is not None:
            kwargs["shape"] = self.spec.shape
        return self.model.predict(image_rgb, **kwargs)

    def predict_queries(self, image_rgb: np.ndarray) -> tuple[np.ndarray, np.ndarray, list[str]]:
        """``predict_parts`` of the whole image."""
        height, width = image_rgb.shape[:2]
        ((boxes, scores),), names = self.predict_parts(image_rgb, [(0, 0, width, height)])
        return boxes, scores, names

    def predict_parts(self, image_rgb: np.ndarray,
                      parts: list[Part]) -> tuple[list[tuple[np.ndarray, np.ndarray]], list[str]]:
        """One prediction per query for each part of the image (all of one
        size): boxes ``(Q, 4)`` in the whole image's pixels, and
        each query's score for every model label the project has a class
        for, ``(Q, K)``; and those K labels.

        RF-DETR's post-processing instead ranks (query, class) pairs, so one
        object can come out twice with two classes; here each object is one
        query with a score per class. The input is prepared as ``predict``
        prepares it: resized without antialiasing to the input size, scaled
        to [0, 1] and normalised with the model's means and deviations.
        """
        import torch
        import torch.nn.functional as F
        from rfdetr.utilities.tensors import NestedTensor

        context = self.model._prediction_context()
        net = self.model.model.model
        net.eval()
        device = next(net.parameters()).device
        whole = torch.from_numpy(image_rgb).to(device).permute(2, 0, 1)
        x = torch.stack([whole[:, y0:y1, x0:x1] for x0, y0, x1, y1 in parts]).float().div_(255)
        x = F.interpolate(x, size=self.input_size, mode="bilinear", align_corners=False, antialias=False)
        mean = torch.tensor(context.means, device=device)[None, :, None, None]
        std = torch.tensor(context.stds, device=device)[None, :, None, None]
        x = (x - mean) / std
        mask = torch.zeros((len(parts), *self.input_size), dtype=torch.bool, device=device)
        with torch.no_grad():
            out = net(NestedTensor(x, mask))
        probabilities = out["pred_logits"].float().sigmoid().cpu().numpy()
        found = out["pred_boxes"].float().cpu().numpy()
        mapping = class_map(list(context.class_id_to_name.values()))
        slots = [(slot, name) for slot, name in sorted(context.class_id_to_name.items()) if name in mapping]
        columns, results = [slot for slot, _ in slots], []
        for (x0, y0, x1, y1), centred, p in zip(parts, found, probabilities):
            cx, cy, w, h = centred.T
            width, height = x1 - x0, y1 - y0
            boxes = np.stack([(cx - w / 2) * width + x0, (cy - h / 2) * height + y0, (cx + w / 2) * width + x0,
                              (cy + h / 2) * height + y0], axis=1)
            results.append((boxes, p[:, columns]))
        return results, [name for _, name in slots]


def _pretrained_name(cls: type) -> str:
    """The registered file name of a variant's COCO checkpoint."""
    return str(cls._model_config_class.model_fields["pretrain_weights"].default)


class RFDetrDetector:
    """RF-DETR behind the ``PlayerDetector`` interface. Loads lazily and is
    safe to call from several threads (inference is serialised)."""

    def __init__(self, settings: RFDetrSettings | None = None) -> None:
        self.settings = settings or RFDetrSettings()
        self._device: str | None = None
        self._detection: _Loaded | None = None
        self._segmentation: _Loaded | None = None
        self._lock = threading.Lock()

    def load(self) -> None:
        with self._lock:
            self._load()

    def _load(self) -> None:
        if self._detection is not None:
            return
        self._device = pick_device(self.settings.device)
        detection = _Loaded(self.settings.detection, self._device)
        segmentation = None
        if (self.settings.masks and self.settings.segmentation is not None
                and not self.settings.detection.is_segmentation):
            segmentation = _Loaded(self.settings.segmentation, self._device)
        self._detection, self._segmentation = detection, segmentation

    def info(self) -> DetectorInfo:
        with self._lock:
            self._load()
            return self._info()

    def _info(self) -> DetectorInfo:
        assert self._detection is not None and self._device is not None
        models = [_model_info(self._detection, "detection", self.settings.trained_on)]
        if self._segmentation is not None:
            models.append(_model_info(self._segmentation, "segmentation", "COCO-pretrained (Roboflow)"))
        produced = sorted(set(class_map(self._detection.labels).values()), key=DETECTION_CLASSES.index)
        try:
            version = metadata.version("rfdetr")
        except metadata.PackageNotFoundError:
            version = None
        return DetectorInfo(
            name="rf-detr", package="rfdetr", package_version=version, device=self._device, models=models,
            keep_threshold=self.settings.keep_threshold, duplicate_iou=self.settings.duplicate_iou,
            thresholds=self.settings.thresholds, classes=produced,
            closer_look=asdict(self.settings.closer) if self.settings.closer is not None else None,
        )

    def detect(self, image_rgb: np.ndarray, pitch: PitchFrame | None = None) -> FrameDetections:
        from backend.vision.video import pixel_sha256

        image_rgb = np.ascontiguousarray(image_rgb)
        if image_rgb.ndim != 3 or image_rgb.shape[2] != 3 or image_rgb.dtype != np.uint8:
            raise ValueError("Expected an 8-bit RGB image of shape (height, width, 3).")
        height, width = image_rgb.shape[:2]
        with self._lock:
            self._load()
            assert self._detection is not None
            start = time.perf_counter()
            if self._detection.spec.is_segmentation:
                found = self._detection.predict(image_rgb, self.settings.keep_threshold)
                detections = _to_detections(found, self._detection.labels, width, height,
                                            with_masks=self.settings.masks)
            else:
                boxes, scores, labels = self._detection.predict_queries(image_rgb)
                detections = query_detections(boxes, scores, labels, width, height, self.settings.keep_threshold)
            merged: list[Detection] = []
            if self.settings.duplicate_iou is not None:
                detections, merged = merge_and_keep(detections, self.settings.duplicate_iou)
                merged = [d for d in merged if d.class_name in PERSON_CLASSES]
            missed: list[Detection] = []
            if self.settings.closer is not None and not self._detection.spec.is_segmentation:
                parts = parts_of(width, height, self.settings.closer)
                found_there, labels = self._detection.predict_parts(image_rgb, parts)
                closer = [(part, query_detections(b, s, labels, width, height, self.settings.closer.score))
                          for part, (b, s) in zip(parts, found_there)]
                missed = only_closer(detections, closer, width, height, self.settings.closer, self.settings.thresholds)
            kit_info: KitCheckInfo | None = None
            has_roles = set(ROLES) <= set(class_map(self._detection.labels).values())
            if self.settings.kit_check is not None and has_roles:
                detections, kit_info = check_roles(detections, image_rgb, self.settings.kit_check, pitch)
            elif self.settings.role_limits:
                detections = apply_role_limits(detections, self.settings.role_limits)
            if self._segmentation is not None:
                masks = self._segmentation.predict(image_rgb, self.settings.keep_threshold)
                segmented = _to_detections(masks, self._segmentation.labels, width, height, with_masks=True)
                everyone = attach_masks([*detections, *missed], segmented, self.settings.mask_match_iou)
                detections, missed = everyone[:len(detections)], everyone[len(detections):]
                merged = attach_visible(merged, everyone, segmented)
            elapsed = time.perf_counter() - start
            info = self._info()
        warnings = []
        if not set(info.classes) & ROLE_CLASSES:
            warnings.append(NO_ROLES_WARNING)
        return FrameDetections(
            created_at=datetime.now(timezone.utc),
            image=ImageInfo(width=width, height=height, pixel_sha256=pixel_sha256(image_rgb)),
            detector=info, detections=_numbered(detections), closer=_numbered(missed, len(detections)),
            merged=_numbered(merged, len(detections) + len(missed)), kit_check=kit_info, warnings=warnings,
            elapsed_s=round(elapsed, 4),
        )


def _model_info(loaded: _Loaded, role: str, trained_on: str) -> ModelInfo:
    return ModelInfo(role=role, architecture=loaded.spec.variant, weights=loaded.weights.name,
                     weights_sha256=loaded.weights_sha256, trained_on=trained_on,
                     input_size=loaded.input_size, labels=loaded.labels)


def _to_detections(found: sv.Detections, labels: list[str], width: int, height: int,
                   with_masks: bool) -> list[Detection]:
    """Map RF-DETR output (already in source pixels) to project detections,
    dropping labels the project has no class for."""
    mapping = class_map(labels)
    names = found.data.get("class_name")
    out = []
    for i in range(len(found)):
        label = str(names[i]) if names is not None else labels[int(found.class_id[i])]
        cls = mapping.get(label)
        if cls is None:
            continue
        x0, y0, x1, y1 = (float(v) for v in found.xyxy[i])
        x0, x1 = min(max(x0, 0.0), width), min(max(x1, 0.0), width)
        y0, y1 = min(max(y0, 0.0), height), min(max(y1, 0.0), height)
        if x1 <= x0 or y1 <= y0:
            continue
        mask = None
        if with_masks and found.mask is not None and found.mask[i].any():
            mask = encode(found.mask[i])
        out.append(Detection(
            id="", class_name=cls, confidence=float(np.clip(found.confidence[i], 0, 1)), model_label=label,
            box=BoundingBox(x_min=x0, y_min=y0, x_max=x1, y_max=y1), mask=mask,
            mask_source="same_model" if mask is not None else None,
        ))
    return out


def query_detections(boxes: np.ndarray, scores: np.ndarray, labels: list[str], width: int, height: int,
                     keep_threshold: float) -> list[Detection]:
    """Detections from per-query boxes (source pixels) and class scores
    ``(Q, K)`` over model ``labels``: each query is one detection of its
    best-scoring class, kept when that score reaches ``keep_threshold``.
    Every class's score is kept with it."""
    mapping = class_map(labels)
    classes = [mapping[name] for name in labels]
    out = []
    for q in range(len(boxes)):
        best = int(np.argmax(scores[q]))
        confidence = float(scores[q, best])
        if confidence < keep_threshold:
            continue
        x0, y0, x1, y1 = (float(v) for v in boxes[q])
        x0, x1 = min(max(x0, 0.0), width), min(max(x1, 0.0), width)
        y0, y1 = min(max(y0, 0.0), height), min(max(y1, 0.0), height)
        if x1 <= x0 or y1 <= y0:
            continue
        class_scores: dict[str, float] = {}
        for cls, value in zip(classes, scores[q]):
            class_scores[cls] = max(class_scores.get(cls, 0.0), round(float(value), 4))
        out.append(Detection(id="", class_name=classes[best], confidence=float(np.clip(confidence, 0, 1)),
                             model_label=labels[best], box=BoundingBox(x_min=x0, y_min=y0, x_max=x1, y_max=y1),
                             class_scores=class_scores))
    return out


def apply_role_limits(detections: list[Detection], limits: dict[str, int]) -> list[Detection]:
    """Keep at most ``limits[c]`` detections of class ``c`` per frame, the
    highest-scoring ones; each other one takes its next most likely class
    of the same kind among those not already full (by ``class_scores``; a
    detection without them is left as it is). ``role_limited_from``
    records the change.

    A moved detection keeps its confidence: the model was that sure there is
    someone there, and only the role was changed, by the limit rather than
    the model. Its ``class_scores`` still show how the model scored each
    role."""
    out = list(detections)
    counts: dict[str, int] = {}
    for i in sorted(range(len(out)), key=lambda k: -out[k].confidence):
        d = out[i]
        if d.class_name not in limits or counts.get(d.class_name, 0) < limits[d.class_name]:
            counts[d.class_name] = counts.get(d.class_name, 0) + 1
            continue
        if not d.class_scores:
            continue
        options = sorted(((score, cls) for cls, score in d.class_scores.items()
                          if cls != d.class_name and _kind(cls) == _kind(d.class_name)
                          and counts.get(cls, 0) < limits.get(cls, len(out) + 1)), reverse=True)
        if not options:
            continue
        cls = options[0][1]
        counts[cls] = counts.get(cls, 0) + 1
        out[i] = d.model_copy(update={"class_name": cls, "role_limited_from": d.class_name})
    return out


def _kind(cls: DetectionClass) -> str:
    return "person" if cls in PERSON_CLASSES else cls


def attach_masks(detections: list[Detection], segmented: list[Detection], minimum_iou: float) -> list[Detection]:
    """Give each detection the mask of the best-overlapping segmented
    detection of the same kind (person or ball), one to one."""
    out = list(detections)
    for kind in ("person", "ball"):
        rows = [i for i, d in enumerate(out) if _kind(d.class_name) == kind]
        cols = [j for j, s in enumerate(segmented) if _kind(s.class_name) == kind and s.mask is not None]
        if not rows or not cols:
            continue
        overlap = iou(np.array([out[i].box.as_list() for i in rows]),
                      np.array([segmented[j].box.as_list() for j in cols]))
        for r, c in match_greedy(overlap, minimum_iou):
            out[rows[r]] = out[rows[r]].model_copy(update={
                "mask": segmented[cols[c]].mask, "mask_source": "matched_segmentation",
                "mask_match_iou": round(float(overlap[r, c]), 4),
            })
    return out


#: Someone behind another person: a mask nobody has is theirs when at least this
#: share of its box is in theirs, and it reaches this near their head (in heights
#: of their box).
VISIBLE_INSIDE, VISIBLE_HEAD = 0.8, 0.1
#: Masks scoring below this are not given to anyone that way.
SEGMENTED_FROM = 0.3


def attach_visible(merged: list[Detection], shown: list[Detection], segmented: list[Detection]) -> list[Detection]:
    """Give the people ``merged`` into others the masks those (``shown``) did not
    take. Their box is of the whole person and the mask of what is seen of them,
    from the head down, so the two overlap less than ``attach_masks`` asks for."""
    given = {id(d.mask) for d in shown if d.mask is not None}
    people = [s for s in segmented if s.mask is not None and s.class_name in PERSON_CLASSES]
    taken = np.array([s.box.as_list() for s in people if id(s.mask) in given]).reshape(-1, 4)
    # Someone shown may have been segmented twice: that is their mask again.
    free = [s for s in people if id(s.mask) not in given and s.confidence >= SEGMENTED_FROM
            and not (len(taken) and iou(np.array([s.box.as_list()]), taken).max() >= DUPLICATE_IOU)]
    if not merged or not free:
        return list(merged)
    a, b = (np.array([d.box.as_list() for d in side]) for side in (merged, free))
    wide = np.clip(np.minimum(a[:, None, 2], b[None, :, 2]) - np.maximum(a[:, None, 0], b[None, :, 0]), 0, None)
    tall = np.clip(np.minimum(a[:, None, 3], b[None, :, 3]) - np.maximum(a[:, None, 1], b[None, :, 1]), 0, None)
    inside = wide * tall / np.maximum((b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1]), 1e-9)
    head = np.abs(a[:, None, 1] - b[None, :, 1]) <= VISIBLE_HEAD * (a[:, 3] - a[:, 1])[:, None]
    overlap = np.where((inside >= VISIBLE_INSIDE) & head, iou(a, b), 0.0)
    out = list(merged)
    for r, c in match_greedy(overlap, 1e-6):
        out[r] = out[r].model_copy(update={"mask": free[c].mask, "mask_source": "matched_segmentation",
                                           "mask_match_iou": round(float(overlap[r, c]), 4)})
    return out


def _numbered(detections: list[Detection], first: int = 0) -> list[Detection]:
    ordered = sorted(detections, key=lambda d: -d.confidence)
    width = max(3, len(str(first + len(ordered))))
    return [d.model_copy(update={"id": f"det_{i:0{width}d}"}) for i, d in enumerate(ordered, start=first)]

"""The models as the app runs them: asked the same thing twice, they run once.

Each class here stands in front of a model with the interface of that model.
It works out what the answer would be made from, looks in the cache
(``stage_cache``), and loads and runs the model only for what is not there.

| Stage in the cache | One entry is | Made again when these change |
|---|---|---|
| ``people`` | a frame's people and ball | the picture, the detector |
| ``ball`` | a frame's ball candidates | the picture or the ones beside it, the detector |
| ``keypoints`` | the keypoints of a frame's boxes | the picture, the boxes, the network |
| ``landmarks`` | the same, by the landmark model | the picture, the boxes, the model |
| ``looks`` | the embeddings of a frame's boxes | the picture, the boxes, the network |
| ``lines`` | the painted lines found in a frame | the picture, the line colours, the network |
| ``motion`` | how the camera moved through a stretch | the video, the stretch |
| ``body`` | one person's 3D body | the picture, their box, mask and landmarks, the camera's lens |
| ``fit`` | one person's body fitted to the pitch | that body, the camera, where they stand, their role |
| ``skeletons`` | bodies by the other two methods | everything they are made from |

"The detector" (network, model) means its weights, its settings and the code
that runs it. The device is not part of it: a result made on the GPU is used
on the CPU too, and says where it was made.

So a player's team or name, the attack, the ball and the offside line change
no key. A corrected role changes one person's ``fit``. A corrected pitch
changes the ``body`` and ``fit`` entries, but nothing that was found in the
video.
"""

from __future__ import annotations

import json
import logging
from collections.abc import Callable, Sequence
from dataclasses import fields, replace
from functools import lru_cache
from importlib import metadata
from typing import Any

import numpy as np
from pydantic import BaseModel

from .stage_cache import StageCache, digest, file_version, pack, pixels, source_version, unpack

log = logging.getLogger(__name__)


def key_of(*parts: Any) -> str | None:
    """The key of these inputs; ``None`` when they hold something that cannot
    be told apart, and the work is then done every time."""
    try:
        return digest(*parts)
    except TypeError as exc:
        log.warning("Not cached: %s", exc)
        return None


def _package(name: str) -> str | None:
    try:
        return metadata.version(name)
    except metadata.PackageNotFoundError:
        return None


def of_model(model: type[BaseModel]) -> tuple[Callable[[BaseModel], bytes], Callable[[bytes], Any]]:
    """How a pydantic result is kept."""
    return (lambda value: pack(value.model_dump(mode="json")),
            lambda data: model.model_validate(unpack(data)[0]))


def _array(value: np.ndarray) -> bytes:
    return pack(arrays={"value": value})


def _to_array(data: bytes) -> np.ndarray:
    return unpack(data)[1]["value"]


# --- which model this is ---------------------------------------------------------------


@lru_cache(maxsize=64)
def weights_version(path) -> tuple[str, int, int] | None:
    """Which weights these are, as they were when first asked about. A loaded
    model does not notice that its file was replaced, so neither may its key:
    what the old one finds would be kept as the new one's. After training a
    model again, restart the backend."""
    return file_version(path)


def people_detector_key(settings) -> str | None:
    """Of an RF-DETR detector with these settings (``detection.RFDetrSettings``)."""
    from backend.vision.detection.detector import MODELS_DIR

    def weights(spec):
        if spec is None:
            return None
        # Without weights of its own: the package's, downloaded into the folder.
        return weights_version(spec.weights) if spec.weights is not None else spec.variant

    d = "backend/vision/detection/"
    return key_of("rf-detr", _package("rfdetr"), replace(settings, device=None), str(MODELS_DIR),
                  weights(settings.detection), weights(settings.segmentation),
                  source_version(*(d + n for n in ("detector.py", "closer.py", "duplicates.py", "masks.py", "classes.py", "roles.py",
                                                   "kit.py", "models.py"))))


def ball_detector_key(detector) -> str | None:
    """Of a loaded ball detector."""
    info = {k: v for k, v in detector.info().items() if k != "device"}
    weights = getattr(detector, "checkpoint", None) or getattr(getattr(detector, "settings", None), "weights", None)
    return key_of("ball", type(detector).__name__, info, weights_version(weights) if weights else None,
                  source_version("backend/vision/ball/detector.py", "backend/vision/ball/heatmap.py"))


def keypoint_network_key(network) -> str | None:
    """Of a ground-position network (``ground_positions.networks.PoseNetwork``)."""
    from backend.vision.ground_positions.pose import PoseSettings
    from backend.vision.ground_positions.pose import MODELS_DIR as SYNTHPOSE_DIR
    from backend.vision.pose.estimators import MODELS

    g = "backend/vision/ground_positions/"
    source = source_version(g + "networks.py", g + "pose.py", g + "skeleton.py", "backend/vision/pose/estimators.py",
                            "backend/vision/pose/landmarks.py")
    spec = MODELS.get(network.name)
    if spec is not None and spec.family == "simcc":
        return key_of("keypoints", network.name, spec, _landmark_weights(spec), source)
    settings = replace(PoseSettings(), device=None)
    return key_of("keypoints", network.name, settings,
                  weights_version(SYNTHPOSE_DIR / settings.repo.split("/")[-1] / "model.safetensors"), source)


def _landmark_weights(spec) -> list:
    from backend.vision.pose.estimators import MODELS_DIR

    if spec.family == "heatmap":
        return [weights_version(MODELS_DIR / spec.weights.split("/")[-1] / "model.safetensors")]
    return [weights_version(p) for p in sorted((MODELS_DIR / spec.weights).rglob("end2end.onnx"))]


def landmark_model_key(spec) -> str | None:
    """Of a 2D landmark model (``pose.estimators.PoseModelSpec``)."""
    return key_of("landmarks", spec, _landmark_weights(spec),
                  source_version("backend/vision/pose/estimators.py", "backend/vision/pose/landmarks.py",
                                 "backend/vision/ground_positions/pose.py"))


def embedder_key(settings) -> str | None:
    """Of the appearance embedder (``tracking.appearance.AppearanceSettings``)."""
    from backend.vision.tracking.appearance import MODELS_DIR

    return key_of("looks", replace(settings, device=None, head=None),
                  weights_version(MODELS_DIR / settings.repo.split("/")[-1] / "model.safetensors"),
                  weights_version(settings.head) if settings.head is not None else None,
                  source_version("backend/vision/tracking/appearance.py", "backend/vision/tracking/reid_head.py"))


def line_detector_key(checkpoint) -> str | None:
    """Of the two detectors behind the automatic calibration."""
    c = "backend/vision/calibration/"
    return key_of("lines", weights_version(checkpoint), source_version(
        c + "hybrid_calibration/calibrator.py", c + "hybrid_calibration/evidence.py", c + "semantic_markings/detector.py",
        c + "semantic_markings/decode.py", c + "semantic_markings/network.py", c + "semantic_markings/models.py",
        c + "semantic_markings/classes.py", c + "marking_detection"))


def body_model_key(variant: str) -> str | None:
    """Of a SAM 3D Body checkpoint: which download of it is installed."""
    from backend.vision.reconstruction.sam3d import VARIANTS

    snapshot = None
    try:
        from huggingface_hub import try_to_load_from_cache

        found = try_to_load_from_cache(VARIANTS[variant], "model.ckpt")
        snapshot = found if isinstance(found, str) else None
    except ImportError:
        pass
    return key_of("body", variant, snapshot, source_version("backend/vision/reconstruction/sam3d.py",
                                                            "backend/vision/reconstruction/prompts.py",
                                                            "third_party/sam_3d_body"))


# --- in front of the models ------------------------------------------------------------


class CachedPeople:
    """A people detector (``detection.PlayerDetector``)."""

    def __init__(self, cache: StageCache, key: str, load: Callable[[], Any], uses_pitch: bool = False) -> None:
        """``load`` gives the detector, ready to run. ``uses_pitch``: where a
        person stands on the pitch changes its answer (the kit check)."""
        self._cache, self._key, self._load, self._uses_pitch = cache, key, load, uses_pitch

    def detect(self, image_rgb: np.ndarray, pitch=None):
        from backend.vision.detection import FrameDetections

        # The pitch comes as a function, which has no key.
        key = None if pitch is not None and self._uses_pitch else digest(self._key, pixels(image_rgb))
        return self._cache.through("people", key, lambda: self._load().detect(image_rgb, pitch=pitch),
                                   *of_model(FrameDetections))


class CachedBall:
    """A loaded ball detector (``ball.detector.BallDetector``)."""

    def __init__(self, cache: StageCache, key: str, detector) -> None:
        self._cache, self._key, self._detector = cache, key, detector
        self.temporal = bool(getattr(detector, "temporal", False))

    def info(self) -> dict:
        return self._detector.info()

    def detect(self, image_rgb: np.ndarray, previous: np.ndarray | None = None,
               following: np.ndarray | None = None) -> np.ndarray:
        beside = [None if im is None else pixels(im) for im in (previous, following)] if self.temporal else []
        return self._cache.through("ball", digest(self._key, pixels(image_rgb), beside),
                                   lambda: self._detector.detect(image_rgb, previous, following), _array, _to_array)


class _CachedPoints:
    """What the two kinds of keypoint model have in common."""

    stage: str

    def __init__(self, cache: StageCache, key: str, load: Callable[[], Any]) -> None:
        self._cache, self._key, self._load = cache, key, load

    def load(self) -> None:
        """Load the model now, to know that it can run."""
        self._load()

    def estimate(self, image_rgb: np.ndarray, boxes: np.ndarray) -> np.ndarray:
        boxes = np.asarray(boxes, np.float64).reshape(-1, 4)
        return self._cache.through(self.stage, digest(self._key, pixels(image_rgb), boxes),
                                   lambda: self._load().estimate(image_rgb, boxes), _array, _to_array)

    def _about(self, model: type[BaseModel], read: Callable[[], BaseModel]):
        """What the model says of itself, without loading it."""
        return self._cache.through(self.stage, digest(self._key, "about"), read, *of_model(model))


class CachedKeypoints(_CachedPoints):
    """A ground-position network (``ground_positions.PoseEstimator``)."""

    stage = "keypoints"

    @property
    def info(self):
        from backend.vision.ground_positions.models import PoseModelInfo

        return self._about(PoseModelInfo, lambda: self._load().info)


class CachedLandmarks(_CachedPoints):
    """A 2D landmark model (``pose.estimators.PoseModel``)."""

    stage = "landmarks"

    def __init__(self, cache: StageCache, key: str, load: Callable[[], Any], spec) -> None:
        super().__init__(cache, key, load)
        self.spec = spec

    def info(self):
        from backend.vision.pose.models import LandmarkModelInfo

        return self._about(LandmarkModelInfo, lambda: self._load().info())


def cached_looks(cache: StageCache, key: str, embed: Callable[[np.ndarray, np.ndarray], np.ndarray]):
    """The embedding function of a loaded ``tracking.appearance.Embedder``."""

    def looks(image_rgb: np.ndarray, boxes: np.ndarray) -> np.ndarray:
        boxes = np.asarray(boxes, np.float64).reshape(-1, 4)
        return cache.through("looks", digest(key, pixels(image_rgb), boxes), lambda: embed(image_rgb, boxes), _array,
                             _to_array)

    return looks


# --- lines and camera motion -----------------------------------------------------------


def _pack_lines(frame) -> bytes:
    ev = frame.evidence
    arrays = {"points": ev.points, "normals": ev.normals, "probs": ev.probs, "counts": ev.counts}
    arrays.update({n: v for n, v in (("field", frame.field), ("segments", frame.segments)) if v is not None})
    return pack({"detection": frame.detection.model_dump(mode="json"), "timings_ms": frame.timings_ms}, arrays)


def _unpack_lines(data: bytes):
    from backend.vision.calibration.hybrid_calibration.calibrator import PreparedFrame
    from backend.vision.calibration.hybrid_calibration.evidence import Evidence
    from backend.vision.calibration.semantic_markings.models import SemanticDetection

    meta, a = unpack(data)
    return PreparedFrame(SemanticDetection.model_validate(meta["detection"]),
                         Evidence(a["points"], a["normals"], a["probs"], a["counts"]), a.get("field"),
                         meta["timings_ms"], a.get("segments"))


def cached_lines(cache: StageCache, key: str | None, images: Sequence[np.ndarray],
                 prepare: Callable[[Sequence[np.ndarray]], list]) -> list:
    """``HybridCalibrator.prepare_batch`` of these frames (BGR, as the
    detectors see them); only those not looked at before are run."""
    if key is None or not cache.on:
        return prepare(images)
    keys = [digest(key, pixels(im)) for im in images]
    out = [cache.read("lines", k, _unpack_lines) for k in keys]
    missing = [i for i, frame in enumerate(out) if frame is None]
    if missing:
        for i, frame in zip(missing, prepare([images[i] for i in missing])):
            out[i] = frame
            cache.write("lines", keys[i], frame, _pack_lines)
    return out


_PAIR = ("a", "b", "homography")


def _pack_motion(scan) -> bytes:
    arrays = {"hists": np.stack(scan.hists)}
    if scan.graphics is not None:
        arrays["graphics"] = scan.graphics
    pairs = []
    for i, m in enumerate(scan.motions):
        if m is not None:
            arrays.update({f"{i}.{n}": v for n in _PAIR if (v := getattr(m, n)) is not None})
        pairs.append(None if m is None else {f.name: getattr(m, f.name) for f in fields(m) if f.name not in _PAIR})
    plain = {f.name: getattr(scan, f.name) for f in fields(scan)
             if f.name not in ("hists", "graphics", "motions", "boundaries")}
    return pack({**plain, "pairs": pairs, "boundaries": [b.model_dump(mode="json") for b in scan.boundaries]}, arrays)


def _unpack_motion(data: bytes):
    from backend.vision.calibration.camera_tracking.flow import PairMotion
    from backend.vision.calibration.camera_tracking.models import ShotBoundary
    from backend.vision.calibration.camera_tracking.pipeline import Scan

    meta, arrays = unpack(data)
    pairs, boundaries = meta.pop("pairs"), meta.pop("boundaries")
    motions = [None if p is None else PairMotion(**p, **{n: arrays.get(f"{i}.{n}") for n in _PAIR})
               for i, p in enumerate(pairs)]
    return Scan(**meta, hists=list(arrays["hists"]), graphics=arrays.get("graphics"), motions=motions,
                boundaries=[ShotBoundary.model_validate(b) for b in boundaries])


def cached_motion(cache: StageCache, video_id: str, modified_ns: int):
    """``camera_tracking.scan`` of one video: how the camera moved does not
    depend on where the pitch is, so a corrected pitch does not ask again."""
    from backend.vision.calibration.camera_tracking import pipeline

    source_key = source_version(*(f"backend/vision/calibration/camera_tracking/{n}.py"
                                  for n in ("pipeline", "flow", "graphics", "shots", "source", "models")))

    def scan(source, first: int, last: int, settings, progress=None):
        key = digest("motion", video_id, modified_ns, first, last, settings.graphics, settings.flow, settings.shots,
                     settings.repeat_difference, source_key)
        return cache.through("motion", key, lambda: pipeline.scan(source, first, last, settings, progress),
                             _pack_motion, _unpack_motion)

    return scan


# --- bodies ----------------------------------------------------------------------------

_BODY_ARRAYS = ("vertices", "keypoints", "keypoints_2d", "translation")
_FIT_ARRAYS = ("vertices", "keypoints", "start_vertices", "start_keypoints", "body_keypoints", "start_body_keypoints",
               "rotation", "move", "delta", "pivot", "body_pivot", "world_rotation")


def _pack_fields(value, arrays: tuple[str, ...]) -> bytes:
    """A dataclass of arrays and plain values."""
    return pack({f.name: getattr(value, f.name) for f in fields(value) if f.name not in arrays},
                {n: v for n in arrays if (v := getattr(value, n)) is not None})


def _unpack_body(data: bytes):
    from backend.vision.reconstruction.sam3d import BodyEstimate

    meta, a = unpack(data)
    return BodyEstimate(**{**meta, "clicks": tuple(meta["clicks"])}, **{n: a.get(n) for n in _BODY_ARRAYS})


def _unpack_fit(data: bytes):
    from backend.vision.reconstruction.hybrid.fit import PersonFit

    meta, a = unpack(data)
    return PersonFit(**meta, **{n: a[n] for n in _FIT_ARRAYS})


class CachedBodyModel:
    """A SAM 3D Body checkpoint (``sam3d.SamBodyEstimator``), one person at a
    time: when one person changed, only they are estimated. It is loaded when
    someone has to be, or has to be fitted, and not before."""

    def __init__(self, cache: StageCache, key: str, model) -> None:
        self._cache, self.key, self._model = cache, key, model
        self._about = None
        #: Called once, just before the model loads: what makes room for it.
        self.before_load: Callable[[], None] | None = None

    def _ready(self):
        room, self.before_load = self.before_load, None
        if room is not None:
            room()
        self._model.load()
        return self._model

    def load(self) -> None:
        """Not yet: it may not be needed."""

    def needs_room(self) -> bool:
        return getattr(self._model, "needs_room", bool)()

    def crowds_gpu(self) -> bool:
        return getattr(self._model, "crowds_gpu", bool)()

    def _static(self) -> tuple[Any, np.ndarray]:
        """What the model says of itself, and its meshes' faces."""
        from backend.vision.reconstruction.models import BodyModelInfo

        if self._about is None:
            def read():
                model = self._ready()
                return model.info(), model.faces

            self._about = self._cache.through(
                "body", digest(self.key, "about"), read,
                lambda v: pack(v[0].model_dump(mode="json"), {"faces": v[1]}),
                lambda data: (BodyModelInfo.model_validate((u := unpack(data))[0]), u[1]["faces"]))
        return self._about

    def info(self):
        return self._static()[0]

    @property
    def faces(self) -> np.ndarray:
        return self._static()[1]

    def estimate(self, image_rgb: np.ndarray, intrinsics: np.ndarray, requests: list, settings,
                 progress: Callable[[int, int], None] | None = None) -> list:
        seen = pixels(image_rgb)
        keys = [digest(self.key, seen, intrinsics, r, settings) for r in requests]
        out = [self._cache.read("body", k, _unpack_body) for k in keys]
        missing = [i for i, body in enumerate(out) if body is None]
        if missing:
            made = self._ready().estimate(image_rgb, intrinsics, [requests[i] for i in missing], settings, progress)
            for i, body in zip(missing, made):
                out[i] = body
                self._cache.write("body", keys[i], body, lambda b: _pack_fields(b, _BODY_ARRAYS))
        elif progress is not None:
            progress(1, 1)
        return out

    def posable(self, estimates: list):
        return self._ready().posable(estimates)

    def vertex_parts(self, like: dict[str, list[float]]):
        from backend.vision.reconstruction.parts import VertexParts

        return self._cache.through(
            "body", digest(self.key, "parts", {k: len(v) for k, v in like.items()},
                           source_version("backend/vision/reconstruction/parts.py", "backend/vision/reconstruction/mhr.py")),
            lambda: self._ready().vertex_parts(like), lambda p: _pack_fields(p, ("a", "b", "t")),
            lambda data: VertexParts(**unpack(data)[1]))


class CachedFits:
    """What ``hybrid.frame.FitMemory`` asks for: fitted people."""

    def __init__(self, cache: StageCache, body_key: str) -> None:
        r = "backend/vision/reconstruction/"
        self._cache = cache
        self._key = (body_key, source_version(r + "hybrid/fit.py", r + "hybrid/hidden.py", r + "hybrid/body.py", r + "geometric/problem.py",
                                              r + "mhr.py", "backend/vision/calibration/camera_model/camera.py",
                                              "backend/vision/pose/landmarks.py"))

    def key(self, camera, settings, target, estimate, fallback) -> str:
        return digest(self._key, camera, settings, target, estimate, fallback)

    def get(self, key: str):
        return self._cache.read("fit", key, _unpack_fit)

    def put(self, key: str, fit) -> None:
        self._cache.write("fit", key, fit, lambda f: _pack_fields(f, _FIT_ARRAYS))


def cached_bodies(cache: StageCache, inputs: tuple, sources: tuple[str, ...], result: type, make: Callable[[], Any]):
    """A whole frame's bodies (``result(bodies, meshes, faces, ...)``), for the
    methods that fit everyone's frames together. ``inputs``: all they are
    made from; ``sources``: the code that makes them."""
    from pydantic import TypeAdapter

    from backend.vision.reconstruction.models import FrameReconstruction

    left_out = {f.name for f in fields(result)} & {"fits"}  # only the experiments look at the fits themselves

    def encode(r) -> bytes:
        return pack({"bodies": r.bodies.model_dump(mode="json"), "keys": [k for k, _ in r.meshes]},
                    {"faces": r.faces, **{f"mesh.{i}": v for i, (_, v) in enumerate(r.meshes)}})

    def decode(data: bytes):
        meta, a = unpack(data)
        return result(bodies=TypeAdapter(FrameReconstruction).validate_python(meta["bodies"]),
                      meshes=[(k, a[f"mesh.{i}"]) for i, k in enumerate(meta["keys"])], faces=a["faces"],
                      **{name: [] for name in left_out})

    key = key_of(inputs, source_version(*sources)) if cache.on else None
    return cache.through("skeletons", key, make, encode, decode)


def same_but_for_time(a: BaseModel, b: BaseModel) -> bool:
    """Two records hold the same, whenever, however fast and by whichever
    version of a model they were made."""
    def plain(value):
        if isinstance(value, dict):
            return {k: plain(v) for k, v in value.items() if k not in _HOW}
        return [plain(v) for v in value] if isinstance(value, list) else value

    return plain(json.loads(a.model_dump_json())) == plain(json.loads(b.model_dump_json()))


_HOW = frozenset({"created_at", "updated_at", "elapsed_s", "timings_ms", "models"})

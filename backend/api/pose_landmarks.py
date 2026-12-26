"""2D body landmark routes: each detected person's head, neck, shoulders,
elbows, wrists, hips, knees, ankles and feet in the incident frame.

- ``GET /api/pose/models`` lists the pose models that can be chosen
  (``backend.vision.pose.estimators.MODELS``), the default first;
- ``POST /api/incidents/{id}/pose-landmarks[?model=NAME]`` runs a pose
  model on every saved person detection of the incident frame and saves
  the landmarks, keyed by detection ID, each checked against its detection
  (``pose_landmarks.json``);
- ``GET`` on the same path reports whether there is a result and whether it
  is of the current detections (``FrameLandmarkStatus``).

These landmarks are what a 3D reconstruction is checked against: projected
back into the frame, its joints should land on them.
"""

from __future__ import annotations

import importlib.util
import threading

import cv2
import numpy as np
from fastapi import APIRouter, HTTPException, Request, status

from backend.vision.pose.estimators import DEFAULT_MODEL, MODELS, MODELS_DIR, PoseModel, load_model
from backend.vision.pose.frame import estimate_frame
from backend.vision.pose.landmarks import FORMAT_SIZE, LANDMARKS, to_landmarks

from .automatic_calibration import read_frame
from .cached_models import CachedLandmarks, landmark_model_key
from .incident_store import IncidentNotFoundError, IncidentStore, now_utc
from .pose_landmark_models import FrameLandmarkRecord, FrameLandmarkStatus, PoseModelEntry
from .stage_cache import NO_CACHE, StageCache

router = APIRouter(tags=["pose landmarks"])


class LandmarksUnavailable(RuntimeError):
    """The pose model cannot run here; the message is for the user."""


class LandmarkService:
    """Holds the pose models, each loaded on first use (one inference at a
    time)."""

    def __init__(self, factory=None, cache: StageCache = NO_CACHE) -> None:
        """``cache`` keeps the models' answers."""
        self._cache = cache
        self._factory = factory or load_model
        self._models: dict[str, PoseModel] = {}
        self.lock = threading.Lock()

    def release_models(self) -> list[str]:
        """Drop the loaded 2D landmark models when none is running, so another model can use
        the GPU memory; it is loaded again on next use. Returns what was
        dropped."""
        if not self.lock.acquire(blocking=False):
            return []
        try:
            names = [f"2D landmark model {n}" for n in self._models]
            self._models.clear()
            return names
        finally:
            self.lock.release()

    def model(self, name: str) -> PoseModel:
        """A model. Behind the cache it loads when it is first needed, and
        says only then when it cannot (``LandmarksUnavailable``); its ``load``
        asks now."""
        if name not in MODELS:
            raise KeyError(name)
        if self._cache.on and self._factory is load_model:
            key = landmark_model_key(MODELS[name])
            if key is not None:
                return CachedLandmarks(self._cache, key, lambda: self._loaded(name), MODELS[name])
        return self._loaded(name)

    def _loaded(self, name: str) -> PoseModel:
        if name not in self._models:
            needs = "transformers" if MODELS[name].family == "heatmap" else "onnxruntime"
            if self._factory is load_model and importlib.util.find_spec(needs) is None:
                raise LandmarksUnavailable(f"The {needs} package is not installed; run `uv sync`.")
            try:
                model = self._factory(name)
                model.load()
            except Exception as exc:  # missing download, no network
                raise LandmarksUnavailable(f"The pose model {name} could not be loaded: {exc}") from exc
            self._models[name] = model
        return self._models[name]


def _installed(name: str) -> bool:
    spec = MODELS[name]
    if spec.family == "heatmap":
        return (MODELS_DIR / spec.weights.split("/")[-1] / "config.json").is_file()
    return any((MODELS_DIR / spec.weights).rglob("end2end.onnx"))


def _store(request: Request) -> IncidentStore:
    return request.app.state.incident_store


def _get(read, incident_id: str):
    try:
        return read(incident_id)
    except (IncidentNotFoundError, ValueError):
        return None


def _known(store: IncidentStore, incident_id: str) -> None:
    try:
        store.get(incident_id)
    except IncidentNotFoundError:
        raise HTTPException(status.HTTP_404_NOT_FOUND, "Unknown incident id.") from None


def is_current(record: FrameLandmarkRecord, detections) -> bool:
    """Of these people. Landmarks are found on everyone, whoever they are: a
    role corrected since changes nothing."""
    return (record.detections_created_at == detections.created_at
            and record.pixel_sha256 == detections.frame.pixel_sha256)


@router.get("/api/pose/models")
def pose_models() -> list[PoseModelEntry]:
    names = [DEFAULT_MODEL, *(n for n in MODELS if n != DEFAULT_MODEL)]
    out = []
    for name in names:
        spec = MODELS[name]
        _, sources = to_landmarks(np.zeros((0, FORMAT_SIZE[spec.keypoints], 3)), spec.keypoints)
        out.append(PoseModelEntry(
            name=name, keypoint_format=spec.keypoints, licence=spec.licence, trained_on=spec.trained_on,
            input_size=spec.input_size, confidence_threshold=spec.confidence_threshold,
            missing=[lm for lm, s in zip(LANDMARKS, sources) if s == "missing"], default=name == DEFAULT_MODEL,
            installed=_installed(name)))
    return out


@router.post("/api/incidents/{incident_id}/pose-landmarks")
def estimate_landmarks(incident_id: str, request: Request, model: str = DEFAULT_MODEL) -> FrameLandmarkRecord:
    """Find every detected person's body landmarks in the incident frame."""
    store = _store(request)
    _known(store, incident_id)
    if model not in MODELS:
        raise HTTPException(422, f"Unknown pose model {model!r}.")
    detections = _get(store.get_detections, incident_id)
    if detections is None:
        raise HTTPException(status.HTTP_409_CONFLICT, "Detect the people in the incident frame first.")
    service: LandmarkService = request.app.state.pose_landmarks
    image = cv2.cvtColor(read_frame(store.frame_path(incident_id)), cv2.COLOR_BGR2RGB)
    try:
        with service.lock:
            result = estimate_frame(image, detections.result.detections, service.model(model))
    except LandmarksUnavailable as exc:
        raise HTTPException(status.HTTP_503_SERVICE_UNAVAILABLE, str(exc)) from None
    record = FrameLandmarkRecord(
        incident_id=incident_id, created_at=now_utc(), detections_created_at=detections.created_at,
        detections_corrected_at=detections.corrected_at, pixel_sha256=detections.frame.pixel_sha256, result=result)
    return store.save_pose_landmarks(record)


@router.get("/api/incidents/{incident_id}/pose-landmarks")
def landmarks(incident_id: str, request: Request) -> FrameLandmarkStatus:
    store = _store(request)
    _known(store, incident_id)
    record = _get(store.get_pose_landmarks, incident_id)
    if record is None:
        return FrameLandmarkStatus(state="none")
    detections = _get(store.get_detections, incident_id)
    current = detections is not None and is_current(record, detections)
    return FrameLandmarkStatus(state="current" if current else "stale", record=record)

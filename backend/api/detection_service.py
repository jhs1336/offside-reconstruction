"""Runs the player/ball detector on stored incident frames.

The detector loads on the first request (or a warm-up) and stays loaded.
It is the fine-tuned role detector when its weights are installed, else
RF-DETR's COCO-pretrained weights, which find people and the ball but not
their roles (downloaded into ``models/rf_detr`` on first use). PyTorch is
imported only when the detector is first needed.
"""

from __future__ import annotations

import importlib.util
import threading
from collections.abc import Callable
from pathlib import Path

import cv2
import numpy as np

from backend.vision.calibration.hybrid_calibration.models import map_image_to_pitch
from backend.vision.detection import (
    FrameDetections,
    PitchFrame,
    PitchGeometry,
    PlayerDetector,
    RFDetrDetector,
    default_settings,
)
from backend.vision.detection.detector import role_checkpoint

from .automatic_calibration import read_frame
from .cached_models import CachedPeople, people_detector_key
from .calibration_models import CalibrationRecord
from .detection_models import DetectionStatus
from .model_use import ModelUse
from .model_versions import of_people
from .stage_cache import NO_CACHE, StageCache


class DetectionUnavailable(RuntimeError):
    """Detection cannot run here; the message is for the user."""


def pitch_frame(calibration: CalibrationRecord) -> PitchFrame:
    """Image points to pitch metres centred on the centre spot, through a
    stored calibration (its homography and lens)."""
    h = calibration.homography_pitch_to_image
    width, height = calibration.frame.width, calibration.frame.height
    d = calibration.dimensions

    def to_pitch(points: np.ndarray) -> np.ndarray:
        pitch = map_image_to_pitch(h, calibration.lens_k, width, height, np.asarray(points, np.float64))
        return pitch - np.array([d.length / 2, d.width / 2])

    return PitchFrame(to_pitch, PitchGeometry.of(d))


def _role_model_installed() -> bool:
    return role_checkpoint() is not None


def _default_factory() -> PlayerDetector:
    return RFDetrDetector(default_settings())


class DetectionService:
    def __init__(self, factory: Callable[[], PlayerDetector] | None = None,
                 roles: Callable[[], bool] | None = None, cache: StageCache = NO_CACHE) -> None:
        """``cache`` keeps what the app's own detector finds: a frame looked
        at before does not load it."""
        self._cache = cache
        self._factory = factory or _default_factory
        self._roles = roles or _role_model_installed
        self._detector: PlayerDetector | None = None
        self._lock = threading.Lock()
        self._warming = False

    def release_models(self) -> list[str]:
        """Drop the loaded detector when no detection is running, so another model can use
        the GPU memory; it is loaded again on next use. Returns what was
        dropped."""
        if self._warming or not self._lock.acquire(blocking=False):
            return []
        try:
            if self._detector is None:
                return []
            self._detector = None
            return ["people detector"]
        finally:
            self._lock.release()

    def models(self) -> list[ModelUse]:
        return of_people(default_settings()) if self._factory is _default_factory else []

    def status(self) -> DetectionStatus:
        if importlib.util.find_spec("rfdetr") is None and self._factory is _default_factory:
            return DetectionStatus(available=False, model=None, roles=False, loaded=False,
                                   message="The rfdetr package is not installed; run `uv sync`.")
        roles = self._roles()
        message = None if roles else (
            "Using RF-DETR's COCO-pretrained weights: people are found but not told apart as players, "
            "goalkeepers or referees. Train the role detector to get roles (see the README).")
        return DetectionStatus(available=True, model="roles" if roles else "pretrained", roles=roles,
                               loaded=self._detector is not None, message=message)

    def _load(self) -> PlayerDetector:
        if self._detector is None:
            status = self.status()
            if not status.available:
                raise DetectionUnavailable(status.message or "Detection is unavailable.")
            try:
                detector = self._factory()
                load = getattr(detector, "load", None)
                if load is not None:
                    load()
            except Exception as exc:  # missing download, corrupt checkpoint
                raise DetectionUnavailable(f"The detector could not be loaded: {exc}") from exc
            self._detector = detector
        return self._detector

    def warm_up(self) -> DetectionStatus:
        """Start loading the detector in the background; returns at once."""
        status = self.status()
        if status.available and self._detector is None and not self._warming:
            self._warming = True
            threading.Thread(target=self._warm, name="detection-warm-up", daemon=True).start()
        return status

    def _warm(self) -> None:
        try:
            with self._lock:
                detector = self._load()
                # The first pass on a device is much slower than later ones.
                detector.detect(np.zeros((720, 1280, 3), np.uint8))
        except Exception:  # noqa: BLE001 - a real request reports the error
            pass
        finally:
            self._warming = False

    def detect_image(self, image_rgb: np.ndarray, pitch: PitchFrame | None = None) -> FrameDetections:
        """Detect in an RGB image (a video frame that is not stored)."""
        with self._lock:
            return self._remembering().detect(image_rgb, pitch=pitch)

    def _remembering(self) -> PlayerDetector:
        """The detector, behind the cache when there is one."""
        if self._cache.on and self._factory is _default_factory and self.status().available:
            settings = default_settings()
            key = people_detector_key(settings)
            if key is not None:
                return CachedPeople(self._cache, key, self._load, uses_pitch=settings.kit_check is not None)
        return self._load()

    def detect(self, frame_path: Path, pitch: PitchFrame | None = None) -> FrameDetections:
        """Detect in a stored frame; ``pitch`` (from the frame's calibration)
        lets the detector use pitch positions to tell goalkeepers from
        referees."""
        return self.detect_image(cv2.cvtColor(read_frame(frame_path), cv2.COLOR_BGR2RGB), pitch)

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

from backend.vision.detection import (
    FrameDetections,
    PlayerDetector,
    RFDetrDetector,
    default_settings,
)
from backend.vision.detection.detector import ROLE_CHECKPOINT

from .automatic_calibration import read_frame
from .detection_models import DetectionStatus


class DetectionUnavailable(RuntimeError):
    """Detection cannot run here; the message is for the user."""


def _role_model_installed() -> bool:
    return ROLE_CHECKPOINT.is_file() and ROLE_CHECKPOINT.with_suffix(".json").is_file()


def _default_factory() -> PlayerDetector:
    return RFDetrDetector(default_settings())


class DetectionService:
    def __init__(self, factory: Callable[[], PlayerDetector] | None = None,
                 roles: Callable[[], bool] | None = None) -> None:
        self._factory = factory or _default_factory
        self._roles = roles or _role_model_installed
        self._detector: PlayerDetector | None = None
        self._lock = threading.Lock()
        self._warming = False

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

    def detect(self, frame_path: Path) -> FrameDetections:
        image = cv2.cvtColor(read_frame(frame_path), cv2.COLOR_BGR2RGB)
        with self._lock:
            detector = self._load()
            return detector.detect(image)

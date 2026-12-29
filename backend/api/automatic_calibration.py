"""Automatic calibration of stored incident frames, with the hybrid calibrator.

The semantic network loads on the first request (a few seconds) and stays
loaded. Both detectors' output for the last few frames is kept in memory, so
a user's correction refits in a fraction of a second instead of running the
detectors again, and for every frame in the cache (``stage_cache``), the
camera track's keyframes included. PyTorch is imported only when the network is first needed.

The same detections validate every calibration of the frame, manual ones
included (:meth:`AutomaticCalibrationService.detections`). Without the
model, the classical detector alone finds the lines, so a manual
calibration is still checked against the painted lines.

When the video's ground settings choose line colours, every frame is
redrawn with only those lines (``line_colours``) before either detector
sees it; the caches keep each filter's output apart.
"""

from __future__ import annotations

import threading
from collections import OrderedDict
from collections.abc import Sequence
from pathlib import Path
from typing import TYPE_CHECKING

import cv2
import numpy as np

from backend.vision.calibration import PitchDimensions
from backend.vision.calibration.hybrid_calibration.models import HybridCalibration
from backend.vision.calibration.line_colours import LineColourFilter, apply_line_colours

from .cached_models import cached_lines, line_detector_key
from .model_use import ModelUse
from .model_versions import of_lines
from .calibration_models import AutomaticCalibrationStatus, CalibrationLine, CalibrationPoint
from .media import REPO_ROOT
from .stage_cache import NO_CACHE, StageCache

if TYPE_CHECKING:
    from backend.vision.calibration.camera_model.refine import CameraPrior
    from backend.vision.calibration.validation import Detections
    from backend.vision.calibration.camera_tracking.keyframes import HybridKeyframes
    from backend.vision.calibration.hybrid_calibration import HybridCalibrator, PreparedFrame
    from backend.vision.calibration.hybrid_calibration.calibrator import ShotView

#: Frames whose detector output is kept for refitting.
CACHE_SIZE = 8
#: Where the semantic package's default checkpoint is. Restated rather than
#: imported, because that package imports PyTorch.
DEFAULT_CHECKPOINT = REPO_ROOT / "models" / "semantic_markings" / "semantic_markings.pt"


class AutomaticCalibrationUnavailable(RuntimeError):
    """The automatic calibration cannot run here; the message is for the user."""


def read_frame(path: Path) -> np.ndarray:
    """An 8-bit BGR frame from disk (also for paths OpenCV cannot open by name)."""
    image = cv2.imdecode(np.fromfile(str(path), dtype=np.uint8), cv2.IMREAD_COLOR)
    if image is None:
        raise OSError(f"Cannot read the frame image {path}.")
    return image


def detector_frame(path: Path, line_filter: LineColourFilter | None = None) -> np.ndarray:
    """The frame as the line detectors see it: only the chosen colours'
    lines, when there are any."""
    return apply_line_colours(read_frame(path), line_filter)


def _cache_key(key: str, line_filter: LineColourFilter | None) -> str:
    return key if line_filter is None else f"{key}#{line_filter.fingerprint()}"


class AutomaticCalibrationService:
    """Loads the calibrator on first use and keeps recent frames' detections."""

    def __init__(self, checkpoint: Path | None = None, device: str | None = None,
                 cache_size: int = CACHE_SIZE, cache: StageCache = NO_CACHE) -> None:
        self._cache = cache
        self.checkpoint = checkpoint or DEFAULT_CHECKPOINT
        self.device = device
        self.cache_size = cache_size
        self._calibrator: HybridCalibrator | None = None
        self._frames: OrderedDict[str, PreparedFrame] = OrderedDict()
        #: Classical-only detections, for when the model is not installed.
        self._classical: OrderedDict[str, Detections] = OrderedDict()
        # Loading and detecting are serialised: they are heavy, and two
        # requests for a new frame should not both run the detectors.
        self._lock = threading.Lock()
        self._warming = False

    def release_models(self) -> list[str]:
        """Drop the loaded pitch-marking network when it is not calibrating, so another model can use
        the GPU memory; it is loaded again on next use. Returns what was
        dropped."""
        if self._warming or not self._lock.acquire(blocking=False):
            return []
        try:
            if self._calibrator is None:
                return []
            self._calibrator = None
            return ["pitch-marking network"]
        finally:
            self._lock.release()

    def status(self) -> AutomaticCalibrationStatus:
        if self.checkpoint.is_file():
            return AutomaticCalibrationStatus(available=True, model=self.checkpoint.name)
        return AutomaticCalibrationStatus(
            available=False, model=self.checkpoint.name,
            message=("Automatic calibration needs the trained pitch-marking model, which is not installed "
                     f"(expected at {self.checkpoint}). Calibrate manually, or see the README to train it."),
        )

    def models(self) -> list[ModelUse]:
        return of_lines(self.checkpoint) if self.checkpoint.is_file() else []

    def _load(self) -> HybridCalibrator:
        if self._calibrator is None:
            status = self.status()
            if not status.available:
                raise AutomaticCalibrationUnavailable(status.message or "Automatic calibration is unavailable.")
            from backend.vision.calibration.hybrid_calibration import HybridCalibrator

            try:
                self._calibrator = HybridCalibrator(self.checkpoint, device=self.device)
            except Exception as exc:  # a corrupt or incompatible checkpoint
                raise AutomaticCalibrationUnavailable(f"The pitch-marking model could not be loaded: {exc}") from exc
            self.models()  # which it is, while its file is the one loaded
        return self._calibrator

    def warm_up(self) -> AutomaticCalibrationStatus:
        """Start loading the model in the background, so the first frame does
        not wait for it (loading and the first network pass take several
        seconds). Returns at once."""
        status = self.status()
        if status.available and self._calibrator is None and not self._warming:
            self._warming = True
            threading.Thread(target=self._warm, name="calibration-warm-up", daemon=True).start()
        return status

    def _warm(self) -> None:
        try:
            with self._lock:
                calibrator = self._load()
                # The first pass on a device is much slower than later ones.
                calibrator.detector.heatmaps([np.zeros((720, 1280, 3), np.uint8)])
        except Exception:  # noqa: BLE001 - a real request reports the error
            pass
        finally:
            self._warming = False

    def keyframe_calibrator(self, line_filter: LineColourFilter | None = None,
                            known: PitchDimensions | None = None, known_size: tuple[bool, bool] = (False, False)
                            ) -> HybridKeyframes:
        """The calibrator, loaded if need be, for calibrating a camera track's
        keyframes (through ``line_filter``, if any; with the length and/or
        width of ``known`` held where ``known_size`` says they are known for
        the video); it takes this service's lock for each batch, so tracking
        and interactive calibration take turns."""
        from backend.vision.calibration.camera_tracking.keyframes import HybridKeyframes

        with self._lock:
            calibrator = self._load()
        return HybridKeyframes(calibrator, lock=self._lock, line_colours=line_filter, known=known,
                               known_size=known_size, prepare=self._lines if self._cache.on else None)

    def _lines(self, images: Sequence[np.ndarray]) -> list[PreparedFrame]:
        """The detectors' output for frames as they see them, from the cache
        where they were seen before. The caller holds the lock."""
        def run(new: Sequence[np.ndarray]) -> list[PreparedFrame]:
            calibrator = self._load()
            return [calibrator.prepare(new[0])] if len(new) == 1 else calibrator.prepare_batch(new)

        return cached_lines(self._cache, line_detector_key(self.checkpoint), images, run)

    def prepare(self, key: str, frame_path: Path, line_filter: LineColourFilter | None = None) -> PreparedFrame:
        """Both detectors' output for a frame, from the cache when present."""
        key = _cache_key(key, line_filter)
        with self._lock:
            if not self.status().available:
                self._load()  # says why
            frame = self._frames.get(key)
            if frame is not None:
                self._frames.move_to_end(key)
                return frame
            frame = self._lines([detector_frame(frame_path, line_filter)])[0]
            self._frames[key] = frame
            while len(self._frames) > self.cache_size:
                self._frames.popitem(last=False)
            return frame

    def detections(self, key: str, frame_path: Path, turned: bool = False,
                   line_filter: LineColourFilter | None = None, classical_only: bool = False) -> Detections:
        """What the detectors found in the frame, for validating any
        calibration of it: both detectors when the model is installed (names
        turned end for end with ``turned``, to match a calibration whose ends
        were swapped), else the classical detector alone. Cached."""
        from backend.vision.calibration.validation import classical_detections, detections_of

        if self.status().available and not classical_only:
            try:
                frame = self.prepare(key, frame_path, line_filter)
                return detections_of(frame.turned() if turned else frame)
            except AutomaticCalibrationUnavailable:
                pass  # a broken checkpoint: fall back on the classical detector
        key = _cache_key(key, line_filter)
        with self._lock:
            found = self._classical.get(key)
            if found is None:
                found = classical_detections(detector_frame(frame_path, line_filter))
                self._classical[key] = found
                while len(self._classical) > self.cache_size:
                    self._classical.popitem(last=False)
            else:
                self._classical.move_to_end(key)
            return found

    def calibrate_from_shot(self, key: str, frame_path: Path, view: ShotView,
                            line_filter: LineColourFilter | None = None) -> HybridCalibration:
        """The frame's calibration as the camera fitted to the whole shot's
        lines sees it (``hybrid_calibration.calibrator.hold_prepared``)."""
        from backend.vision.calibration.hybrid_calibration.calibrator import hold_prepared

        frame = self.prepare(key, frame_path, line_filter)
        calibrator = self._load()
        return hold_prepared(frame, view, calibrator.settings, calibrator.rules)

    def calibrate(self, key: str, frame_path: Path, dimensions: PitchDimensions,
                  corrections: Sequence[CalibrationPoint] = (), swap_ends: bool = False,
                  camera_prior: CameraPrior | None = None, track_start: np.ndarray | None = None,
                  line_filter: LineColourFilter | None = None, known_size: tuple[bool, bool] = (False, False),
                  start_name: str = "track", lines: Sequence[CalibrationLine] = ()) -> HybridCalibration:
        """Calibrate the frame, refitted through the user's corrections, and
        recover its camera. Clicks on goal-frame landmarks (``y > 0``) go to
        the camera only; ``lines`` are straight painted lines the user drew
        over (soccer lines only). ``swap_ends`` turns the pitch end for end;
        ``camera_prior`` is where other frames of the same camera put it;
        ``track_start`` is where the camera track puts the pitch in the frame
        (one more start, see ``fit_prepared``, named ``start_name``);
        ``line_filter`` keeps only lines of the chosen colours;
        ``known_size`` holds the length and/or width of ``dimensions`` as
        given (known for the video)."""
        from backend.vision.calibration.camera_model.refine import Click
        from backend.vision.calibration.hybrid_calibration import Corrections, fit_prepared
        from backend.vision.calibration.hybrid_calibration.calibrator import known_size_settings

        frame = self.prepare(key, frame_path, line_filter)
        ground = Corrections.of(((p.landmark_id, p.u, p.v) for p in corrections if p.y == 0),
                                ((ln.line_id, ln.u1, ln.v1, ln.u2, ln.v2) for ln in lines if not ln.football))
        goal = [Click(p.landmark_id, p.u, p.v) for p in corrections if p.y != 0]
        calibrator = self._load()
        settings = known_size_settings(calibrator.settings, *known_size)
        return fit_prepared(frame, dimensions, settings, calibrator.rules, ground, swap_ends=swap_ends,
                            camera_prior=camera_prior, goal_clicks=goal, track_start=track_start,
                            start_name=start_name)

"""The API's automatic calibration service: lazy model loading and the
per-frame cache that makes refitting after a correction cheap."""

from __future__ import annotations

import threading
from pathlib import Path

import cv2
import numpy as np
import pytest

from backend.api.automatic_calibration import DEFAULT_CHECKPOINT, AutomaticCalibrationService, read_frame
from backend.api.calibration_models import CalibrationPoint
from backend.vision.calibration import PitchDimensions
from backend.vision.calibration.semantic_markings.detector import build_network, save_checkpoint


@pytest.fixture
def tiny_checkpoint(tmp_path: Path) -> Path:
    config = {"backbone": "resnet18", "input_width": 128, "stride": 2, "context_layers": 1, "line_sigma": 1.0,
              "point_sigma": 1.5}
    path = tmp_path / "tiny.pt"
    save_checkpoint(path, build_network(config), config)
    return path


def _frame(folder: Path, name: str) -> Path:
    image = np.full((180, 320, 3), (60, 140, 70), np.uint8)
    cv2.line(image, (20, 160), (300, 40), (235, 240, 235), 2)
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / name
    ok, data = cv2.imencode(".png", image)
    assert ok
    path.write_bytes(data.tobytes())
    return path


def test_default_checkpoint_matches_the_semantic_package():
    from backend.vision.calibration.semantic_markings.detector import DEFAULT_CHECKPOINT as semantic_default

    assert DEFAULT_CHECKPOINT == semantic_default


def test_frames_are_read_from_any_path(tmp_path: Path):
    path = _frame(tmp_path / "Spielfeld é", "frame.png")
    assert read_frame(path).shape == (180, 320, 3)
    with pytest.raises(OSError):
        read_frame(tmp_path / "missing.png")


def test_detectors_run_once_per_frame_and_old_frames_are_dropped(tiny_checkpoint: Path, tmp_path: Path):
    service = AutomaticCalibrationService(tiny_checkpoint, device="cpu", cache_size=1)
    assert service.status().available and service.status().model == "tiny.pt"
    first, second = _frame(tmp_path, "a.png"), _frame(tmp_path, "b.png")
    cal = service.calibrate("a", first, PitchDimensions())
    # An untrained network names nothing reliably; the result must still be
    # well formed.
    assert cal.status in ("ok", "failed") and cal.image_width == 320

    calibrator = service._load()
    runs = []
    original = calibrator.prepare

    def counted(bgr):
        runs.append(bgr.shape)
        return original(bgr)

    calibrator.prepare = counted  # type: ignore[method-assign]
    click = CalibrationPoint(landmark_id="centre_spot", u=160.0, v=90.0, x=52.5, z=34.0)
    service.calibrate("a", first, PitchDimensions(), [click])
    assert runs == []  # refitted from the cache
    service.calibrate("b", second, PitchDimensions())
    service.calibrate("a", first, PitchDimensions())
    assert len(runs) == 2  # "a" was dropped to keep one frame


def test_warm_up_loads_the_model_in_the_background(tiny_checkpoint: Path):
    service = AutomaticCalibrationService(tiny_checkpoint, device="cpu")
    assert service.warm_up().available
    for _ in range(600):  # up to a minute on a slow machine
        if service._calibrator is not None and not service._warming:
            break
        threading.Event().wait(0.1)
    assert service._calibrator is not None


def test_the_hybrid_package_exports_load_lazily_and_all_resolve():
    import backend.vision.calibration.hybrid_calibration as package

    assert sorted(package.__all__) == sorted(package._EXPORTS)
    for name in package.__all__:
        assert getattr(package, name) is not None
    with pytest.raises(AttributeError):
        _ = package.not_a_name

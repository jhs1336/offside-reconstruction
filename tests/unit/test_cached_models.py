"""What each stage keeps comes back exactly, and only what is new is worked
out. The models are stand-ins; the results are the real pipeline's."""

from __future__ import annotations

from dataclasses import fields, is_dataclass, replace
from pathlib import Path

import cv2
import numpy as np
import pytest

from backend.api.automatic_calibration import AutomaticCalibrationService
from backend.api import cached_models
from backend.api.cached_models import (
    CachedBall,
    CachedBodyModel,
    CachedFits,
    cached_bodies,
    cached_looks,
    cached_motion,
    people_detector_key,
)
from backend.api.stage_cache import StageCache
from backend.vision.calibration import PitchDimensions
from backend.vision.calibration.camera_tracking import ArrayFrames, TrackingSettings
from backend.vision.calibration.camera_tracking import pipeline as camera_pipeline
from backend.vision.detection import RFDetrDetector, default_settings
from backend.vision.pose.landmarks import LANDMARKS
from backend.vision.reconstruction.appearance import PersonInput
from backend.vision.reconstruction.geometric.problem import GroundEvidence
from backend.vision.reconstruction.hybrid import HybridResult, HybridSettings, reconstruct
from backend.vision.reconstruction.mhr import SUPPORT, to_canonical
from backend.vision.reconstruction.placement import GroundAnchor
from tests.unit.synthetic_broadcast import make_world, players_at, render
from tests.unit.test_automatic_calibration_service import _frame, tiny_checkpoint  # noqa: F401  (fixture)
from tests.unit.test_camera_tracking import CENTRE, broadcast_camera, panning_zoom
from tests.unit.test_hybrid_reconstruction import ToyEstimator, _scene


@pytest.fixture
def cache(tmp_path: Path):
    made = StageCache(tmp_path / "cache", limit_bytes=2**28)
    yield made
    made.close()


def _equal(a, b, at: str = "") -> None:
    """Equal in every value and array, exactly."""
    if isinstance(a, np.ndarray) or isinstance(b, np.ndarray):
        assert a.dtype == b.dtype and np.array_equal(a, b, equal_nan=a.dtype.kind == "f"), at
    elif is_dataclass(a):
        assert type(a) is type(b), at
        for f in fields(a):
            _equal(getattr(a, f.name), getattr(b, f.name), f"{at}.{f.name}")
    elif isinstance(a, dict):
        assert a.keys() == b.keys(), at
        for k in a:
            _equal(a[k], b[k], f"{at}[{k!r}]")
    elif isinstance(a, (list, tuple)):
        assert len(a) == len(b), at
        for i, (x, y) in enumerate(zip(a, b)):
            _equal(x, y, f"{at}[{i}]")
    else:
        assert a == b, at


def _misses(cache: StageCache, stage: str) -> int:
    return next((s.misses for s in cache.use() if s.stage == stage), 0)


def test_how_the_camera_moved_is_measured_once(cache: StageCache, monkeypatch: pytest.MonkeyPatch) -> None:
    w, h = 320, 180
    cameras = panning_zoom(14, w, h) + [broadcast_camera(CENTRE + [25, 0, 0], 15, 22, 900 * w / 1280, w, h)] * 6
    world = make_world()
    source = ArrayFrames([render(world, c, players_at(i, width=w, height=h)) for i, c in enumerate(cameras)])
    settings = TrackingSettings()
    first = cached_motion(cache, "vid_1", 5)(source, 0, 19, settings)
    assert any(m is not None and m.homography is not None for m in first.motions) and first.motions[0] is None
    runs = []
    real = camera_pipeline.scan
    monkeypatch.setattr(camera_pipeline, "scan", lambda *a: runs.append(a[1:3]) or real(*a))
    _equal(cached_motion(cache, "vid_1", 5)(source, 0, 19, settings), first)
    # Which frames become keyframes does not matter to it.
    other = replace(settings, keyframes=replace(settings.keyframes, interval_s=2.0), before_s=1.0)
    _equal(cached_motion(cache, "vid_1", 5)(source, 0, 19, other), first)
    assert runs == []
    # Another stretch, another video, a file changed since, or other settings do.
    cached_motion(cache, "vid_1", 5)(source, 1, 19, settings)
    cached_motion(cache, "vid_2", 5)(source, 0, 19, settings)
    cached_motion(cache, "vid_1", 6)(source, 0, 19, settings)
    cached_motion(cache, "vid_1", 5)(source, 0, 19, replace(settings, repeat_difference=1.0))
    assert len(runs) == 4


def test_painted_lines_are_found_once_per_frame(cache: StageCache, tiny_checkpoint: Path, tmp_path: Path) -> None:  # noqa: F811
    frame = _frame(tmp_path, "a.png")
    first = AutomaticCalibrationService(tiny_checkpoint, device="cpu", cache=cache)
    found = first.prepare("a", frame)
    # The backend started again, and the network cannot run: nothing asks it to.
    again = AutomaticCalibrationService(tiny_checkpoint, device="cpu", cache=cache)
    calibrator = again._load()
    calibrator.detector.heatmaps = lambda images: pytest.fail("the network was run")  # type: ignore[method-assign]
    same = again.prepare("another incident of the same frame", frame)
    _equal(same.evidence, found.evidence)
    _equal(same.segments, found.segments)
    _equal(same.field, found.field)
    assert same.detection == found.detection and same.timings_ms == found.timings_ms
    assert again.calibrate("a", frame, PitchDimensions()).model_dump(exclude={"timings_ms"}) == first.calibrate(
        "a", frame, PitchDimensions()).model_dump(exclude={"timings_ms"})


def test_keyframes_share_the_frame_alone(cache: StageCache, tiny_checkpoint: Path, tmp_path: Path) -> None:  # noqa: F811
    service = AutomaticCalibrationService(tiny_checkpoint, device="cpu", cache=cache)
    bgr = cv2.imread(str(_frame(tmp_path, "a.png")))
    images = [cv2.cvtColor(im, cv2.COLOR_BGR2RGB) for im in (bgr, bgr[:, ::-1])]
    service.prepare("a", tmp_path / "a.png")
    assert _misses(cache, "lines") == 1
    keyframes = service.keyframe_calibrator()
    first = keyframes(images, None, False, None)
    assert _misses(cache, "lines") == 2  # only the frame not seen before
    second = keyframes(images, None, False, None)
    assert _misses(cache, "lines") == 2 and [c is None for c in first] == [c is None for c in second]


def _people():
    """Two people of the hybrid test's stand-in bodies."""
    scenes = [_scene(truth_pose=(0.3, 0.0), size=0.9, at=(50.0, 30.0)),
              _scene(tilt=10.0, size=1.1, at=(60.0, 20.0), yaw=-70.0)]
    camera = scenes[0][0]
    people, grounds = [], {}
    for k, (_, truth, *_rest) in enumerate(scenes):
        pix = camera.project(truth[:70])[0]
        lm = to_canonical(pix)
        lm = np.column_stack([lm, np.where(np.isfinite(lm[:, 0]), 0.9, 0.0)])
        support = truth[list(SUPPORT)][:, [0, 2]].mean(axis=0)
        people.append(PersonInput(key=f"det_{k:03d}", class_name="player", box=(*pix.min(0), *pix.max(0)), landmarks=lm,
                                  anchor=GroundAnchor(tuple(support)), anchor_method="feet"))
        grounds[f"det_{k:03d}"] = GroundEvidence(tuple(support), ((0.02, 0.0), (0.0, 0.02)), "feet")
    return scenes, camera, people, grounds


class Counted(ToyEstimator):
    def __init__(self, scenes) -> None:
        super().__init__(scenes)
        self.estimated, self.fitted, self.loaded = [], [], 0

    def load(self):
        self.loaded += self.faces is None
        super().load()

    def estimate(self, image, K, requests, settings, progress=None):
        # The stand-in goes by order; behind the cache it can be asked about the second person alone.
        by_box = [next(i for i, s in enumerate(self.scenes)
                       if np.allclose(s[0].project(s[1][:70])[0].min(0), r.box[:2], atol=1.0)) for r in requests]
        self.estimated.append(by_box)
        everyone = super().estimate(image, K, [None] * len(self.scenes), settings, progress)
        return [everyone[i] for i in by_box]

    def posable(self, estimates):
        self.fitted.append(len(estimates))
        return super().posable(estimates)


def test_only_the_person_who_changed_is_made_and_fitted_again(cache: StageCache) -> None:
    scenes, camera, people, grounds = _people()
    image = np.zeros((camera.height, camera.width, 3), np.uint8)
    settings = HybridSettings(pose_sigma_rad=1.0)

    def bodies(people, grounds, model=None):
        inner = model or Counted(scenes)
        return inner, reconstruct(image, camera, people, CachedBodyModel(cache, "toy", inner), grounds, settings,
                                  fits=CachedFits(cache, "toy"))

    model, first = bodies(people, grounds)
    assert model.estimated == [[0, 1]] and sum(model.fitted) == 2 and model.loaded == 1
    # Asked again after a restart: the model is not even loaded.
    model, again = bodies(people, grounds)
    assert model.loaded == 0 and model.estimated == [] and model.fitted == []
    _equal(again.fits, first.fits)
    _equal(again.meshes, first.meshes)
    _equal(again.faces, first.faces)
    assert again.bodies.people == first.bodies.people and again.bodies.model == first.bodies.model
    # One person stands elsewhere: the picture of them is the same, where they are fitted is not.
    moved = {**grounds, "det_001": replace(grounds["det_001"], pitch_m=(60.2, 20.1))}
    model, changed = bodies(people, moved)
    assert model.estimated == [] and model.fitted == [1]
    assert changed.bodies.people[0] == first.bodies.people[0] and changed.bodies.people[1] != first.bodies.people[1]
    # Someone else's landmarks: they alone are looked at again.
    lm = people[1].landmarks.copy()
    lm[LANDMARKS.index("nose"), 0] += 2.0
    model, changed = bodies([people[0], replace(people[1], landmarks=lm)], grounds)
    assert model.estimated == [[1]] and model.fitted == [1]
    assert changed.bodies.people[0] == first.bodies.people[0]


def test_whole_frames_of_bodies_are_kept(cache: StageCache) -> None:
    scenes, camera, people, grounds = _people()
    image = np.zeros((camera.height, camera.width, 3), np.uint8)
    runs = []

    def make():
        runs.append(1)
        return reconstruct(image, camera, people, ToyEstimator(scenes), grounds, HybridSettings(pose_sigma_rad=1.0))

    code = ("backend/vision/reconstruction/hybrid",)
    first = cached_bodies(cache, ("temporal", camera, people, grounds), code, HybridResult, make)
    again = cached_bodies(cache, ("temporal", camera, people, grounds), code, HybridResult, make)
    assert runs == [1] and again.bodies == first.bodies
    _equal(again.meshes, first.meshes)
    _equal(again.faces, first.faces)
    cached_bodies(cache, ("temporal", camera, people[:1], grounds), code, HybridResult, make)
    # Something that has no key: made every time, and never mixed up.
    for _ in range(2):
        cached_bodies(cache, (lambda: 0,), code, HybridResult, make)
    assert runs == [1] * 4


def test_the_ball_rests_on_the_frames_beside_it_only_when_they_are_used(cache: StageCache) -> None:
    class Ball:
        def __init__(self, temporal: bool) -> None:
            self.temporal, self.runs = temporal, 0

        def info(self):
            return {"name": "ball"}

        def detect(self, image, previous=None, following=None):
            self.runs += 1
            return np.array([[1.0, 2.0, 3.0, 4.0, 0.123456789]])

    a, b, c = (np.full((4, 4, 3), v, np.uint8) for v in (1, 2, 3))
    for temporal, runs in ((True, 3), (False, 1)):
        ball = Ball(temporal)
        cached = CachedBall(cache, f"ball {temporal}", ball)
        assert cached.temporal is temporal and cached.info() == {"name": "ball"}
        for _ in range(2):
            for beside in ((None, None), (b, None), (b, c)):
                assert np.array_equal(cached.detect(a, *beside), [[1.0, 2.0, 3.0, 4.0, 0.123456789]])
        assert ball.runs == runs


def test_looks_go_with_their_boxes(cache: StageCache) -> None:
    runs = []

    def embed(image, boxes):
        runs.append(len(boxes))
        return np.asarray(boxes, np.float32)[:, :2] / 7

    looks = cached_looks(cache, "embedder", embed)
    image, boxes = np.zeros((4, 4, 3), np.uint8), np.array([[0, 1, 2, 3], [4, 5, 6, 7.5]])
    first = looks(image, boxes)
    _equal(looks(image, boxes), first)
    looks(image, boxes[::-1])
    looks(image, boxes[:1])
    assert runs == [2, 2, 1]


def test_weights_replaced_under_a_running_backend_wait_for_the_next(tmp_path: Path) -> None:
    weights = tmp_path / "retrained.pt"
    weights.write_bytes(b"old")
    old = cached_models.line_detector_key(weights)
    weights.write_bytes(b"newer")
    assert cached_models.line_detector_key(weights) == old  # the network in memory is the old one still
    cached_models.weights_version.cache_clear()  # as in a new process
    assert cached_models.line_detector_key(weights) != old


def test_other_settings_are_another_detector() -> None:
    settings = default_settings()
    key = people_detector_key(settings)
    assert key is not None and key == people_detector_key(RFDetrDetector(settings).settings)
    assert key == people_detector_key(replace(settings, device="cpu"))  # what it found is the same anywhere
    for change in ({"masks": not settings.masks}, {"keep_threshold": 0.01}, {"segmentation": None}):
        assert people_detector_key(replace(settings, **change)) != key, change

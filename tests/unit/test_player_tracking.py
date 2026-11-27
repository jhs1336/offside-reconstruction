"""Multi-object tracking: assignment, Kalman filters, ByteTrack and BoT-SORT
behaviour, camera motion, the metrics, the pipeline's stored observations
and the benchmark, on small synthetic scenes."""

from __future__ import annotations

from dataclasses import replace
from datetime import datetime, timezone

import cv2
import numpy as np
import pytest

from backend.vision.detection import BoundingBox, Detection, DetectorInfo, FrameDetections, ImageInfo, ModelInfo
from backend.vision.detection.classes import DETECTION_CLASSES
from backend.vision.evaluation.player_tracking_benchmark import evaluate, prepare
from backend.vision.evaluation.tracking_cache import CachedClip
from backend.vision.evaluation.tracking_metrics import FrameIds, score_clip
from backend.vision.tracking import (
    BOTSORT,
    BYTETRACK,
    FrameTime,
    SparseFlowGmc,
    Tracker,
    XyahKalman,
    XywhKalman,
    track_frames,
)
from backend.vision.tracking.kalman import warp
from backend.vision.tracking.matching import assign, iou

IDENTITY = np.array([[1.0, 0, 0], [0, 1.0, 0]])


def people(frame: int, n: int = 3, speed: float = 4.0) -> np.ndarray:
    """``n`` people 120 px apart, all walking right at ``speed`` px/frame."""
    return np.array([[100 + 120 * k + speed * frame, 200 + 30 * k, 130 + 120 * k + speed * frame, 280 + 30 * k]
                     for k in range(n)], float)


def run(tracker: Tracker, boxes_per_frame, scores_per_frame=None, motions=None):
    """Feed frames; returns the online answer as {frame: {det index: id}}."""
    out = {}
    for f, boxes in enumerate(boxes_per_frame):
        scores = np.full(len(boxes), 0.9) if scores_per_frame is None else scores_per_frame[f]
        motion = None if motions is None else motions[f]
        out[f] = {index: tid for tid, index in tracker.update(boxes, scores, motion=motion)}
    return out


def test_assign_minimises_cost_and_respects_the_limit() -> None:
    cost = np.array([[0.1, 0.2], [0.15, 0.9]])
    matches, rows, cols = assign(cost, 0.8)
    assert sorted(matches) == [(0, 1), (1, 0)] and rows == [] and cols == []
    matches, rows, cols = assign(np.array([[0.85]]), 0.8)
    assert matches == [] and rows == [0] and cols == [0]
    assert assign(np.zeros((0, 3)), 0.8) == ([], [], [0, 1, 2])


@pytest.mark.parametrize("kalman", [XyahKalman(), XywhKalman()])
def test_kalman_learns_a_constant_velocity(kalman) -> None:
    box = np.array([100.0, 100, 140, 200])
    mean, cov = kalman.initiate(kalman.measure(box))
    for step in range(1, 15):
        means, covs = kalman.predict(mean[None], cov[None])
        mean, cov = kalman.correct(means[0], covs[0], kalman.measure(box + [5 * step, 2 * step, 5 * step, 2 * step]))
    means, _ = kalman.predict(mean[None], cov[None])
    assert np.allclose(kalman.box(means[0]), box + [75, 30, 75, 30], atol=1.0)


def test_warp_moves_the_centre_and_scales_the_size() -> None:
    kalman = XywhKalman()
    mean, cov = kalman.initiate(np.array([100.0, 50, 20, 40]))
    affine = np.array([[2.0, 0, 10], [0, 2.0, -5]])
    means, covs = warp(mean[None], cov[None], affine)
    assert np.allclose(means[0][:4], [210, 95, 40, 80])
    assert np.allclose(np.diag(covs[0])[:4], 4 * np.diag(cov)[:4])


@pytest.mark.parametrize("settings", [BYTETRACK, BOTSORT])
def test_ids_survive_a_missed_frame_and_an_unsure_detection(settings) -> None:
    frames = [people(f) for f in range(30)]
    scores = [np.full(3, 0.9) for _ in frames]
    frames[10] = frames[10][[0, 2]]  # person 1 missed
    scores[10] = np.full(2, 0.9)
    scores[15] = np.array([0.9, 0.3, 0.9])  # person 1 unsure (ByteTrack's second association)
    answer = run(Tracker(settings), frames, scores, [IDENTITY] * 30)
    first = answer[0]
    assert len(first) == 3
    for f in range(1, 30):
        if f == 10:
            assert sorted(answer[f].values()) == [first[0], first[2]]
        else:
            assert answer[f] == first, f


def test_a_new_person_gets_a_new_id_and_a_lost_track_retires() -> None:
    tracker = Tracker(replace(BYTETRACK, lost_s=0.4), fps=25)  # 10 frames
    frames = [people(f, 2) for f in range(12)]
    frames += [people(f, 1) for f in range(12, 30)]  # person 1 leaves
    frames += [np.vstack([people(f, 1), [[700, 500, 730, 580]]]) for f in range(30, 40)]  # someone new
    answer = run(tracker, frames)
    a, b = answer[0][0], answer[0][1]
    assert answer[20] == {0: a}
    newcomer = answer[35][1]
    assert newcomer not in (a, b)
    assert all(t.state == "removed" for t in tracker.finish() if t.id == b)


def test_camera_motion_keeps_ids_through_a_fast_pan() -> None:
    # Standing still in the world; from frame 10 the camera pans 60 px per
    # frame, more than a box's width, so the boxes no longer overlap.
    frames, motions = [], []
    for f in range(25):
        shift = -60.0 * max(0, f - 9)
        frames.append(people(0) + [shift, 0, shift, 0])
        motions.append(np.array([[1.0, 0, -60.0 if f >= 10 else 0.0], [0, 1.0, 0]]))
    bot = run(Tracker(BOTSORT), frames, motions=motions)
    byte = run(Tracker(BYTETRACK), frames, motions=motions)
    assert all(bot[f] == bot[0] for f in range(25))
    assert byte[12] != byte[0]


def test_the_first_detection_is_in_the_history_but_not_online() -> None:
    tracker = Tracker(BYTETRACK)
    frames = [people(f, 1) for f in range(3)] + [people(f, 2) for f in range(3, 8)]
    answer = run(tracker, frames)
    assert len(answer[3]) == 1 and len(answer[4]) == 2  # confirmed in its second frame
    newcomer = next(t for t in tracker.finish() if t.start_frame == 4)
    assert newcomer.history[0] == (4, 1)


def test_gmc_measures_the_camera_shift_and_fails_across_a_cut() -> None:
    rng = np.random.default_rng(0)
    base = cv2.GaussianBlur(rng.integers(0, 255, (360, 640, 3), dtype=np.uint8), (5, 5), 0)
    moved = cv2.warpAffine(base, np.float32([[1, 0, 12], [0, 1, -6]]), (640, 360), borderMode=cv2.BORDER_REFLECT)
    gmc = SparseFlowGmc()
    assert not gmc.apply(base).ok
    estimate = gmc.apply(moved)
    assert estimate.ok and np.allclose(estimate.affine, [[1, 0, 12], [0, 1, -6]], atol=0.3)
    other = cv2.GaussianBlur(rng.integers(0, 255, (360, 640, 3), dtype=np.uint8), (5, 5), 0)
    assert not gmc.apply(other).ok


def test_metrics_score_perfect_tracks_and_a_swap() -> None:
    frames = [FrameIds(np.arange(3), people(f), np.arange(3) + 7, people(f)) for f in range(40)]
    s = score_clip(frames).summary()
    assert s["HOTA"] == pytest.approx(1.0) and s["MOTA"] == 1.0 and s["IDF1"] == 1.0 and s["IDSW"] == 0
    swapped = [FrameIds(f.gt_ids, f.gt_boxes, f.tr_ids if k < 20 else f.tr_ids[[1, 0, 2]], f.tr_boxes)
               for k, f in enumerate(frames)]
    s = score_clip(swapped).summary()
    assert s["IDSW"] == 2 and s["DetA"] == pytest.approx(1.0)
    assert s["IDF1"] == pytest.approx((40 + 2 * 20) / 120)
    assert s["AssA"] < 1 and s["MOTA"] == pytest.approx(1 - 2 / 120)


class ScriptedDetector:
    """Returns the boxes of ``people`` for the n-th call, the middle one a referee."""

    def __init__(self, n: int = 3) -> None:
        self.calls = 0
        self.n = n

    def detect(self, image_rgb: np.ndarray, pitch=None) -> FrameDetections:
        boxes = people(self.calls, self.n)
        self.calls += 1
        height, width = image_rgb.shape[:2]
        detections = [
            Detection(id=f"det_{k:03d}", class_name="referee" if k == 1 else "player", confidence=0.9,
                      model_label="x", box=BoundingBox(x_min=b[0], y_min=b[1], x_max=b[2], y_max=b[3]),
                      class_scores={"referee": 0.9, "player": 0.2} if k == 1 else {"player": 0.9, "referee": 0.1})
            for k, b in enumerate(boxes)]
        detections.append(Detection(id="det_ball", class_name="ball", confidence=0.8, model_label="ball",
                                    box=BoundingBox(x_min=10, y_min=10, x_max=14, y_max=14)))
        info = DetectorInfo(name="fake", package="none", package_version=None, device="cpu",
                            models=[ModelInfo(role="detection", architecture="Fake", weights="none",
                                              trained_on="test", input_size=(height, width), labels=["player"])],
                            keep_threshold=0.15, classes=["player", "referee", "ball"])
        return FrameDetections(created_at=datetime.now(timezone.utc),
                               image=ImageInfo(width=width, height=height, pixel_sha256="0" * 64),
                               detector=info, detections=detections, elapsed_s=0.0)


def frames_from(first: int, count: int, fps: float = 25.0):
    image = np.zeros((360, 640, 3), np.uint8)
    for i in range(first, first + count):
        yield FrameTime(frame_index=i, pts=1000 + 40 * i, time_s=i / fps), image


def test_pipeline_stores_track_id_detection_and_timestamp_of_every_observation() -> None:
    result = track_frames(frames_from(50, 20), ScriptedDetector(), BYTETRACK)
    assert len(result.frames) == 20 and len(result.tracks) == 3
    assert len(result.observations) == 60  # the first frame's too
    first = result.observations[0]
    assert (first.frame_index, first.pts, first.time_s) == (50, 3000, 2.0)
    assert first.detection.box.as_list() == people(0)[0].tolist()
    assert all(o.detection.class_name != "ball" for o in result.observations)
    for track in result.tracks:
        rows = result.track(track.track_id)
        assert len(rows) == 20 and track.observations == 20 and track.missing_frames == 0
        assert track.first_frame_index == 50 and track.last_frame_index == 69
    roles = sorted(t.class_name for t in result.tracks)
    assert roles == ["player", "player", "referee"]
    assert [o.frame_index for o in result.observations] == sorted(o.frame_index for o in result.observations)


def test_pipeline_starts_afresh_at_a_cut() -> None:
    result = track_frames(frames_from(0, 20), ScriptedDetector(2), BYTETRACK, cuts=[10])
    before = {o.track_id for o in result.observations if o.frame_index < 10}
    after = {o.track_id for o in result.observations if o.frame_index >= 10}
    assert len(before) == 2 and len(after) == 2 and not before & after
    assert [f.frame_index for f in result.frames if f.reset] == [10]
    assert any("cut" in w for w in result.warnings)


def synthetic_clip(frames: int = 30) -> CachedClip:
    """A cached clip whose detections are its annotations, plus a ball."""
    det_frame, det_box, gt_frame, gt_box, gt_track = [], [], [], [], []
    for f in range(frames):
        for k, box in enumerate(people(f)):
            det_frame.append(f)
            det_box.append(box)
            gt_frame.append(f)
            gt_box.append(box)
            gt_track.append(k + 1)
        gt_frame.append(f)
        gt_box.append([5, 5, 9, 9])
        gt_track.append(99)
    n, m = len(det_frame), len(gt_frame)
    player, ball = DETECTION_CLASSES.index("player"), DETECTION_CLASSES.index("ball")
    scores = np.zeros((n, len(DETECTION_CLASSES)), np.float32)
    scores[:, player] = 0.9
    return CachedClip(
        name="SNGS-T", match="1", fps=25.0, frames=np.arange(frames), det_frame=np.array(det_frame),
        det_box=np.array(det_box, np.float32), det_class=np.full(n, player, np.int8),
        det_confidence=np.full(n, 0.9, np.float32), det_scores=scores,
        det_kit=np.zeros((n, 32), np.float16), det_kit_valid=np.zeros(n, bool),
        gmc=np.repeat(IDENTITY[None], frames, 0), gmc_ok=np.ones(frames, bool),
        gt_frame=np.array(gt_frame), gt_box=np.array(gt_box, np.float32), gt_track=np.array(gt_track),
        gt_class=np.array([ball if t == 99 else player for t in gt_track], np.int8), gt_team=np.full(m, -1, np.int8))


def test_benchmark_scores_perfect_detections_as_perfect_tracking() -> None:
    clip = prepare(synthetic_clip())
    assert all(len(g) == 3 for g in clip.gt_ids)  # the ball is left out
    for settings in (BYTETRACK, BOTSORT):
        report = evaluate([clip], settings)
        offline, online = report["all"]["offline"], report["all"]["online"]
        assert offline["HOTA"] == pytest.approx(1.0) and offline["IDSW"] == 0 and offline["IDF1"] == 1.0
        assert online["MOTA"] == pytest.approx(1.0)
        assert report["matches"]["1"]["tracks"] == 3


def test_iou_of_identical_and_disjoint_boxes() -> None:
    a = np.array([[0, 0, 10, 10], [20, 20, 30, 30]], float)
    assert np.allclose(iou(a, a), np.eye(2))


def test_the_app_uses_the_tuned_settings() -> None:
    from backend.vision.tracking import BOTSORT_TUNED, BYTETRACK_TUNED, settings_for

    assert settings_for("botsort") == BOTSORT_TUNED and settings_for("bytetrack") == BYTETRACK_TUNED
    assert BOTSORT_TUNED.camera_motion and not BYTETRACK_TUNED.camera_motion
    assert settings_for("botsort", lost_s=3.0).lost_s == 3.0
    with pytest.raises(ValueError):
        settings_for("sort")


def test_the_kit_gate_refuses_a_detection_in_another_kit() -> None:
    red, blue = np.zeros(32), np.zeros(32)
    red[0], blue[5] = 1.0, 1.0
    box = people(0, 1)
    for gate, same in ((None, True), (0.5, False)):
        tracker = Tracker(replace(BYTETRACK, kit_gate=gate))
        first = tracker.update(box, [0.9], red[None], np.array([True]))
        second = tracker.update(box + 2, [0.9], blue[None], np.array([True]))
        assert bool(second and second[0][0] == first[0][0]) is same

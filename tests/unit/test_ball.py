"""Tests for ball detection scoring and ball tracking.

Synthetic ball paths with known positions: the metrics must count hits by
centre distance; the motion filter must follow a ball under a panning
camera; the tracker must associate the right candidate, bridge a gap,
keep predicting after the ball is lost and label every point by how it
was obtained; optical flow must follow a moving ball between two images.
Accuracy on real broadcasts is measured by ``evaluation ball`` and
``evaluation ball-tracking`` (docs/experiments/ball-detection.md and
ball-tracking.md).
"""

from __future__ import annotations

import cv2
import numpy as np
import pytest

from backend.vision.ball.detector import merge, tile_grid
from backend.vision.ball.flow import follow
from backend.vision.ball.kalman import BallKalman, smooth, transition
from backend.vision.ball.metrics import BallGuess, BallTally, BallTruth, truths_from_boxes
from backend.vision.ball.pipeline import reliability, track_ball
from backend.vision.ball.tracker import BallTracker, BallTrackerSettings
from backend.vision.tracking.models import FrameTime


def _ball(x: float, y: float, score: float, size: float = 12.0) -> list[float]:
    return [x, y, size, size, score]


# --- metrics --------------------------------------------------------------

def test_balls_match_by_centre_distance_and_one_candidate_per_ball() -> None:
    tally = BallTally()
    truth = BallTruth(100, 100, 12, 12)
    tally.add([BallGuess(105, 100, 0.9), BallGuess(103, 101, 0.8), BallGuess(400, 300, 0.7)], truth, 1080)
    tally.add([BallGuess(150, 100, 0.95)], BallTruth(100, 100, 12, 12), 1080)  # 50 px off: a miss
    tally.add([BallGuess(10, 10, 0.6)], None, 1080)  # no ball in the frame
    assert tally.balls == 2 and tally.frames == 3
    assert tally.candidate_recall() == 0.5
    top = tally.top1(0.5)
    assert top["shown"] == 3 and top["right"] == 1 and top["recall"] == 0.5
    assert top["shown_without_ball"] == 1
    assert tally.top1(0.92)["shown"] == 1 and tally.top1(0.92)["right"] == 0
    assert 0 < tally.average_precision() < 1


def test_match_radius_scales_with_the_frame_height() -> None:
    tally = BallTally()
    tally.add([BallGuess(108, 100, 0.9)], BallTruth(100, 100, 6, 6), 540)  # 8 px at 540p = 16 px at 1080p
    assert tally.top1(0.5)["right"] == 0


def test_truths_know_the_balls_speed_and_whether_it_is_at_a_person() -> None:
    boxes = [[95, 95, 105, 105], [105, 95, 115, 105], None]
    people = [np.array([[90, 50, 120, 110]]), np.zeros((0, 4)), np.zeros((0, 4))]
    truths = truths_from_boxes(boxes, people, 1080)
    assert truths[0].near_person and not truths[1].near_person and truths[2] is None
    assert truths[0].speed == pytest.approx(10) and truths[1].speed == pytest.approx(10)
    assert truths[0].diagonal_1080 == pytest.approx(np.hypot(10, 10))


# --- detector helpers -------------------------------------------------------

def test_candidates_close_together_are_merged_keeping_the_best() -> None:
    merged = merge(np.array([_ball(100, 100, 0.5), _ball(103, 100, 0.8), _ball(300, 100, 0.4)]))
    assert merged[:, 4].tolist() == [0.8, 0.4]


def test_tiles_cover_the_frame_and_overlap() -> None:
    tiles = tile_grid(1920, 1080, 2, 2, 0.15)
    assert len(tiles) == 4
    assert min(t[0] for t in tiles) == 0 and max(t[2] for t in tiles) >= 1920
    assert max(t[3] for t in tiles) >= 1080
    left, right = tiles[0], tiles[1]
    assert right[0] < left[2]


# --- motion filter -----------------------------------------------------------

def test_the_filter_moves_a_ball_with_its_velocity_and_the_camera() -> None:
    kf = BallKalman(acceleration_px=1.0, initial_velocity_std=10.0)
    g = kf.initiate(np.array([100.0, 50.0]), 2.0)
    for k in range(1, 8):  # the ball rolls right at 5 px per frame, still camera
        g, _ = kf.predict(g, None)
        g = kf.update(g, np.array([100.0 + 5 * k, 50.0]), 2.0)
    assert g.mean[2] == pytest.approx(5, abs=0.5)
    pan = np.array([[1.0, 0.0, -20.0], [0.0, 1.0, 0.0]])  # the picture moves 20 px left
    predicted, f = kf.predict(g, pan)
    assert predicted.position[0] == pytest.approx(g.position[0] + 5 - 20, abs=0.5)
    assert predicted.position_std > g.position_std
    assert transition(pan)[0].shape == (4, 4) and np.allclose(f, transition(pan)[0])


def test_smoothing_bridges_a_gap_better_than_extrapolating() -> None:
    kf = BallKalman(acceleration_px=2.0, initial_velocity_std=10.0)
    truth = [np.array([10.0 * k, 0.5 * k * k]) for k in range(20)]  # curving path
    g = kf.initiate(truth[0], 2.0)
    filtered, predicted, transitions = [g], [g], [np.eye(4)]
    for k in range(1, 20):
        prior, f = kf.predict(filtered[-1], None)
        post = prior if 8 <= k <= 12 else kf.update(prior, truth[k], 2.0)
        filtered.append(post)
        predicted.append(prior)
        transitions.append(f)
    smoothed = smooth(filtered, predicted, transitions)
    gap = range(8, 13)
    forward = np.mean([np.hypot(*(filtered[k].position - truth[k])) for k in gap])
    backward = np.mean([np.hypot(*(smoothed[k].position - truth[k])) for k in gap])
    assert backward < forward / 2
    assert all(smoothed[k].position_std <= filtered[k].position_std + 1e-9 for k in range(20))


# --- tracker -------------------------------------------------------------------

def _run(frames, settings=None, size=(1920, 1080)):
    tracker = BallTracker(settings or BallTrackerSettings(use_flow=False), size)
    for candidates in frames:
        tracker.step(np.array(candidates, float).reshape(-1, 5))
    return tracker.finish()


def test_the_tracker_keeps_to_the_ball_not_a_more_confident_sock_far_away() -> None:
    frames = [[_ball(100 + 8 * k, 500, 0.6), _ball(900, 300 + 40 * (k % 2), 0.45)] for k in range(15)]
    points = _run(frames)
    assert len(points) == 15 and all(p.source == "detected" for p in points)
    assert all(abs(p.state.position[1] - 500) < 3 for p in points)


def test_a_gap_is_interpolated_and_the_end_is_predicted_and_less_reliable() -> None:
    frames = []
    for k in range(20):
        ball = [_ball(100 + 10 * k, 400, 0.7)]
        frames.append([] if 6 <= k <= 9 or k >= 15 else ball)
    points = _run(frames, BallTrackerSettings(use_flow=False, max_coast_frames=4))
    by_k = {p.k: p for p in points}
    assert [by_k[k].source for k in range(6, 10)] == ["interpolated"] * 4
    assert all(abs(by_k[k].state.position[0] - (100 + 10 * k)) < 4 for k in range(6, 10))
    trailing = [p for p in points if p.k >= 15]
    assert trailing and all(p.source == "predicted" for p in trailing) and max(p.k for p in trailing) <= 18
    assert by_k[16].frames_since_detection == 2
    assert reliability(by_k[16]) < reliability(by_k[15]) < reliability(by_k[14])
    assert by_k[16].state.position_std > by_k[14].state.position_std
    assert reliability(by_k[7]) < reliability(by_k[5])


def test_a_short_run_of_a_lookalike_is_not_a_ball_and_a_cut_ends_the_segment() -> None:
    frames = [[_ball(700, 700, 0.9)], [_ball(702, 700, 0.9)]] + [[] for _ in range(20)]
    assert _run(frames) == []
    tracker = BallTracker(BallTrackerSettings(use_flow=False), (1920, 1080))
    for k in range(12):
        tracker.step(np.array([_ball(100 + 5 * k, 300, 0.8)]), cut=(k == 6))
    segments = {p.segment for p in tracker.finish()}
    assert segments == {0, 1}


def test_a_strong_candidate_elsewhere_restarts_the_track_after_the_ball_is_lost() -> None:
    frames = [[_ball(100 + 5 * k, 300, 0.8)] for k in range(6)] + [[]] + \
             [[_ball(1500 + 5 * k, 800, 0.9)] for k in range(6)]
    points = _run(frames)
    assert {p.segment for p in points} == {0, 1}
    assert all(p.state.position[0] > 1400 for p in points if p.segment == 1)


# --- optical flow ---------------------------------------------------------------

def _grass_with_ball(x: float, y: float) -> np.ndarray:
    rng = np.random.default_rng(1)
    image = np.full((240, 320, 3), (40, 120, 40), np.uint8)
    image = cv2.add(image, rng.integers(0, 12, image.shape, dtype=np.uint8))
    cv2.circle(image, (int(round(x)), int(round(y))), 5, (250, 250, 250), -1, lineType=cv2.LINE_AA)
    return image


def test_flow_follows_the_ball_between_frames() -> None:
    a, b = _grass_with_ball(100, 120), _grass_with_ball(112, 116)
    found = follow(a, b, np.array([100.0, 120.0]), np.array([110.0, 118.0]), size=10)
    assert found is not None and np.hypot(*(found - [112, 116])) < 1.5


def test_flow_through_the_tracker_marks_flow_points() -> None:
    tracker = BallTracker(BallTrackerSettings(use_flow=True, min_detections=2), (320, 240))
    images = [_grass_with_ball(60 + 6 * k, 120) for k in range(10)]
    for k, image in enumerate(images):
        candidates = np.array([_ball(60 + 6 * k, 120, 0.8, 10)]) if k < 6 else np.zeros((0, 5))
        tracker.step(candidates, None, False, image)
    points = tracker.finish()
    flow = [p for p in points if p.source == "flow"]
    assert flow and all(abs(p.state.position[0] - (60 + 6 * p.k)) < 3 for p in flow)


# --- pipeline -----------------------------------------------------------------------

class ScriptedBallDetector:
    temporal = True

    def __init__(self, path) -> None:
        self.path = path
        self.calls = 0
        self.neighbours = []

    def detect(self, image, previous=None, following=None):
        self.neighbours.append((previous is not None, following is not None))
        k = self.calls
        self.calls += 1
        return np.array([self.path(k)]).reshape(-1, 5) if self.path(k) is not None else np.zeros((0, 5))

    def info(self):
        return {"name": "scripted", "keep_threshold": 0.05, "threshold": 0.4}


def test_the_pipeline_labels_every_frame_and_keeps_timestamps() -> None:
    detector = ScriptedBallDetector(lambda k: None if k in (4, 5) else _ball(50 + 4 * k, 60, 0.7, 8))
    rng = np.random.default_rng(0)
    frames = [(FrameTime(frame_index=100 + k, pts=1000 * k, time_s=k / 25),
               cv2.GaussianBlur(rng.integers(0, 255, (120, 160, 3), dtype=np.uint8), (5, 5), 0)) for k in range(10)]
    result = track_ball(iter(frames), detector, BallTrackerSettings(use_flow=False))
    assert detector.neighbours[0] == (False, True) and detector.neighbours[-1] == (True, False)
    assert [f.frame_index for f in result.frames] == list(range(100, 110))
    assert result.frames[0].detections[0].time_s == 0 and result.frames[0].detections[0].width == 8
    sources = {p.frame_index: p.source for p in result.points}
    assert sources[104] == "interpolated" and sources[105] == "interpolated" and sources[103] == "detected"
    detected = result.at(103)
    assert detected.detection is not None and detected.reliability == pytest.approx(0.99)  # score 0.7: measured
    assert result.at(104).reliability < detected.reliability and result.at(104).detection is None
    assert result.at(104).uncertainty_px > detected.uncertainty_px
    assert result.segments[0].detected == 8 and result.segments[0].interpolated == 2
    assert result.detector.threshold == 0.4

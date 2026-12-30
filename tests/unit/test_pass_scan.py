"""A stretch of video scanned for passes, over drawn frames: a red player plays
the ball to another. The networks are stand-ins that know where everyone is, so
this checks what is made of what they find."""

from __future__ import annotations

from types import SimpleNamespace

import cv2
import numpy as np
import pytest

from backend.vision.calibration.camera_tracking.source import ArrayFrames
from backend.vision.ground_positions.skeleton import KEYPOINTS
from backend.vision.passes.eyes import close_up, spot
from backend.vision.passes.pipeline import ScanSettings, chunks, scan_chunk, shots_of, stretches

W, H, N, KICK, ARRIVES = 640, 360, 70, 20, 45
#: Feet (x, y), kit and class; red 0 plays it, red 1 gets it.
RED, BLUE = (200, 30, 30), (30, 40, 200)
PEOPLE = [((150, 250), RED), ((400, 252), RED), ((160, 320), RED), ((300, 120), RED),
          ((280, 215), BLUE), ((460, 200), BLUE), ((90, 130), BLUE), ((520, 320), BLUE)]
TALL = 60


def ball_at(f: int) -> tuple[float, float]:
    """At red 0's feet, to red 1's, and on from there towards the corner."""
    if f < KICK:
        return 157, 249
    if f < ARRIVES:
        return 157 + 10 * (f - KICK), 249
    return 157 + 10 * (ARRIVES - KICK) + 1 * (f - ARRIVES), 249 + 4 * (f - ARRIVES)


def boxes(scale: float = 1.0) -> list[list[float]]:
    return [[x - 12 * scale, y - TALL * scale, x + 12 * scale, y] for (x, y), _ in PEOPLE]


def frame(f: int) -> np.ndarray:
    rng = np.random.default_rng(3)
    grass = np.zeros((H, W, 3), np.uint8) + np.array([60, 130, 50], np.uint8)
    noise = cv2.GaussianBlur(rng.integers(0, 60, (H, W), dtype=np.uint8), (0, 0), 1.5)
    image = np.clip(grass.astype(int) + noise[..., None] - 30, 0, 255).astype(np.uint8)
    for (x0, y0, x1, y1), (_, kit) in zip(boxes(), PEOPLE):
        cv2.rectangle(image, (int(x0), int(y0)), (int(x1), int(y1)), kit, -1)
    image[:8, :8] = 3 * f  # which frame this is
    return image


def number(image: np.ndarray) -> int:
    return int(round(float(image[2:6, 2:6].mean()) / 3))


class Ball:
    temporal = False

    def detect(self, image, previous=None, following=None) -> np.ndarray:
        return np.array([[*ball_at(number(image)), 7, 7, 0.9]])

    def info(self) -> dict:
        return {"name": "drawn", "keep_threshold": 0.05}


class Players:
    def __init__(self, scale: float = 1.0) -> None:
        self.scale, self.looked = scale, 0

    def detect(self, image):
        self.looked += 1
        return SimpleNamespace(detections=[
            SimpleNamespace(class_name="player", confidence=0.9, box=SimpleNamespace(
                x_min=b[0], y_min=b[1], x_max=b[2], y_max=b[3], as_list=lambda b=b: b)) for b in boxes(self.scale)])


class Feet:
    """Every keypoint at the middle of the bottom of the box."""

    def estimate(self, image, found) -> np.ndarray:
        out = np.zeros((len(found), len(KEYPOINTS), 3))
        out[:, :, 0] = ((found[:, 0] + found[:, 2]) / 2)[:, None]
        out[:, :, 1] = found[:, 3][:, None]
        out[:, :, 2] = 0.9
        return out


@pytest.fixture(scope="module")
def video() -> ArrayFrames:
    return ArrayFrames([frame(f) for f in range(N)])


def scan(video, players=None, estimator=None, **settings):
    return scan_chunk(video, 0, N - 1, (0, N - 1), Ball(), players, estimator, ScanSettings(**settings))


def test_who_played_it_to_whom_and_the_way_it_went(video) -> None:
    chunk = scan(video, Players(), Feet())
    p = next(p for p in chunk.passes if abs(p.frame_index - KICK) <= 2)
    assert p.outcome == "received" and p.shown and p.touch_id in {t.id for t in chunk.touches}
    assert p.time_s == pytest.approx(p.frame_index / 25) and abs(p.end_frame_index - ARRIVES) <= 3
    assert p.passer.box == pytest.approx(boxes()[0]) and p.receiver.box == pytest.approx(boxes()[1])
    assert p.receiver_probability > 0.8 and p.options[0].person == p.receiver
    # The two of one team, in its colour.
    assert p.passer.team == p.receiver.team is not None and p.passer.colour == p.receiver.colour
    r, g, b = (int(p.passer.colour[i:i + 2], 16) for i in (1, 3, 5))
    assert r > 150 > g and b < 100
    # Where the ball was seen: with the camera still, the same in every frame.
    assert len(p.ball) > 20 and p.ball[0].frame_index > p.frame_index
    for b in p.ball:
        assert b.point == pytest.approx(ball_at(b.frame_index), abs=0.2)
        assert b.at_contact == pytest.approx(b.point, abs=3)


def test_what_looks_like_a_pass_is_offered_whoever_got_it(video) -> None:
    chunk = scan(video, Players(), Feet())
    of = {p.touch_id: p.confidence for p in chunk.passes}
    assert of and len(chunk.touches) > 0
    for t in chunk.touches:
        assert t.pass_confidence == max(of.get(t.id, 0.0), t.confidence if t.kind == "pass" else 0.0)
        assert t.likely_pass == (t.pass_confidence >= 0.3)
    # Without the players nobody can say what is a pass.
    assert all(t.pass_confidence is None and t.likely_pass is None for t in scan(video).touches)


def test_the_people_are_looked_at_only_where_it_helps(video) -> None:
    players = Players()
    chunk = scan(video, players, Feet(), close_up_height=None)
    assert players.looked == chunk.people_frames < N


def test_without_the_players_there_are_touches_but_no_passes(video) -> None:
    chunk = scan(video)
    assert chunk.passes is None and any(abs(t.frame_index - KICK) <= 2 for t in chunk.touches)


def test_a_close_up_is_not_searched(video) -> None:
    chunk = scan(video, Players(scale=4), Feet())
    assert chunk.close_ups == [(0, N - 1)] and chunk.touches == [] and chunk.passes == [] and chunk.detected_balls == 0
    assert not close_up(video, 0, N - 1, Players(), 0.45) and close_up(video, 5, 5, Players(scale=4), 0.45)


def test_only_the_people_near_the_ball_have_their_keypoints_estimated(video) -> None:
    asked: list[np.ndarray] = []

    class Few(Feet):
        def estimate(self, image, found) -> np.ndarray:
            asked.extend(found)
            return super().estimate(image, found)

    chunk = scan(video, Players(), Few())
    everyone = {tuple(b) for b in boxes()}
    assert {tuple(b) for b in asked} < everyone and tuple(boxes()[0]) in {tuple(b) for b in asked}
    assert any(p.passer.box == pytest.approx(boxes()[0]) for p in chunk.passes)


def test_a_last_chunk_of_next_to_nothing_goes_with_the_one_before() -> None:
    assert chunks(0, 750, 750) == [(0, 750)] and chunks(0, 849, 750) == [(0, 749), (750, 849)]
    assert chunks(0, 59, 25) == [(0, 24), (25, 49), (50, 59)] and chunks(5, 9, 750) == [(5, 9)]


def test_a_cut_is_found_and_the_motion_only_measured_where_the_colours_change(video, monkeypatch) -> None:
    from backend.vision.calibration.camera_tracking import pipeline
    from backend.vision.passes.cuts import find_cuts

    scans, real = [], pipeline.scan
    monkeypatch.setattr(pipeline, "scan", lambda *a, **k: scans.append(a[1:3]) or real(*a, **k))
    assert find_cuts(video, 0, 40) == [] and scans == []
    rng = np.random.default_rng(1)
    elsewhere = [cv2.GaussianBlur(rng.integers(0, 255, (H, W, 3), dtype=np.uint8), (0, 0), 3)] * 20
    assert find_cuts(ArrayFrames([video.image(f) for f in range(20)] + elsewhere), 0, 39) == [20] and scans == [(0, 39)]


def test_the_colours_never_rule_out_a_shot_the_motion_would_have_found() -> None:
    """Over drawn colours that jump, fade, flash and drift, with any motion."""
    from backend.vision.calibration.camera_tracking.flow import PairMotion
    from backend.vision.calibration.camera_tracking.shots import detect_boundaries
    from backend.vision.passes.cuts import may_begin

    rng = np.random.default_rng(4)
    found = ruled_out = 0
    for _ in range(300):
        n = int(rng.integers(20, 90))
        scenes = rng.dirichlet(np.full(12, rng.choice([0.4, 3.0, 30.0])), 3)
        at, length, share = int(rng.integers(3, n - 3)), int(rng.choice([1, 1, 4, 9])), np.zeros(n)
        share[at:] = np.minimum(np.arange(n - at) + 1, length) / length
        if rng.random() < 0.2:
            share[at + 1:] = 0  # a flash
        hists = [(((1 - k) * scenes[0] + k * scenes[1]) * rng.normal(1, rng.choice([0.01, 0.1]), 12).clip(0.1)).astype(np.float32) for k in share]
        hists = [h / h.sum() for h in hists]
        motions = [None]
        for _ in range(n - 1):
            m = PairMotion.__new__(PairMotion)
            ok = bool(rng.random() < rng.choice([0.2, 0.95]))
            for name, value in {"ok": ok, "corners": 100, "followed": int(rng.integers(0, 100)), "compensated_difference": float(rng.exponential(5))}.items():
                object.__setattr__(m, name, value)
            motions.append(m)
        there = bool(detect_boundaries(list(range(n)), hists, motions))
        assert may_begin(hists) or not there
        found, ruled_out = found + there, ruled_out + (not may_begin(hists))
    assert found > 40 and ruled_out > 40


def test_shots_and_the_stretches_left_of_them() -> None:
    shots = shots_of(0, 99, [30, 60, 0, 200])
    assert shots == [(0, 29), (30, 59), (60, 99)]
    assert stretches(shots, []) == [(0, 99)] and stretches(shots, [(30, 59)]) == [(0, 29), (60, 99)]
    assert stretches(shots, shots) == []


def test_the_spotter_always_sees_a_whole_window(video) -> None:
    """Given less than its window it scores lower, so a short stretch is seen
    with the frames either side, and at the video's ends with those there are."""
    from backend.vision.passes.spotter import COLUMNS, Spotter

    seen: list[list[int]] = []

    def network(clip: np.ndarray) -> np.ndarray:
        seen.append([int(round(float(i[:, 2:6, 2:6].mean()) / 3)) for i in clip])
        out = np.zeros((len(clip), len(COLUMNS)))
        out[:, COLUMNS.index("PASS")] = [f / 100 for f in seen[-1]]
        return out

    spotter = Spotter(network, {}, clip=10, step=2, size=(W, H))
    for first, last, low, high in ((30, 35, 23, 42), (0, 5, 0, 19), (65, 69, 50, 69), (10, 60, 10, 60)):
        seen.clear()
        scores = spot(video, first, last, spotter)
        frames = {f for clip in seen for f in clip}
        assert (min(frames), max(frames)) == (low, high) and all(len(clip) == 10 for clip in seen)
        assert (scores.first_frame, scores.last_frame) == (first, last)
        assert scores.probs[:, COLUMNS.index("PASS")] == pytest.approx([f / 100 for f in range(first, last + 1)], abs=0.005)


@pytest.mark.parametrize("stretches", [[(1.0, True)], [(0.4, True), (1.0, True)], [(0.4, False), (1.0, True)]])
def test_how_much_of_a_chunk_is_done_only_grows_and_ends_at_all_of_it(stretches) -> None:
    from backend.api.pass_scan import _ChunkShare

    share, said = _ChunkShare(), []
    said += [share.at("actions", k, 10) for k in range(1, 11)] + [share.at("ball", 0, 100)]
    before = 0
    for end, passes in stretches:
        said += [share.at("ball", k, 100) for k in range(before + 1, int(end * 100) + 1)]
        said += [share.at("people", k, 7) for k in range(1, 8)]
        said += [share.at("passes", k, 3) for k in range(1, 4)] if passes else []
        before = int(end * 100)
    assert said == sorted(said) and 0 < said[0] < 0.2 and said[-1] == pytest.approx(1.0)
    assert max(b - a for a, b in zip(said, said[1:])) < 0.15

"""The ball's path through bounces and touches, read from one camera."""

from __future__ import annotations

import math

import numpy as np
import pytest

from backend.vision.calibration.camera_model.camera import look_at
from backend.vision.ground_positions.skeleton import INDEX, KEYPOINTS
from backend.vision.world.ball_path import (
    BOUNCE,
    TOUCH,
    Meeting,
    Sighting,
    drag_coefficient,
    kinks,
    meeting,
    read_path,
)
from backend.vision.world.models import BALL_DIAMETER_M, BALL_RADIUS_M

W, H, FPS = 1920, 1080, 25.0


def _camera(t: float = 0.0):
    """A main camera 21 m up, panning slowly."""
    return look_at([52.5, 21.0, 120.0], np.array([48.0 + 3.0 * t, 0.0, 34.0]), 3600.0, W, H)


def _fly(p, v, duration, h=0.001):
    """Places every ``h`` seconds of a flight with gravity and a ball's own drag."""
    p, v, out = np.array(p, float), np.array(v, float), []
    for _ in range(int(round(duration / h))):
        out.append(p.copy())
        speed = np.linalg.norm(v)
        v = v + h * (np.array([0.0, -9.81, 0.0]) - 0.053 * drag_coefficient(speed) * speed * v)
        p = p + h * v
    return out, p, v


def _seen(places, t0, noise=0.8, missing=(), seed=0, sizes=True):
    rng, out = np.random.default_rng(seed), []
    for k in range(len(places)):
        t = t0 + k / FPS
        if k in missing:
            continue
        cam = _camera(t)
        image = cam.project(np.asarray(places[k])[None])[0][0] + rng.normal(0, noise, 2)
        depth = float(cam.rotation[2] @ (np.asarray(places[k]) - cam.centre))
        size = cam.focal_px * BALL_DIAMETER_M / depth * math.exp(rng.normal(0, 0.1)) if sizes else None
        out.append(Sighting(t, tuple(image), cam, size))
    return out


def _bouncing():
    """A high ball that bounces twice; one place a frame, the incident frame 12
    frames after the first bounce, near the top of the second flight."""
    first, p, v = _fly((44.0, 4.0, 30.0), (9.0, 0.0, 2.0), 3.0)
    down = next(i for i, q in enumerate(first) if q[1] < BALL_RADIUS_M)
    _, p, v = _fly((44.0, 4.0, 30.0), (9.0, 0.0, 2.0), down * 0.001)
    second, *_ = _fly(p, (v[0] * 0.75, -v[1] * 0.6, v[2] * 0.75), 3.0)
    down2 = next(i for i, q in enumerate(second) if i > 50 and q[1] < BALL_RADIUS_M)
    _, p2, v2 = _fly(p, (v[0] * 0.75, -v[1] * 0.6, v[2] * 0.75), down2 * 0.001)
    third, *_ = _fly(p2, (v2[0] * 0.75, -v2[1] * 0.6, v2[2] * 0.75), 0.5)
    path = first[:down] + second[:down2] + third
    return path[::40], down // 40 + 12


def test_a_ball_between_two_bounces_is_read_at_its_height():
    places, at = _bouncing()
    reading = read_path(_seen(places, -at / FPS), _camera())
    truth = places[at][1]
    assert truth > 1.0 and reading.off_pitch > 0.95
    assert reading.height_m == pytest.approx(truth, abs=0.25) and abs(reading.height_m - truth) < 2 * reading.sigma_m
    before = [c for c in reading.best.changes if c.time_s < 0]
    assert before and before[-1].kind == BOUNCE and before[-1].time_s == pytest.approx(-12 / FPS, abs=0.05)


def test_a_bounce_that_is_not_seen_is_still_found():
    places, at = _bouncing()
    hidden = range(at - 14, at - 9)
    reading = read_path(_seen(places, -at / FPS, missing=hidden), _camera())
    assert reading.off_pitch > 0.9 and reading.height_m == pytest.approx(places[at][1], abs=0.35)


def test_a_rolling_ball_is_on_the_pitch():
    places = [np.array([44.0 + 0.32 * k, BALL_RADIUS_M, 30.0 - 0.1 * k]) for k in range(45)]
    reading = read_path(_seen(places, -20 / FPS), _camera())
    assert reading.off_pitch < 0.05 and reading.height_m == pytest.approx(BALL_RADIUS_M, abs=0.05)


def _header(seed=0, noise=1.5):
    """A long ball met at 2.2 m and headed back up."""
    back, *_ = _fly((50.0, 2.2, 32.0), (9.0, 4.0, -2.0), 0.7)
    on, *_ = _fly((50.0, 2.2, 32.0), (-10.0, 4.5, -3.0), 0.6)
    before = back[::40][1:][::-1]
    return _seen(before + on[::40], -len(before) / FPS, noise=noise, seed=seed, sizes=False)


def test_the_player_who_heads_it_settles_a_ball_nothing_else_does():
    seen = _header()
    head = Meeting(0.0, "det_004", "head", (50.0, 2.2, 32.0), 0.25)
    alone = read_path(seen, _camera())
    reading = read_path(seen, _camera(), lambda t: [head] if abs(t) < 0.03 else [])
    touch = min(reading.best.changes, key=lambda c: abs(c.time_s))
    assert touch.kind == TOUCH and touch.meeting is head
    assert reading.off_pitch > 0.95 and reading.height_m == pytest.approx(2.2, abs=0.2)
    # In the picture alone it could as well be bouncing on the pitch behind them.
    assert alone.off_pitch < 0.5


def test_chains_that_disagree_stay_in_the_error():
    seen = _header(noise=2.5, seed=3)[8:20]  # half a second: too short to tell much
    reading = read_path(seen, _camera())
    assert sum(c.probability for c in reading.chains) == pytest.approx(1.0)
    spread = max(c.height()[0] for c in reading.chains if c.probability > 0.1) - reading.height_m
    assert reading.sigma_m > 0.3 * spread


def test_too_few_detections_are_said():
    assert "at least" in read_path(_header()[:4], _camera())


def test_a_kink_is_found_where_the_ball_is_met():
    seen = _header(noise=0.8)
    assert min(abs(k) for k in kinks(seen, _camera())) < 1.5 / FPS


def test_the_ball_meets_the_part_it_is_on_as_far_away_as_the_player():
    cam, points = _camera(), np.zeros((len(KEYPOINTS), 3))
    body = {"Nose": 1.7, "L_Shoulder": 1.45, "R_Shoulder": 1.45, "L_Hip": 0.95, "R_Hip": 0.95, "L_Ankle": 0.1, "R_Ankle": 0.1}
    for name, height in body.items():
        points[INDEX[name]] = (*cam.project(np.array([[50.0, height, 32.0]]))[0][0], 0.9)
    box = (points[INDEX["Nose"], 0] - 20, points[INDEX["Nose"], 1] - 10, points[INDEX["Nose"], 0] + 20, points[INDEX["L_Ankle"], 1] + 5)
    ball = tuple(cam.project(np.array([[50.0, 1.85, 32.0]]))[0][0])
    m = meeting(0.0, cam, ball, "det_001", box, points, (50.0, 32.0), 0.1)
    assert m.part == "head" and m.position_m == pytest.approx((50.0, 1.85, 32.0), abs=0.05)
    far = tuple(cam.project(np.array([[53.0, 1.85, 32.0]]))[0][0])
    assert meeting(0.0, cam, far, "det_001", box, points, (50.0, 32.0), 0.1) is None

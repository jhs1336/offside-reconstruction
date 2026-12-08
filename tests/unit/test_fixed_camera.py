"""A fixed camera: carrying a calibration from one frame to another by
matching what the two frames show."""

from __future__ import annotations

import cv2
import numpy as np

from backend.vision.calibration import homography as hg
from backend.vision.calibration.fixed_camera import carry, match_frames


def scenery(width: int = 1280, height: int = 720, seed: int = 0) -> np.ndarray:
    """A textured scene: random blobs and lines, like stands and trees."""
    rng = np.random.default_rng(seed)
    image = np.full((height, width, 3), (60, 120, 60), np.uint8)
    for _ in range(400):
        centre = (int(rng.integers(0, width)), int(rng.integers(0, height)))
        colour = tuple(int(c) for c in rng.integers(0, 255, 3))
        if rng.random() < 0.5:
            cv2.circle(image, centre, int(rng.integers(3, 25)), colour, -1)
        else:
            end = (centre[0] + int(rng.integers(-80, 80)), centre[1] + int(rng.integers(-80, 80)))
            cv2.line(image, centre, end, colour, int(rng.integers(1, 5)))
    return cv2.GaussianBlur(image, (3, 3), 0)


def pan_and_zoom(width: int, height: int, pan_deg: float, tilt_deg: float, zoom: float) -> np.ndarray:
    """``K2 R K1^-1`` for a camera turning about its own centre."""
    f = 1000.0
    k1 = np.array([[f, 0, width / 2], [0, f, height / 2], [0, 0, 1]])
    k2 = np.array([[f * zoom, 0, width / 2], [0, f * zoom, height / 2], [0, 0, 1]])
    p, t = np.radians(pan_deg), np.radians(tilt_deg)
    r = np.array([[np.cos(p), 0, np.sin(p)], [0, 1, 0], [-np.sin(p), 0, np.cos(p)]]) @ \
        np.array([[1, 0, 0], [0, np.cos(t), -np.sin(t)], [0, np.sin(t), np.cos(t)]])
    return k2 @ r @ np.linalg.inv(k1)


def test_a_pan_tilt_and_zoom_is_recovered() -> None:
    reference = scenery()
    true = pan_and_zoom(1280, 720, 6.0, -2.0, 1.15)
    frame = cv2.warpPerspective(reference, true, (1280, 720))
    match = match_frames(reference, frame)
    assert match is not None and match.inliers > 100
    probe = np.array([[300.0, 200.0], [640.0, 360.0], [1000.0, 500.0]])
    assert np.abs(hg.apply(match.homography, probe) - hg.apply(true, probe)).max() < 1.0


def test_a_calibration_is_carried_to_the_other_frame() -> None:
    reference = scenery()
    true = pan_and_zoom(1280, 720, -4.0, 1.0, 0.9)
    frame = cv2.warpPerspective(reference, true, (1280, 720))
    h_ref = np.array([[8.0, -3.0, 300.0], [0.5, 2.0, 200.0], [0.0005, -0.004, 1.0]])
    match = match_frames(reference, frame)
    carried = carry(h_ref, match)
    pitch = np.array([[20.0, 10.0], [40.0, 30.0], [60.0, 50.0]])
    expected = hg.apply(true @ h_ref, pitch)
    assert np.abs(hg.apply(carried, pitch) - expected).max() < 1.5


def test_unrelated_frames_do_not_match() -> None:
    assert match_frames(scenery(seed=1), scenery(seed=2)) is None

"""Keeping only lines of chosen colours for the pitch detectors."""

from __future__ import annotations

import cv2
import numpy as np
import pytest
from pydantic import ValidationError

from backend.vision.calibration.line_colours import (
    LineColourFilter,
    apply_line_colours,
    sample_line_colour,
)

GRASS = (40, 120, 50)  # BGR
WHITE = (235, 235, 235)
YELLOW = (40, 210, 230)
RED = (40, 40, 200)


def ground() -> np.ndarray:
    """Grass with a white line, a yellow line, and a red disc (a player)."""
    rng = np.random.default_rng(0)
    image = np.clip(np.array(GRASS, np.float32) + rng.normal(0, 4, (360, 640, 3)), 0, 255).astype(np.uint8)
    cv2.line(image, (20, 60), (620, 120), WHITE, 4)
    cv2.line(image, (40, 300), (600, 200), YELLOW, 4)
    cv2.circle(image, (450, 320), 14, RED, -1)
    return image


def yellow_v(u: int) -> int:
    return round(300 - (u - 40) * 100 / 560)


def colour_at(image: np.ndarray, u: int, v: int) -> np.ndarray:
    return image[v, u].astype(int)


def near(a: np.ndarray, b, tol: int) -> bool:
    return bool(np.all(np.abs(a - np.array(b)) <= tol))


def hex_of(bgr) -> str:
    b, g, r = bgr
    return f"#{r:02x}{g:02x}{b:02x}"


def test_the_chosen_colour_turns_white_and_other_lines_turn_to_grass() -> None:
    image = ground()
    out = apply_line_colours(image, LineColourFilter(colours=(hex_of(YELLOW),)))
    assert near(colour_at(out, 320, yellow_v(320)), (255, 255, 255), 0)  # on the yellow line
    assert near(colour_at(out, 320, 90), GRASS, 20)  # the white line is gone
    # Nothing of the player is taken for a line.
    assert not (out[300:341, 430:471] == 255).all(axis=2).any()


def test_keeping_white_removes_the_coloured_line() -> None:
    image = ground()
    out = apply_line_colours(image, LineColourFilter(colours=(hex_of(WHITE),)))
    assert near(colour_at(out, 320, 90), (255, 255, 255), 0)
    assert near(colour_at(out, 320, yellow_v(320)), GRASS, 25)


def test_a_blob_of_the_chosen_colour_is_not_a_line() -> None:
    image = ground()
    out = apply_line_colours(image, LineColourFilter(colours=(hex_of(RED),)))
    assert not (out == 255).all(axis=2).any()


def test_no_filter_leaves_the_frame_alone() -> None:
    image = ground()
    assert apply_line_colours(image, None) is image


def test_sampling_finds_the_line_beside_the_click() -> None:
    image = ground()
    on = sample_line_colour(image, 320, yellow_v(320) + 4)
    assert on.contrast > 30
    assert abs(on.v - yellow_v(320)) <= 2
    r, g, b = (int(on.colour[i:i + 2], 16) for i in (1, 3, 5))
    assert near(np.array((b, g, r)), YELLOW, 25)
    off = sample_line_colour(image, 320, 330)
    assert off.contrast < 12


def test_filter_validation_and_fingerprint() -> None:
    f = LineColourFilter(colours=["#FFEE00", "#ffffff"])
    assert f.colours == ("#ffee00", "#ffffff")
    assert f.fingerprint() != LineColourFilter(colours=("#ffee00",)).fingerprint()
    assert f.fingerprint() != LineColourFilter(colours=f.colours, tolerance=40).fingerprint()
    with pytest.raises(ValidationError):
        LineColourFilter(colours=("yellow",))
    with pytest.raises(ValidationError):
        LineColourFilter(colours=())

"""The ball of a pass where it was seen only faintly: hand-made paths."""

from __future__ import annotations

import numpy as np

from backend.vision.passes.faint import add_faint
from backend.vision.passes.linking import LinkSettings, next_touches, passed_by
from backend.vision.passes.scoring import Touch
from backend.vision.passes.trajectory import BallObservations, TrajectoryEvent

N, SIZE = 30, 12.0


def path(f: int, speed: float = 20.0) -> tuple[float, float]:
    return 100.0 + speed * f, 300.0


def seen(frames, speed: float = 20.0, pan: float = 0.0) -> BallObservations:
    out = BallObservations.empty(N)
    out.warps[1:, 0, 2] = -pan
    for f in frames:
        x, y = path(f, speed)
        out.positions[f], out.sizes[f] = (x - pan * f, y), SIZE
    return out


def faint(frames, speed: float = 20.0, pan: float = 0.0, score: float = 0.2, off: float = 0.0) -> list[np.ndarray]:
    """The ball in ``frames``, and in every frame a sock that scores more."""
    return [np.array([[50.0, 600.0, SIZE, SIZE, 0.35]]
                     + ([[path(f, speed)[0] - pan * f, 300.0 + off, SIZE, SIZE, score]] if f in frames else []))
            for f in range(N)]


def known(o: BallObservations) -> list[int]:
    return np.flatnonzero(np.isfinite(o.positions[:, 0])).tolist()


def test_a_moving_ball_is_followed_back_to_where_it_was_played() -> None:
    before = seen(range(15, 25))
    after = add_faint(before, faint(range(5, 15)))
    assert known(after) == list(range(5, 25)) and known(before) == list(range(15, 25))
    assert np.allclose(after.positions[5], path(5))


def test_the_cameras_motion_is_taken_out() -> None:
    assert known(add_faint(seen(range(15, 25), pan=15), faint(range(5, 15), pan=15))) == list(range(5, 25))


def test_a_few_unseen_frames_are_stepped_over_and_more_are_not() -> None:
    after = add_faint(seen(range(15, 25)), faint([13, 12, 11, 7]))
    assert known(after) == [11, 12, 13, *range(15, 25)]


def test_what_is_off_the_path_too_faint_or_still_is_not_the_ball() -> None:
    ball = seen(range(15, 25))
    assert known(add_faint(ball, faint(range(15), off=40))) == list(range(15, 25))
    assert known(add_faint(ball, faint(range(15), score=0.05))) == list(range(15, 25))
    assert known(add_faint(seen(range(15, 25), speed=0.5), faint(range(15), speed=0.5))) == list(range(15, 25))
    assert known(add_faint(seen([20, 21]), faint(range(20)))) == [20, 21]


def test_nothing_is_followed_across_a_cut() -> None:
    ball = seen(range(15, 25))
    ball.cuts[12] = True
    assert known(add_faint(ball, faint(range(15)))) == list(range(12, 25))


def touch(frame: int, angle: float, faster: float, confidence: float) -> Touch:
    event = TrajectoryEvent(time=frame, frame=frame, point=(0, 0), gain=50, f_stat=5, velocity_in=(10, 0),
                            velocity_out=(10 * faster, 0), delta_v=0, angle_deg=angle, speed_in_ms=None,
                            speed_out_ms=None, ball_size_px=None, points_before=6, points_after=6, gap_before=1,
                            gap_after=1, residual_px=1, kick=False, shot=0)
    return Touch(frame=frame, time=frame, point=(0, 0), confidence=confidence, kind="pass", track_id=None, part=None,
                 box=(0, 0, 10, 20), frame_source="trajectory", event=event, interaction=None)


def test_somebody_the_ball_rolls_past_neither_ends_nor_starts_a_pass() -> None:
    past = touch(8, angle=2, faster=0.85, confidence=0.31)
    assert passed_by(past)
    for other in (touch(8, 40, 0.85, 0.31), touch(8, 2, 0.3, 0.31), touch(8, 2, 0.85, 0.8)):
        assert not passed_by(other)
    ends = touch(20, 90, 0.4, 0.9)
    assert next_touches([touch(0, 140, 3, 0.9), past, ends], LinkSettings()) == [(0, 20), (2, None)]

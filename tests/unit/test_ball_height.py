"""How far off the height of a ball called on the pitch may be: by what the
call rests on, and by the foot that plays it."""

from __future__ import annotations

import numpy as np
import pytest

from backend.vision.offside.ball_height import GROUND_SIGMA_M, FootReading, foot_reading, ground_sigma, height_doubt
from backend.vision.world.models import BALL_RADIUS_M, BallHypothesis, BallReconstruction, BallTrajectory
from tests.unit.test_offside import KEEPER, person, placed, run

#: Low and far, as at the side of a small ground: 10 m along the ray is 1 m of height.
CAMERA = np.array([50.0, 4.0, 70.0])
FOOT = {"right_ankle": (0.0, 0.08, 0.0), "right_heel": (-0.05, 0.03, 0.0), "right_big_toe": (0.2, 0.03, 0.0)}


def reading(evidence: float | None = None, on: str | None = None, rms: float = 1.0) -> BallReconstruction:
    path = None if evidence is None else BallTrajectory(
        model="rolling", pieces=["rolling"], frames=(0, 20), observations=20, rms_px=rms, outliers=0,
        flight_evidence=evidence, position_m=(0, 0.11, 0), velocity_m_s=(5, 0, 0), speed_m_s=5, path=[])
    seen = [] if on is None else [BallHypothesis(kind="contact", height_m=0.11, sigma_m=0.1, key=on, detail="")]
    return BallReconstruction(state="ground", method="ground_plane", height_m=BALL_RADIUS_M, automatic_state="ground",
                              automatic_height_m=BALL_RADIUS_M, hypotheses=seen, trajectory=path)


def test_what_the_call_rests_on_says_how_wrong_it_can_be() -> None:
    assert ground_sigma(reading(-12)) == GROUND_SIGMA_M["rolling"]
    assert ground_sigma(reading(-3, on="a")) == ground_sigma(reading(on="a")) == GROUND_SIGMA_M["player"]
    assert ground_sigma(reading(30)) == GROUND_SIGMA_M["alone"]
    # A path that does not fit the ball says nothing of how it moves.
    assert ground_sigma(reading(-12, rms=19)) == GROUND_SIGMA_M["alone"]


def test_a_ball_at_the_foot_is_read_there_and_one_beyond_it_is_not() -> None:
    who = placed(person("a", 50, 0, z=10.0), FOOT)
    at_foot = foot_reading(np.array([50.1, 0.11, 10.1]), CAMERA, who)
    assert at_foot is not None and at_foot.side == "right" and at_foot.height_m == pytest.approx(0.11, abs=0.03)
    assert at_foot.sigma_m < 0.05  # a camera this low: 25 cm along the ray are 2 cm of height
    assert foot_reading(np.array([51.0, 0.11, 10.0]), CAMERA, who) is None  # a metre beside it
    assert foot_reading(np.array([50.1, 0.11, 7.0]), CAMERA, who) is None  # behind it, seen just above
    assert foot_reading(np.array([50.1, 0.11, 10.1]), CAMERA, placed(person("a", 50, 0, z=10.0))) is None  # no body


def test_a_foot_that_agrees_makes_the_height_surer_and_one_that_does_not_less_sure() -> None:
    def foot(height: float) -> FootReading:
        return FootReading("a", "left", height, 0.05, 0.1)

    assert height_doubt(0.15, None) == 0.15
    assert height_doubt(0.15, foot(0.11)) == pytest.approx(0.047, abs=0.002)
    assert height_doubt(0.07, foot(0.40)) > 0.15


def test_the_margin_takes_the_doubt_where_the_ball_sets_the_line() -> None:
    people = [KEEPER, person("d92", 92, 1), person("a", 97, 0)]

    def ball(r: BallReconstruction):
        return run(people, ball=(95.0, 0.11, 30.0), reading=r).ball

    assert ball(reading(-12)).height_doubt_m == GROUND_SIGMA_M["rolling"] and ball(reading(-12)).at_foot_of is None
    assert ball(reading(-12).model_copy(update={"method": "manual"})).height_doubt_m is None

    passer = person("p", 94.9, 0, z=30.0)
    tied = run([*people, passer], ball=(95.0, 0.11, 30.0), reading=reading(on="p"), bodies={"p": placed(passer, FOOT)}).ball
    assert tied.at_foot_of == "p" and tied.height_doubt_m < GROUND_SIGMA_M["player"]



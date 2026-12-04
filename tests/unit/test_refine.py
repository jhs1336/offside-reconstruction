"""Stage 2 of pass detection (``passes.refine``) on synthetic kicks: the
window's frames ranked, weak detections taken on the fitted paths (and a
ball at rest before an onset), the toucher's foot followed, the frame
model fitted, and the touches' frames replaced."""

from __future__ import annotations

import numpy as np
import pytest

from backend.vision.ground_positions.skeleton import INDEX
from backend.vision.passes.interaction import PersonPose
from backend.vision.passes.models import TouchRecord
from backend.vision.passes.pipeline import refinement_record
from backend.vision.passes.refine import (
    FRAME_FEATURES,
    FrameModel,
    RefineSettings,
    feature_matrix,
    fit_frame_model,
    hand_frame_model,
    refine,
)
from backend.vision.passes.touches import find_touches, refine_touches
from backend.vision.passes.trajectory import BallObservations, TrajectorySettings, detect_events

TAU = 20.3
CONTACT = 20  # floor(TAU + 0.5)
POINT = np.array([500.0, 300.0])
N = 50


def ball(k: float) -> np.ndarray:
    before, after = np.array([3.0, 1.0]), np.array([-12.0, 6.0])
    return POINT + (before if k < TAU else after) * (k - TAU)


def observations(hide=(), noise: float = 1.0, seed: int = 0) -> BallObservations:
    rng = np.random.default_rng(seed)
    out = BallObservations.empty(N)
    for k in range(N):
        if k not in hide:
            out.positions[k] = ball(k) + rng.normal(0, noise, 2)
            out.sizes[k] = 12.0
    return out


def foot(k: int) -> np.ndarray:
    """The kicker's foot: swinging in, on the ball at the contact frame,
    following through more slowly than the ball."""
    return ball(TAU) + (np.array([-5.0, 0.0]) if k < CONTACT else np.array([-3.0, 1.0])) * (k - CONTACT) + (0, 2)


def kicker(k: int) -> PersonPose:
    fx, fy = foot(k)
    pose = np.zeros((52, 3))
    for name in ("R_Ankle", "r_toe", "r_big_toe", "r_calc"):
        pose[INDEX[name]] = (fx, fy, 0.9)
    return PersonPose(None, np.array([fx - 25, fy - 95, fx + 25, fy + 5], float), pose)


def bystander() -> PersonPose:
    return PersonPose(None, np.array([900.0, 100.0, 950.0, 200.0]), None)


PEOPLE = {k: [bystander(), kicker(k)] for k in range(N)}


def kick_touch(obs: BallObservations):
    touches = find_touches(obs, PEOPLE)
    kick, = [t for t in touches if abs(t.time - TAU) < 1.5]
    return kick


def test_the_contact_frame_is_the_most_likely_and_listed_first() -> None:
    obs = observations()
    kick = kick_touch(obs)
    r = refine(kick.frame, kick.event, obs, PEOPLE, model=hand_frame_model())
    assert r is not None
    assert [f.frame for f in r.frames] == list(range(kick.frame - 4, kick.frame + 5))
    assert sum(f.probability for f in r.frames) == pytest.approx(1.0, abs=1e-3)
    assert r.best == CONTACT and r.candidates[0] == CONTACT
    assert r.contact_time == pytest.approx(TAU, abs=0.5)
    at = next(f for f in r.frames if f.frame == CONTACT)
    # The toucher is the kicker, followed through the window by box overlap.
    assert at.part == "right_foot" and at.distance < 0.05 and at.box is not None
    assert all(f.box is not None for f in r.frames)
    assert at.break_mass == max(f.break_mass for f in r.frames)


def test_weak_candidates_on_the_path_fill_the_frames_the_tracker_missed() -> None:
    hidden = range(17, 24)
    obs = observations(hide=hidden)
    kick = kick_touch(obs)
    candidates = [np.zeros((0, 5)) for _ in range(N)]
    for k in hidden:
        x, y = ball(k)
        candidates[k] = np.array([[x + 1, y - 1, 12, 12, 0.15],  # the ball, weak
                                  [x + 200, y, 12, 12, 0.35]])  # something else, stronger
    r = refine(kick.frame, kick.event, obs, PEOPLE, candidates, model=hand_frame_model())
    taken = {f.frame: f for f in r.frames if f.ball_source == "weak"}
    assert r.weak >= 5 and taken
    for f in taken.values():
        assert np.hypot(*(np.array(f.ball) - ball(f.frame))) < 3
    # Without them the window's hidden frames are the path's prediction.
    plain = refine(kick.frame, kick.event, obs, PEOPLE, None, model=hand_frame_model())
    assert plain.weak == 0 and {f.ball_source for f in plain.frames if f.frame in hidden} == {"path"}
    assert abs(r.best - CONTACT) <= 1


def test_a_ball_at_rest_before_an_onset_is_found_on_its_path() -> None:
    obs = BallObservations.empty(N)
    candidates = [np.zeros((0, 5)) for _ in range(N)]
    for k in range(N):
        if k <= CONTACT:  # at rest at the kicker's feet: weak, not tracked
            candidates[k] = np.array([[*POINT, 12, 12, 0.12]])
        else:
            obs.positions[k] = POINT + np.array([-12.0, 6.0]) * (k - CONTACT)
            obs.sizes[k] = 12.0
    event, = detect_events(obs, TrajectorySettings())
    assert event.onset
    r = refine(event.frame, event, obs, None, candidates, model=hand_frame_model())
    rest = [f for f in r.frames if f.frame <= CONTACT]
    assert rest and all(f.ball_source == "weak" for f in rest)


def test_the_frame_model_learns_which_feature_marks_the_label() -> None:
    rng = np.random.default_rng(1)
    groups = []
    for _ in range(40):
        x = rng.normal(0, 1, (9, len(FRAME_FEATURES)))
        y = int(rng.integers(0, 9))
        x[:, FRAME_FEATURES.index("nearest")] = 0.0
        x[y, FRAME_FEATURES.index("nearest")] = 1.0
        groups.append((x, y))
    model = fit_frame_model(groups, FRAME_FEATURES, l2=1.0)
    assert model.weights[FRAME_FEATURES.index("nearest")] > 2.0
    assert all(int(np.argmax(model.probabilities(x))) == y for x, y in groups)
    again = FrameModel.from_json(model.to_json())
    assert np.allclose(again.weights, model.weights)


def test_refined_touches_keep_stage_one_frame_and_are_stored() -> None:
    obs = observations()
    touches = find_touches(obs, PEOPLE)
    stage1 = {id(t): t.frame for t in touches}
    out = refine_touches(touches, obs, PEOPLE, model=hand_frame_model())
    kick, = [t for t in out if abs(t.time - TAU) < 1.5]
    assert kick.frame_source == "refined" and kick.stage1_frame == stage1[id(kick)] and kick.frame == CONTACT
    record = refinement_record(kick, first=100)
    assert record.first_frame_index == 100 + kick.stage1_frame - 4 and record.candidates[0] == 100 + CONTACT
    assert TouchRecord.model_validate({
        "id": "t1", "frame_index": 100 + kick.frame, "contact_time": 100 + kick.time, "frame_source": "refined",
        "confidence": kick.confidence, "shown": True, "kind": kick.kind, "refinement": record.model_dump(),
    }).refinement is not None
    # Below the minimum confidence, stage 1's frame stays.
    fresh = find_touches(obs, PEOPLE)
    kept = refine_touches(fresh, obs, PEOPLE, model=hand_frame_model(), min_confidence=1.1)
    assert all(t.refinement is None and t.frame_source != "refined" for t in kept)


def test_features_are_finite_without_people_or_spotter() -> None:
    obs = observations()
    kick = kick_touch(obs)
    r = refine(kick.frame, kick.event, obs, None, model=hand_frame_model(), settings=RefineSettings(radius=2))
    x = feature_matrix(r)
    assert x.shape == (5, len(FRAME_FEATURES)) and np.isfinite(x).all()
    assert all(f.box is None for f in r.frames)

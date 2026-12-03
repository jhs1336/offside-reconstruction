"""Pass / touch detection on synthetic paths and people: breaks in the
ball's path (kicks, hidden contacts, a panning camera, onsets; none for a
straight or lofted ball), who is at them, scoring, and the contact labels."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from backend.vision.ground_positions.skeleton import INDEX
from backend.vision.passes.interaction import PersonPose, interact
from backend.vision.evaluation.pass_detection_benchmark import false_cause, frame_source
from backend.vision.passes.labels import (
    ClipContactLabels,
    ContactLabel,
    LabelPathError,
    label_path,
    load_labels,
    load_split_labels,
    merge_ranges,
    save_labels,
)
from backend.vision.passes.scoring import (
    TRAJECTORY_FEATURES,
    contact_frame,
    fit_model,
    hand_model,
    touch_kind,
)
from backend.vision.passes.touches import find_touches
from backend.vision.passes.trajectory import BallObservations, TrajectorySettings, detect_events

TAU = 20.3


def observations(path, n: int = 60, hide=(), warp=None, size: float = 12.0, noise: float = 1.5,
                 seed: int = 0) -> BallObservations:
    rng = np.random.default_rng(seed)
    out = BallObservations.empty(n)
    for k in range(n):
        out.positions[k] = np.asarray(path(k), float) + rng.normal(0, noise, 2)
        out.sizes[k] = size
        if warp is not None:
            out.warps[k] = warp
    for k in hide:
        out.positions[k] = np.nan
    return out


def kick(k: float) -> np.ndarray:
    before, after = np.array([3.0, 1.0]), np.array([-12.0, 6.0])
    return np.array([500.0, 300.0]) + (before if k < TAU else after) * (k - TAU)


# --- trajectory ---------------------------------------------------------


def test_a_kick_is_one_break_at_its_time() -> None:
    events = detect_events(observations(kick))
    assert len(events) == 1
    e = events[0]
    assert abs(e.time - TAU) <= 0.5 and e.frame in (20, 21)
    assert np.allclose(e.velocity_out, (-12, 6), atol=1.5) and np.allclose(e.point, kick(TAU), atol=4)
    assert e.speed_out_ms is not None and not e.onset


def test_a_kick_hidden_at_contact_is_bridged() -> None:
    e, = detect_events(observations(kick, hide=range(19, 22)))
    assert abs(e.time - TAU) <= 1.0 and e.gap_before >= 1 and e.gap_after >= 1


def test_the_camera_motion_is_taken_out() -> None:
    panning = observations(lambda k: kick(k) + np.array([-8.0 * k, 0.0]), warp=[[1, 0, -8], [0, 1, 0]])
    e, = detect_events(panning)
    assert abs(e.time - TAU) <= 0.5 and np.allclose(e.velocity_out, (-12, 6), atol=1.5)
    # Without the camera's motion the ball is still found to break, but its own velocity is wrong.
    unaware = observations(lambda k: kick(k) + np.array([-8.0 * k, 0.0]))
    assert not np.allclose(detect_events(unaware)[0].velocity_out, (-12, 6), atol=1.5)


@pytest.mark.parametrize("path", [
    lambda k: (100 + 6 * k, 500 - 2 * k),  # rolling straight
    lambda k: (100 + 6 * k, 500 - 12 * k + 0.31 * k * k),  # lofted: curves under gravity
])
def test_no_break_in_a_smooth_path(path) -> None:
    assert detect_events(observations(path, size=14)) == []


def test_two_touches() -> None:
    def path(k: float) -> np.ndarray:
        if k < 36.6:
            return kick(k)
        return kick(36.6) + np.array([8.0, 8.0]) * (k - 36.6)

    times = [e.time for e in detect_events(observations(path))]
    assert len(times) == 2 and abs(times[0] - TAU) <= 0.5 and abs(times[1] - 36.6) <= 0.6


def test_no_fit_across_a_cut() -> None:
    o = observations(kick)
    o.cuts[20] = True
    events = detect_events(o)
    assert all(abs(e.time - TAU) > 1.5 for e in events if not e.onset)


def test_an_onset_after_a_hidden_ball() -> None:
    def path(k: float) -> np.ndarray:
        return np.array([500.0, 300.0]) + (np.zeros(2) if k < TAU else np.array([10.0, -4.0]) * (k - TAU))

    o = observations(path, hide=range(12, 22))  # hidden behind the kicker, then already moving
    # The resting ball is near enough to fit a break across the gap...
    assert any(abs(e.time - TAU) <= 1.5 for e in detect_events(o))
    # ...and when it is not, the path's start is an onset.
    o = observations(path, hide=range(6, 22))
    events = detect_events(o, TrajectorySettings(max_span=8))
    onset = [e for e in events if e.onset]
    assert len(onset) == 1 and onset[0].time == pytest.approx(21.5)
    assert np.allclose(onset[0].velocity_out, (10, -4), atol=1.5)
    # A path seen from a shot's first frames is not an onset: the ball was
    # simply in another shot before.
    moving = observations(lambda k: np.array([500.0, 300.0]) + np.array([10.0, -4.0]) * k, hide=range(0, 2))
    assert not any(e.onset for e in detect_events(moving))


def test_settings_change_sensitivity() -> None:
    def soft(k: float) -> np.ndarray:
        return np.array([500.0, 300.0]) + (np.array([2.0, 0.0]) if k < TAU else np.array([3.0, 1.0])) * (k - TAU)

    loose = TrajectorySettings(min_gain=1.0, noise_px=1.0)
    assert len(detect_events(observations(soft, noise=0.5), loose)) >= 1


# --- interaction --------------------------------------------------------


def person(box, foot=None, head=None, track=None, conf=0.9) -> PersonPose:
    pose = np.zeros((52, 3))
    if foot is not None:
        for name in ("R_Ankle", "r_toe", "r_big_toe", "r_calc"):
            pose[INDEX[name]] = (*foot, conf)
    if head is not None:
        for name in ("Nose", "L_Eye", "R_Eye"):
            pose[INDEX[name]] = (*head, conf)
    return PersonPose(track, np.array(box, float), pose)


def test_the_player_whose_foot_is_at_the_contact() -> None:
    kicker = person([480, 200, 520, 310], foot=(502, 303), head=(500, 210), track=4)
    other = person([600, 200, 640, 310], foot=(620, 305), head=(620, 210), track=9)
    people = {f: [kicker, other] for f in range(15, 26)}
    found = interact(TAU, (500.0, 300.0), (-12.0, 6.0), people)
    assert found.track_id == 4 and found.part == "right_foot" and found.distance < 0.05
    assert found.people_near == 1 and not np.isfinite(found.second_distance)


def test_a_header_and_nobody() -> None:
    header = person([480, 300, 520, 410], foot=(500, 405), head=(501, 302), track=2)
    found = interact(10.0, (500.0, 300.0), (5.0, 0.0), {f: [header] for f in range(8, 13)})
    assert found.part == "head"
    far = person([900, 300, 940, 410], foot=(920, 405), track=3)
    nobody = interact(10.0, (500.0, 300.0), (5.0, 0.0), {f: [far] for f in range(8, 13)})
    assert nobody.track_id is None and not np.isfinite(nobody.distance) and nobody.features()["found"] == 0.0


def test_the_foot_swings_the_way_the_ball_goes() -> None:
    people = {f: [person([480, 200, 520, 310], foot=(490 + 3 * (f - 20), 303), track=1)] for f in range(17, 24)}
    found = interact(20.0, (490.0, 303.0), (10.0, 0.0), people)
    assert found.foot_speed > 0 and found.foot_agreement > 0.9
    backwards = interact(20.0, (490.0, 303.0), (-10.0, 0.0), people)
    assert backwards.foot_agreement < -0.9


def test_the_frame_the_foot_meets_the_ball() -> None:
    people = {f: [person([480, 200, 520, 310], foot=(500, 303), track=1)] for f in range(15, 26)}
    ball = {f: (500.0 + 20 * (f - 21), 303.0) for f in range(15, 26)}
    found = interact(20.6, (500.0, 303.0), (20.0, 0.0), people, ball=ball)
    assert found.closest_frame == 21 and found.closest_distance < 0.01


# --- scoring and touches ------------------------------------------------


def test_contact_frame_rules_and_kind() -> None:
    e, = detect_events(observations(kick, size=6))  # 12 px a frame at 6 px across: 11 m/s
    assert contact_frame(e, None) == (e.frame, "trajectory")
    people = {f: [person([480, 200, 520, 310], foot=(500, 303), track=1)] for f in range(15, 26)}
    found = interact(e.time, e.point, e.velocity_out, people, ball={21: (500.0, 303.0)})
    assert contact_frame(e, found, "interaction") == (21, "interaction")
    assert contact_frame(e, found, "combined")[0] in (e.frame, 21)
    assert touch_kind(e) == "pass"


def test_find_touches_with_and_without_people() -> None:
    o = observations(kick)
    alone = find_touches(o)
    assert len(alone) == 1 and alone[0].part is None and 0 <= alone[0].confidence <= 1
    people = {f: [person([480, 200, 520, 310], foot=tuple(kick(f) + [2, 3]), track=7)] for f in range(60)}
    touches = find_touches(o, people)
    assert touches[0].track_id == 7 and touches[0].part == "right_foot"
    assert touches[0].confidence >= alone[0].confidence


def test_fit_model_learns_the_separating_feature() -> None:
    rng = np.random.default_rng(1)
    y = rng.integers(0, 2, 200).astype(float)
    x = rng.normal(0, 1, (200, len(TRAJECTORY_FEATURES)))
    x[:, 0] += 3 * y
    model = fit_model(x, y, TRAJECTORY_FEATURES)
    p = model.probability(x)
    assert np.mean((p > 0.5) == (y > 0.5)) > 0.85 and model.weights[0] > 0
    again = type(model).from_json(model.to_json())
    assert np.allclose(again.probability(x), p)
    assert hand_model(False).provenance["source"].startswith("hand-set")


# --- labels -------------------------------------------------------------


def test_labels_round_trip_in_frame_order(tmp_path: Path) -> None:
    labels = ClipContactLabels(split="valid", clip="SNGS-021", frames_labelled=100, complete=True,
                               labels=[ContactLabel(frame=50, kind="head"), ContactLabel(frame=5)])
    saved = save_labels(labels, tmp_path)
    assert [label.frame for label in saved.labels] == [5, 50] and saved.updated_at is not None
    assert load_labels("valid", "SNGS-021", tmp_path) == saved
    assert list(load_split_labels("valid", tmp_path)) == ["SNGS-021"]
    incomplete = labels.model_copy(update={"clip": "SNGS-025", "complete": False})
    save_labels(incomplete, tmp_path)
    assert list(load_split_labels("valid", tmp_path)) == ["SNGS-021"]
    assert len(load_split_labels("valid", tmp_path, complete_only=False)) == 2
    with pytest.raises(ValueError):
        save_labels(labels.model_copy(update={"labels": [ContactLabel(frame=100)]}), tmp_path)


def test_seen_ranges_merge_and_count() -> None:
    assert merge_ranges([(5, 9), (0, 2), (3, 3), (12, 11)]) == [(0, 3), (5, 9), (11, 12)]
    labels = ClipContactLabels(split="valid", clip="SNGS-021", frames_labelled=10, seen=[(5, 20), (0, 1)])
    assert labels.seen_frames() == 7


def test_why_a_false_touch_was_found() -> None:
    e, = detect_events(observations(kick))
    alone, = find_touches(observations(kick))
    on_ball = {f: np.asarray(kick(f)) for f in range(60)}
    assert false_cause(alone, on_ball) == "other"
    assert false_cause(alone, {}) == "no ball"
    assert false_cause(alone, {f: p + 200 for f, p in on_ball.items()}) == "tracker error"
    far = person([900, 200, 940, 310], foot=(920, 305), track=1)
    nobody, = find_touches(observations(kick), {f: [far] for f in range(60)})
    assert nobody.part is None and false_cause(nobody, on_ball) == "nobody near"
    assert frame_source(alone) == "trajectory" and e.frame == alone.frame


@pytest.mark.parametrize("split,clip", [("train", "SNGS-021"), ("valid", "../x"), ("valid", "SNGS-021/../a")])
def test_label_paths_are_checked(split: str, clip: str, tmp_path: Path) -> None:
    with pytest.raises(LabelPathError):
        label_path(split, clip, tmp_path)

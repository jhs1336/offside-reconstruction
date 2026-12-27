"""Whom a pass was for, and passes made of touches: hand-made flights with a
known receiver."""

from __future__ import annotations

import numpy as np
import pytest

from backend.vision.passes.interaction import Interaction, PersonPose
from backend.vision.passes.linking import find_passes, flight_frames, follow_people, next_touches
from backend.vision.passes.receiver import (
    FEATURES, PersonPath, candidate_features, default_receiver_model, fit_receiver_model, nearest_to,
    predict_receiver, watch_flight,
)
from backend.vision.passes.scoring import Touch
from backend.vision.passes.trajectory import BallObservations

N, H = 60, 90.0
RED, BLUE = np.eye(2)


def box(x: float, y: float) -> tuple[float, float, float, float]:
    """Someone 90 px tall whose feet are at (x, y)."""
    return x - 18, y - H, x + 18, y


def standing(x: float, y: float, team: int | None, vx: float = 0.0, frames=range(N)) -> PersonPath:
    return PersonPath({f: box(x + vx * f, y) for f in frames}, team)


def ball(path, frames=range(N), pan: float = 0.0) -> BallObservations:
    """``path``: frame -> (x, y); ``pan``: the camera's motion, px a frame."""
    out = BallObservations.empty(N)
    for f in frames:
        x, y = path(f)
        out.positions[f] = x + pan * f, y
        out.sizes[f] = 11
    out.warps[1:, 0, 2] = pan
    return out


def rolling(f: int) -> tuple[float, float]:
    """At rest at (200, 500), then right at 12 px a frame from frame 10."""
    return 200 + 12 * max(f - 10, 0), 500


#: ``near`` stands beside the passer, ``far`` where the ball goes.
PEOPLE = {"passer": standing(195, 505, 0), "near": standing(230, 580, 0), "far": standing(560, 503, 0),
          "opponent": standing(400, 460, 1)}


def test_the_one_the_ball_goes_to_not_the_nearest() -> None:
    p = predict_receiver(10, "passer", PEOPLE, ball(rolling), next_touch=20)
    assert [c.key for c in p.candidates] == ["far", "near"] and p.candidates[0].probability > 0.8
    assert p.candidates[0].angle_deg < 5 < p.candidates[1].angle_deg and p.candidates[0].miss_m < 0.5
    assert sum(c.probability for c in p.candidates) + p.nobody == pytest.approx(1)


def test_a_run_onto_the_ball_counts() -> None:
    # Both 200 px across from its way when it is played; one of them runs to it.
    people = {"passer": PEOPLE["passer"], "still": standing(500, 700, 0),
              "running": PersonPath({f: box(500, 300 + 8 * max(f - 8, 0)) for f in range(N)}, 0)}
    p = predict_receiver(10, "passer", people, ball(rolling), next_touch=22)
    assert p.candidates[0].key == "running"


def test_the_cameras_motion_is_taken_out() -> None:
    still = predict_receiver(10, "passer", PEOPLE, ball(rolling), next_touch=20)
    pan = 9.0
    moved = {k: PersonPath({f: (b[0] + pan * f, b[1], b[2] + pan * f, b[3]) for f, b in p.boxes.items()}, p.team)
             for k, p in PEOPLE.items()}
    panned = predict_receiver(10, "passer", moved, ball(rolling, pan=pan), next_touch=20)
    assert [c.probability for c in panned.candidates] == pytest.approx([c.probability for c in still.candidates], abs=1e-6)


def test_who_it_reached() -> None:
    assert predict_receiver(10, "passer", PEOPLE, ball(rolling), next_touch=40).reached == "far"
    # Cut out on the way: it was still for the one beyond.
    people = {**PEOPLE, "opponent": standing(400, 503, 1)}
    p = predict_receiver(10, "passer", people, ball(rolling), next_touch=26)
    assert p.reached == "opponent" and p.candidates[0].key == "far"
    assert predict_receiver(10, "passer", PEOPLE, ball(rolling)).reached is None  # not seen to end


def test_nobody_in_view_is_an_answer() -> None:
    people = {"passer": PEOPLE["passer"], "behind": standing(40, 800, 0)}
    p = predict_receiver(10, "passer", people, ball(rolling), next_touch=35)
    assert p.nobody > 0.5


def test_when_there_is_nothing_to_say() -> None:
    assert predict_receiver(10, "passer", PEOPLE, ball(rolling, frames=range(11))) is None  # not seen after it
    assert predict_receiver(10, "nobody", PEOPLE, ball(rolling)) is None
    alone = {"passer": PEOPLE["passer"], "opponent": PEOPLE["opponent"]}
    assert candidate_features(watch_flight(ball(rolling), 10), "passer", alone, ball(rolling)) is None
    unknown = {**PEOPLE, "passer": standing(195, 505, None)}
    assert predict_receiver(10, "passer", unknown, ball(rolling)) is None


def test_a_flight_ends_at_a_touch_a_cut_or_where_the_ball_is_lost() -> None:
    seen = ball(rolling)
    assert (watch_flight(seen, 10, 30).end, watch_flight(seen, 10, 30).ended) == (30, "touch")
    assert watch_flight(seen, 10).ended == "window"
    cut = ball(rolling)
    cut.cuts[25] = True
    assert (watch_flight(cut, 10, 30).end, watch_flight(cut, 10, 30).ended) == (24, "cut")
    lost = watch_flight(ball(rolling, frames=range(21)), 10)
    assert (lost.end, lost.ended, lost.frames[-1]) == (20, "lost", 20)


def test_nearest_counts_a_header() -> None:
    people = {"heads": box(300, 500), "stands_off": box(360, 440)}
    who, distance = nearest_to((302, 500 - H), people)
    assert who == "heads" and distance == 0


def test_fit_learns_what_tells_and_when_nobody_is_there() -> None:
    rng = np.random.default_rng(1)
    groups = []
    for i in range(200):
        x = rng.uniform(1, 3, (5, 3))
        y = None if i % 5 == 0 else int(rng.integers(5))
        if y is not None:
            x[y, 1] = rng.uniform(0, 0.5)
        groups.append((x, y))
    m = fit_receiver_model(groups)
    assert m.features == FEATURES and m.weights[1] < -1 and abs(m.weights[0]) < 0.5 and m.provenance["samples"] == 200
    p = m.probabilities([[2, 0.1, 2], [2, 2, 2]])
    assert p[0] > 0.8 and m.probabilities([[2, 2.5, 2]] * 3)[-1] > 0.6
    again = type(m).from_json(m.to_json())
    assert again.probabilities([[2, 0.1, 2]]) == pytest.approx(m.probabilities([[2, 0.1, 2]]))


def test_the_saved_model_was_fitted_on_other_matches() -> None:
    assert default_receiver_model().provenance["split"] == "train"


# --- passes of touches ---------------------------------------------------------------


def touch(frame: int, at, confidence: float = 0.9, kind: str = "pass") -> Touch:
    b = box(*at)
    return Touch(time=frame, frame=frame, point=at, confidence=confidence, kind=kind, track_id=None, box=b,
                 part="right_foot", frame_source="trajectory", event=None, interaction=Interaction(box=b, frame=frame))


def scene(people=PEOPLE, step: int = 3) -> dict[int, list[PersonPose]]:
    """People seen every ``step`` frames, without tracks, in kits; each team's
    others stand far off, so that there are kits to tell apart."""
    extra = {f"r{i}": standing(100 + 60 * i, 200, 0) for i in range(4)} | {f"b{i}": standing(100 + 60 * i, 900, 1) for i in range(4)}
    return {f: [PersonPose(None, np.array(p.boxes[f]), None, "player", 0.9, RED if p.team == 0 else BLUE)
                for p in {**people, **extra}.values() if f in p.boxes] for f in range(0, N, step)}


AT = {"passer": (195, 505), "far": (560, 503)}


def test_a_pass_between_two_team_mates() -> None:
    touches = [touch(9, AT["passer"]), touch(39, AT["far"])]
    found = find_passes(touches, ball(rolling), scene())
    p = found[0]
    assert (p.touch, p.outcome) == (0, "received") and p.confidence == 0.9 and p.receiver_probability > 0.8
    assert p.people[p.receiver].boxes[9] == box(*AT["far"]) and p.people[p.passer].team == p.people[p.receiver].team
    assert p.prediction.flight.end == 39 and len(p.prediction.flight.points) >= 28


def test_the_same_player_again_is_no_pass() -> None:
    people = {**PEOPLE, "passer": PersonPath({f: box(195 + 12 * max(f - 10, 0), 505) for f in range(N)}, 0)}
    del people["far"]
    touches = [touch(9, AT["passer"]), touch(39, (195 + 12 * 29, 505))]
    assert 0 not in [p.touch for p in find_passes(touches, ball(rolling), scene(people))]


def test_a_ball_an_opponent_gets_is_still_a_pass() -> None:
    people = {**PEOPLE, "opponent": standing(400, 503, 1)}
    p = find_passes([touch(9, AT["passer"]), touch(27, (400, 503))], ball(rolling), scene(people))[0]
    assert p.outcome == "opponent" and p.people[p.receiver].boxes[9] == box(*AT["far"])


def test_not_seen_to_arrive_it_has_to_be_played_hard() -> None:
    seen = ball(rolling, frames=range(24))
    p = find_passes([touch(9, AT["passer"])], seen, scene())[0]
    assert p.outcome == "unseen" and p.confidence < 0.9
    assert find_passes([touch(9, AT["passer"], kind="touch")], seen, scene()) == []


def test_being_received_makes_up_for_a_faint_touch() -> None:
    faint, sure = touch(9, AT["passer"], 0.15), touch(39, AT["far"], 0.95)
    assert find_passes([faint, sure], ball(rolling), scene())[0].confidence > 0.3
    lost = find_passes([faint], ball(rolling, frames=range(24)), scene())
    assert lost[0].confidence < 0.15


def test_which_touches_begin_and_end_a_flight() -> None:
    touches = [touch(9, AT["passer"]), touch(11, AT["passer"]), touch(20, AT["far"], 0.05), touch(39, AT["far"], 0.2)]
    assert next_touches(touches) == [(0, 39), (1, 39), (3, None)]
    assert flight_frames(touches[:1] + touches[3:], N)[:4] == [9, 12, 15, 18]
    assert flight_frames(touches, N, only=lambda t: t.frame == 39)[0] == 39


def test_people_are_followed_through_frames_left_out() -> None:
    # Two of one kit cross a third of another; looked at every fourth frame.
    people = {"a": standing(100, 500, 0, vx=6), "b": standing(400, 510, 1, vx=-6), "c": standing(300, 300, 0)}
    seen = {f: [PersonPose(None, np.array(p.boxes[f]), None, "player", 0.9, RED if p.team == 0 else BLUE)
                for p in people.values()] for f in range(0, N, 4)}
    boxes, looks = follow_people(seen, BallObservations.empty(N), 0, N - 1)
    assert len(boxes) == 3
    for path in boxes.values():
        first = min(path)
        who = next(p for p in people.values() if p.boxes[first] == path[first])
        assert all(who.boxes[f] == b for f, b in path.items()) and len(path) == 15

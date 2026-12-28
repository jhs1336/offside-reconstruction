"""Who should be in a frame by their tracks: hand-made people on a line."""

from __future__ import annotations

import numpy as np

from backend.api.missing import _place, _which
from backend.vision.ground_positions import GroundProjector
from backend.vision.ground_positions.models import GroundPosition, TrackGroundPosition
from backend.vision.tracking.missing import Missing, Rival, Sighting, find_missing

FRAME, WIDTH, HEIGHT = 50, 1920, 1080


def box(x: float) -> tuple[float, float, float, float]:
    return (x, 400.0, x + 40.0, 500.0)


def track(x: float, speed: float = 0.0, *, without=(), role: str = "player", score: float = 0.8, pan: float = 0.0,
          frames=range(0, 101)) -> list[Sighting]:
    """Someone at ``x`` in the incident's frame, moving ``speed`` px a frame;
    ``pan``: the camera swings that far (px) and back around the frame."""
    swing = {f: pan * max(0.0, 1 - abs(f - FRAME) / 5) for f in frames}
    return [Sighting(f, box(x + speed * (f - FRAME) + swing[f]), {role: score, "ball": 0.9}) for f in frames if f not in without]


def shown(*xs: float) -> np.ndarray:
    return np.array([box(x) for x in xs]).reshape(-1, 4)


def missing(tracks: dict, *xs: float):
    return find_missing(tracks, FRAME, shown(*xs), WIDTH, HEIGHT)


def test_nobody_is_missing_where_everyone_is_shown() -> None:
    assert missing({1: track(300), 2: track(600)}, 300, 600) == []
    assert missing({}, 300) == [] and missing({1: track(300)}, 300) == []


def test_one_box_over_two_players_hides_one_of_them() -> None:
    gap = range(45, 53)
    behind = track(620, 1.0, without=gap)
    (m,) = missing({1: track(600), 2: behind, 3: track(1000)}, 600, 1000)
    assert (m.track_id, m.kind, m.class_name, m.before, m.after) == (2, "hidden", "player", 6, 3)
    assert np.allclose(m.box, box(620)) and 0.7 < m.chance < 0.95
    # Whichever track took the one box, two people are expected and one is shown.
    taken = track(600, without=gap)
    swapped = [*behind, Sighting(FRAME, box(602), {"player": 0.8})]
    assert len(missing({1: taken, 2: swapped, 3: track(1000)}, 602, 1000)) == 1


def test_someone_found_too_faintly_keeps_their_own_box() -> None:
    (m,) = missing({1: track(300), 2: track(600)}, 300)
    assert (m.track_id, m.kind, m.before, m.after) == (2, "faint", 0, 0) and m.box == box(600)


def test_in_the_open_only_a_short_gap_is_believed() -> None:
    def alone(gap):
        return missing({1: track(300), 2: track(900, without=gap)}, 300)

    assert len(alone(range(48, 53))) == 1
    assert alone(range(35, 65)) == []


def test_only_players_who_are_seen_again_are_expected() -> None:
    gap = range(48, 53)
    assert missing({1: track(600), 2: track(620, without=gap, role="referee")}, 600) == []
    assert len(missing({1: track(600), 2: track(620, without=gap, role="goalkeeper")}, 600)) == 1
    assert missing({1: track(600), 2: track(620, frames=range(0, 48))}, 600) == []  # they may have left
    assert missing({1: track(600), 2: track(-60, without=gap)}, 600) == []  # out of the picture


def test_the_camera_is_followed_through_the_gap() -> None:
    others = {k: track(300 * k, pan=60) for k in (1, 2, 3, 4)}
    (m,) = missing({**others, 9: track(620, without=range(46, 55), pan=60)}, 360, 660, 960, 1260)
    assert abs(m.box[0] - 680) < 1


def test_whoever_shares_the_one_box_is_named_too() -> None:
    gap = range(47, 53)
    front, behind = track(600), track(620, 1.0, without=gap)
    (m,) = missing({1: front, 2: behind, 3: track(1000)}, 600, 1000)
    assert (m.rival.track_id, m.rival.shown, m.rival.before, m.rival.after) == (1, 0, 4, 3)
    assert np.allclose(m.rival.box, box(600))
    (alone,) = missing({1: track(300), 2: track(900, without=range(48, 53))}, 300)
    assert alone.rival is None


# --- putting them on the pitch (api.missing): ten pixels to a metre ---------------------


def ground(x: float, z: float) -> TrackGroundPosition:
    return TrackGroundPosition(track_id=2, frame_index=0, time_s=0, position=GroundPosition(
        id="d", method="feet", image=(10 * x, 10 * z), pitch_m=(x, z), covariance_m2=((0.01, 0), (0, 0.01)), uncertainty_m=0.1,
        confidence="high"))


PROJECTOR = GroundProjector.of_homography(np.diag([10.0, 10.0, 1.0]), 0.0, WIDTH, HEIGHT)
HIDDEN = Missing(2, "hidden", "player", box(620), 2, 2, 0.9, Rival(1, "player", 0, box(600), 2, 2))


def test_someone_hidden_stands_between_where_their_track_has_them_unless_those_are_anothers_feet() -> None:
    image, pitch, sigma = _place(HIDDEN, 25.0, 50, {(2, 48): ground(63, 49), (2, 52): ground(65, 50)}, PROJECTOR)
    assert np.allclose(pitch, (64, 49.5)) and np.allclose(image, (640, 495)) and 0.05 < sigma < 0.2
    # Feet far from the bottom of their own box are those of whoever is in front.
    image, pitch, wide = _place(HIDDEN, 25.0, 50, {(2, 48): ground(63, 53), (2, 52): ground(65, 53)}, PROJECTOR)
    assert np.allclose(image, (640, 500)) and wide > 1
    assert _place(HIDDEN, 25.0, 50, {}, PROJECTOR)[2] == wide


def test_the_other_one_is_missing_when_the_shown_person_stands_where_this_one_should() -> None:
    mine, theirs = ((640.0, 500.0), (64.0, 50.0), 0.1), ((620.0, 500.0), (62.0, 50.0), 0.1)
    assert _which(HIDDEN, mine, theirs, (62.1, 50.0)) == (HIDDEN, mine)
    m, place = _which(HIDDEN, mine, theirs, (63.9, 50.0))
    assert (m.track_id, m.box, m.rival.track_id, place) == (1, box(600), 2, theirs)
    # Not where that is unclear, or nobody measured where they stand.
    assert _which(HIDDEN, mine, theirs, (63.05, 50.0))[0] is HIDDEN and _which(HIDDEN, mine, theirs, None)[0] is HIDDEN

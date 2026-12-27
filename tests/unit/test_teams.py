"""Team classification: clothing colours, k-means, the team fit, roles and
corrections, tracks, and carrying corrections over. Synthetic frames only."""

from __future__ import annotations

from datetime import datetime, timezone

import numpy as np
import pytest

from backend.api.team_corrections import carry_frame, carry_tracks, match_tracks, rekey_tracks
from backend.vision.detection import BoundingBox, Detection, DetectorInfo, ModelInfo
from backend.vision.detection.masks import encode as encode_mask
from backend.vision.teams import (
    SURE_ODDS,
    ColourSettings,
    TrackColours,
    appearance_lean,
    classify_frame,
    corrections_of,
    describe,
    fit_teams,
    grass_colour,
    kmeans,
    observation_odds,
    own_examples,
    refit,
    steady,
    with_corrections,
)
from backend.vision.teams.classify import FREE
from backend.vision.tracking import PlayerTrack, PlayerTracking, TrackerInfo, TrackObservation

GRASS = (45, 150, 40)  # RGB: a saturated green, as a pitch is
KITS = {
    "red": ((220, 30, 30), (250, 250, 250)),
    "blue": ((30, 50, 210), (20, 20, 30)),
    "black": ((15, 15, 15), (15, 15, 15)),
    "magenta": ((200, 30, 200), (200, 30, 200)),
    # A green kit: the grass's hue, much less saturated.
    "green": ((95, 140, 90), (95, 140, 90)),
    "white": ((235, 235, 235), (235, 235, 235)),
}


def person(key: str, cls: str, x: float, y: float = 100, h: float = 80, score: float = 0.9) -> Detection:
    return Detection(id=key, class_name=cls, confidence=score, model_label=cls,
                     box=BoundingBox(x_min=x, y_min=y, x_max=x + h * 0.4, y_max=y + h))


def paint(people: list[tuple[Detection, str]], size=(360, 1100)) -> np.ndarray:
    """Grass, with each person painted: shirt above, shorts below, legs grass."""
    image = np.zeros((*size, 3), np.uint8)
    image[:] = GRASS
    for d, kit_name in people:
        shirt, shorts = KITS[kit_name]
        x0, y0, x1, y1 = (int(round(v)) for v in d.box.as_list())
        h = y1 - y0
        image[y0:y0 + int(0.5 * h), x0:x1] = shirt
        image[y0 + int(0.5 * h):y0 + int(0.75 * h), x0:x1] = shorts
    return image


def match(red: str = "red", blue: str = "blue", extra: list[tuple[Detection, str]] = ()):
    people = [(person(f"r{i}", "player", 30 + 70 * i), red) for i in range(4)]
    people += [(person(f"b{i}", "player", 330 + 70 * i), blue) for i in range(4)]
    return people + list(extra)


def teams_by_key(result) -> dict[str, int | None]:
    return {m.key: m.team for m in result.members}


# ------------------------------------------------------------ k-means

def test_kmeans_finds_two_blobs_and_is_deterministic() -> None:
    rng = np.random.default_rng(1)
    x = np.vstack([rng.normal(0, 0.1, (10, 3)), rng.normal(3, 0.1, (12, 3))])
    a = kmeans(x, 2, seed=0)
    b = kmeans(x, 2, seed=0)
    assert np.array_equal(a.labels, b.labels)
    assert len(set(a.labels[:10])) == 1 and len(set(a.labels[10:])) == 1 and a.labels[0] != a.labels[10]


def test_kmeans_keeps_fixed_points_in_their_cluster() -> None:
    x = np.array([[0.0], [0.1], [0.2], [5.0], [5.1], [5.2]])
    fixed = np.array([FREE, FREE, 1, FREE, FREE, 0])  # one point of each blob, the "wrong" way round
    result = kmeans(x, 2, fixed=fixed)
    assert result.labels[2] == 1 and result.labels[5] == 0
    assert list(result.labels[:2]) == [1, 1] and list(result.labels[3:5]) == [0, 0]
    with pytest.raises(ValueError):
        kmeans(x[:1], 2)


# ------------------------------------------------------------ colours

def test_grass_is_measured_and_a_green_kit_is_kept() -> None:
    people = match(red="green")
    image = paint(people)
    boxes = [d.box.as_list() for d, _ in people]
    import cv2

    hsv = cv2.cvtColor(image, cv2.COLOR_RGB2HSV)
    grass = grass_colour(hsv)
    assert grass.saturation[0] > 150  # the pitch's own saturation, not just "saturated"
    ranged = describe(image, boxes)
    assert ranged.valid.all()
    # The kit check's hue-only rule takes the green shirts for grass.
    by_hue = describe(image, boxes, settings=ColourSettings(grass="hue"))
    assert not by_hue.valid[:4].any() and by_hue.valid[4:].all()


def test_colour_features_tell_kits_apart_and_give_a_swatch() -> None:
    people = match()
    c = describe(paint(people), [d.box.as_list() for d, _ in people])
    d = np.linalg.norm(c.features[:, None] - c.features[None], axis=-1) / np.sqrt(2)
    assert d[0, 1] < 0.05 and d[0, 4] > 0.6
    assert np.allclose(c.swatches[0], KITS["red"][0], atol=2) and np.allclose(c.swatches[4], KITS["blue"][0], atol=2)


def test_a_mask_limits_the_pixels_and_a_tiny_box_has_no_colour() -> None:
    image = np.zeros((200, 200, 3), np.uint8)
    image[:] = KITS["white"][0]  # e.g. an advertising board behind the player
    image[40:120, 90:110] = KITS["red"][0]
    box = [40, 30, 160, 130]
    mask = np.zeros((200, 200), bool)
    mask[40:120, 90:110] = True
    plain = describe(image, [box, [5, 5, 6, 6]])
    masked = describe(image, [box], [mask])
    assert masked.masked[0] and not plain.masked[0] and not plain.valid[1]
    assert np.allclose(masked.swatches[0], KITS["red"][0], atol=2)
    assert not np.allclose(plain.swatches[0], KITS["red"][0], atol=30)  # mostly board


# ------------------------------------------------------------ fitting

def _two_kits(n=4):
    a = np.tile([1.0, 0.0], (n, 1))
    b = np.tile([0.0, 1.0], (n, 1))
    return np.vstack([a, b])


def test_fit_numbers_teams_by_size_then_by_previous_then_by_hand() -> None:
    x = np.vstack([_two_kits(3), [[1.0, 0.0]]])  # four of kit a, three of kit b
    ones = np.ones(len(x), bool)
    fit = fit_teams(x, ones, ones, ones)
    assert list(fit.teams) == [0, 0, 0, 1, 1, 1, 0]
    previous = np.array([1, 1, -1, 0, 0, 0, -1])
    assert list(fit_teams(x, ones, ones, ones, previous=previous).teams) == [1, 1, 1, 0, 0, 0, 1]
    fixed = np.full(len(x), FREE)
    fixed[3] = 0
    assert list(fit_teams(x, ones, ones, ones, fixed=fixed).teams) == [1, 1, 1, 0, 0, 0, 1]
    assert fit.separation == pytest.approx(1.0) and not fit.one_kit
    assert np.allclose(fit.margin, 1.0)


def test_fit_with_one_kit_or_too_few_people() -> None:
    x = np.tile([1.0, 0.0], (6, 1)) + np.linspace(0, 0.05, 6)[:, None]
    ones = np.ones(6, bool)
    assert fit_teams(x, ones, ones, ones).one_kit
    few = fit_teams(x[:1], ones[:1], ones[:1], ones[:1])
    assert few.centres is None and list(few.teams) == [-1]


def test_fit_leaves_out_unusable_people_and_far_outliers() -> None:
    x = np.vstack([_two_kits(3), [[0.0, 0.0]]])  # the last is neither kit
    ones = np.ones(len(x), bool)
    usable = ones.copy()
    usable[-1] = False
    fit = fit_teams(x, ones, usable, ones)
    assert not fit.fitted[-1] and fit.teams[-1] in (0, 1)
    from backend.vision.teams import TeamSettings

    strict = fit_teams(x, ones, usable, ones, settings=TeamSettings(max_distance=0.5))
    assert strict.outlier[-1] and strict.teams[-1] == -1


# ------------------------------------------------------------ a frame

def frame_people():
    extra = [(person("ref", "referee", 640), "black"), (person("gk", "goalkeeper", 720), "magenta"),
             (person("tiny", "player", 1090, y=350, h=4), "red")]
    people = match(extra=extra)
    detections = [d for d, _ in people] + [Detection(id="ball", class_name="ball", confidence=0.5,
                                                     model_label="ball",
                                                     box=BoundingBox(x_min=900, y_min=300, x_max=905, y_max=305))]
    return paint(people), detections


def test_a_frame_is_split_into_two_teams_with_reasons_for_the_rest() -> None:
    image, detections = frame_people()
    result = classify_frame(image, detections)
    teams = teams_by_key(result)
    assert "ball" not in teams
    red, blue = {teams[f"r{i}"] for i in range(4)}, {teams[f"b{i}"] for i in range(4)}
    assert len(red) == 1 and len(blue) == 1 and red != blue and None not in red | blue
    reasons = {m.key: m.reason for m in result.members if m.team is None}
    assert reasons == {"ref": "not_player", "gk": "goalkeeper", "tiny": "no_colour"}
    assert [k.members for k in result.teams] == [4, 4] and result.teams[0].colour is not None
    assert any("goalkeeper" in w for w in result.warnings)
    assert all(m.feature is not None for m in result.members if m.key != "tiny")
    assert result.member("r0").box == detections[0].box


def test_a_correction_is_kept_guides_the_kits_and_refits_without_the_image() -> None:
    image, detections = frame_people()
    first = classify_frame(image, detections)
    red_team = first.member("r0").team
    # Put the goalkeeper in red's team, one red player in the other team, and the referee in no team.
    corrections = {"gk": red_team, "r1": 1 - red_team, "ref": None}
    again = refit(first, corrections)
    assert again.member("gk").team == red_team and again.member("gk").source == "corrected"
    assert again.member("r1").team == 1 - red_team and again.member("r1").automatic_team == red_team
    assert again.member("ref").team is None and again.member("ref").source == "corrected"
    # The other players keep their teams; team numbers did not swap.
    assert all(again.member(f"r{i}").team == red_team for i in (0, 2, 3))
    assert corrections_of(again) == corrections
    # Going back to automatic.
    back = refit(again, {})
    assert teams_by_key(back) == teams_by_key(first) and not corrections_of(back)
    # The same from the image, redone with corrections given up front.
    direct = classify_frame(image, detections, corrections, first.teams_of())
    assert teams_by_key(direct) == teams_by_key(again)


def test_masks_are_used_when_detections_have_them() -> None:
    image, detections = frame_people()
    d = detections[0]
    mask = np.zeros(image.shape[:2], bool)
    x0, y0, x1, y1 = (int(v) for v in d.box.as_list())
    mask[y0:y1, x0 + 5:x1 - 5] = True
    detections[0] = d.model_copy(update={"mask": encode_mask(mask)})
    result = classify_frame(image, detections)
    assert result.method.masked == 1
    assert result.member("r0").team == result.member("r1").team


# ------------------------------------------------------------ tracks

def _info() -> DetectorInfo:
    return DetectorInfo(name="fake", package="none", package_version=None, device="cpu",
                        models=[ModelInfo(role="detection", architecture="Fake", weights="none", trained_on="test",
                                          input_size=(360, 1100), labels=["player"])],
                        keep_threshold=0.15, classes=["player", "goalkeeper"])


def tracking_of(frames: list[list[Detection]], ids: list[list[int]]) -> PlayerTracking:
    observations, rows = [], {}
    for f, (people, track_ids) in enumerate(zip(frames, ids)):
        for d, t in zip(people, track_ids):
            observations.append(TrackObservation(track_id=t, frame_index=f, pts=f, time_s=f / 25, detection=d))
            rows.setdefault(t, []).append(f)
    tracks = [PlayerTrack(track_id=t, class_name="player", class_votes={"player": 1.0}, first_frame_index=r[0],
                          last_frame_index=r[-1], first_time_s=r[0] / 25, last_time_s=r[-1] / 25,
                          observations=len(r), missing_frames=0, mean_confidence=0.9) for t, r in rows.items()]
    return PlayerTracking(created_at=datetime.now(timezone.utc), tracker=TrackerInfo(name="botsort", settings={}),
                          detector=_info(), width=1100, height=360, frames=[], tracks=tracks,
                          observations=observations, elapsed_s=0)


def test_tracks_are_put_in_teams_from_every_described_frame() -> None:
    people = match()
    image = paint(people)
    detections = [d for d, _ in people]
    colours = TrackColours(every=2)
    for f in range(8):
        colours.observe(f, image, detections)
    tracking = tracking_of([detections] * 8, [list(range(1, 9))] * 8)
    result = colours.classify_tracks(tracking)
    assert [m.observations for m in result.members] == [4] * 8  # every other frame described
    teams = teams_by_key(result)
    assert len({teams[str(t)] for t in range(1, 5)}) == 1 and teams["1"] != teams["5"]
    assert all(len(m.segments) == 1 and not m.uncertain for m in result.members)
    assert [k.members for k in result.teams] == [4, 4] and not result.warnings


def test_a_track_that_switches_to_a_player_of_the_other_team_changes_team_part_way() -> None:
    people = match()
    image = paint(people)
    detections = [d for d, _ in people]
    colours = TrackColours()
    before, after = list(range(1, 9)), [5, 2, 3, 4, 1, 6, 7, 8]  # tracks 1 and 5 swap people at frame 30
    ids = [before] * 30 + [after] * 30
    for f in range(60):
        colours.observe(f, image, detections)
    result = colours.classify_tracks(tracking_of([detections] * 60, ids), fps=25.0)
    red, blue = result.member("2").team, result.member("6").team
    swapped = result.member("1")
    assert [s.team for s in swapped.segments] == [red, blue] and swapped.uncertain
    assert swapped.segments[0].first_frame == 0 and swapped.segments[-1].last_frame == 59
    assert 25 <= swapped.segments[1].first_frame <= 35
    assert any("change team part-way" in w for w in result.warnings)
    # Set by hand, the whole track has that team, without fitting the kits again.
    fixed = with_corrections(result, {"1": blue})
    assert fixed.member("1").team == blue and fixed.member("1").source == "corrected"
    assert not fixed.member("1").uncertain and fixed.member("1").segments == swapped.segments
    assert with_corrections(fixed, {}).member("1").team == swapped.team


def test_a_hidden_moment_does_not_change_a_tracks_team_but_a_swap_does() -> None:
    lean = np.full(60, 0.6)
    lean[28:32] = -0.4  # a few frames of someone else's shirt in the box
    covered = np.zeros(60)
    covered[26:34] = 0.7
    time_s = np.arange(60) * 0.08
    assert (steady(lean, covered, time_s) > SURE_ODDS).all()
    lean[30:] = -0.6
    odds = steady(lean, covered, time_s)
    assert (odds[:26] > SURE_ODDS).all() and (odds[34:] < -SURE_ODDS).all()
    assert abs(odds[29]) < abs(odds[0])  # where it changes is less sure
    # One observation is no proof, and more frames a second are not more evidence.
    assert abs(steady(lean[:1], covered[:1], time_s[:1])[0]) < SURE_ODDS
    twice = steady(np.repeat(lean, 2), np.repeat(covered, 2), np.arange(120) * 0.04)
    assert abs(twice[10] - odds[5]) < 1.5


def test_the_clip_teaches_what_the_teams_look_like_and_nobody_teaches_about_themselves() -> None:
    rng = np.random.default_rng(0)
    tracks = np.repeat(np.arange(12), 40)
    truth = tracks % 2
    looks = rng.normal(0, 0.3, (480, 8)).astype(np.float32)
    looks[:, 0] += np.where(truth == 0, 1, -1)
    lean = np.where(truth == 0, 0.7, -0.7)
    lean[tracks == 4] = -0.35  # washed out by the sun: its colours say the other team, a little
    known = np.ones(480, bool)
    says = appearance_lean(looks, known, own_examples(lean, known), tracks)
    assert (says[tracks == 4] > 0).mean() > 0.95 and (np.sign(says) == np.where(truth == 0, 1, -1)).mean() > 0.95
    odds = observation_odds(lean, known, tracks, np.zeros(480), np.tile(np.arange(40) * 0.08, 12), looks, known)
    assert (odds[tracks == 4] > 0).all()
    assert (observation_odds(lean, known, tracks, np.zeros(480), np.tile(np.arange(40) * 0.08, 12))[tracks == 4] < 0).all()
    # Too few sure examples of a team: nothing is said.
    assert not appearance_lean(looks[:60], known[:60], own_examples(lean[:60], known[:60]), tracks[:60]).any()


def test_looks_reach_the_tracks_and_edits_keep_each_frames_odds() -> None:
    people = [d for d, _ in match()]
    colours = TrackColours()
    for f in range(12):
        colours.observe(f, paint(match()), people)
        colours.look(f, people, np.eye(8, dtype=np.float32))
    old = tracking_of([people] * 12, [list(range(1, 9))] * 12)
    before = colours.classify_tracks(old)
    assert "appearance" in before.method.features
    first = before.member("1")
    assert [a.frame for a in first.along] == list(range(12)) and 0.7 < first.chance <= 1
    # Tracks 1 and 5 change people from frame 6 on, by hand.
    new = tracking_of([people] * 12, [list(range(1, 9))] * 6 + [[5, 2, 3, 4, 1, 6, 7, 8]] * 6)
    after = rekey_tracks(before, old, new).member("1")
    sides = [a.odds > 0 for a in after.along]
    assert sides[:6] == [sides[0]] * 6 and sides[6:] == [not sides[0]] * 6 and after.uncertain


def test_nobody_tracked_gives_no_teams_and_a_warning() -> None:
    colours = TrackColours()
    colours.observe(0, paint([]), [])
    result = colours.classify_tracks(tracking_of([[]], [[]]))
    assert not result.members and not result.teams
    assert any("Too few" in w for w in result.warnings)


def test_tracks_without_readable_clothing_get_no_team_and_the_reason() -> None:
    detections = [person("a", "player", 100), person("b", "player", 300)]
    colours = TrackColours()
    for f in range(4):
        colours.observe(f, paint([]), detections)  # nothing but grass in their boxes
    tracking = tracking_of([detections] * 4, [[1, 2]] * 4)
    result = colours.classify_tracks(tracking, {"2": 1}, {"1": 0, "2": 1})
    first, second = result.member("1"), result.member("2")
    assert (first.team, first.reason, first.observations) == (None, "no_colour", 0)
    assert (second.team, second.source) == (1, "corrected")  # set by hand: kept all the same
    assert not result.teams and any("Too few" in w for w in result.warnings)


# ------------------------------------------------------------ carrying over

def test_frame_corrections_follow_the_new_detections() -> None:
    image, detections = frame_people()
    first = refit(classify_frame(image, detections), {"r1": 1, "gk": 0})
    moved = [d.model_copy(update={"id": f"new_{d.id}", "box": BoundingBox(
        x_min=d.box.x_min + 1, y_min=d.box.y_min, x_max=d.box.x_max + 1, y_max=d.box.y_max)})
        for d in detections if d.id != "gk"]
    corrections, teams, lost = carry_frame(first, moved)
    assert corrections == {"new_r1": 1} and lost == 1
    assert teams["new_r0"] == first.member("r0").team


def test_track_corrections_follow_the_tracks_of_the_same_people() -> None:
    people = [d for d, _ in match()]
    frames = [people] * 6
    old = tracking_of(frames, [list(range(1, 9))] * 6)
    new = tracking_of(frames, [list(range(11, 19))] * 6)
    assert match_tracks(old, new) == {t: t + 10 for t in range(1, 9)}
    colours = TrackColours()
    for f in range(6):
        colours.observe(f, paint(match()), people)
    before = colours.classify_tracks(old, {"3": None})
    assert before.member("3").team is None and before.member("3").source == "corrected"
    corrections, teams, lost = carry_tracks(before, old, new)
    assert corrections == {"13": None} and lost == 0 and teams["11"] == before.member("1").team

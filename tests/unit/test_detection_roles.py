"""Duplicate merging, kit colours, the kit check of roles and the offside
error counts. Synthetic frames only; no network is loaded."""

from __future__ import annotations

import numpy as np
import pytest

from backend.vision.detection import BoundingBox, Detection, KitCheckSettings, PitchFrame, check_roles, kit
from backend.vision.detection.duplicates import merge_duplicates
from backend.vision.detection.roles import ROLES, PitchGeometry, covered_share, find_kit_groups, in_penalty_area
from backend.vision.evaluation.detection_metrics import Box, DetectionTally

GRASS = (40, 140, 50)  # RGB
KITS = {
    "red": ((220, 30, 30), (250, 250, 250)),
    "blue": ((30, 50, 210), (20, 20, 30)),
    "yellow": ((240, 230, 40), (20, 20, 20)),
    "black": ((15, 15, 15), (15, 15, 15)),
    "magenta": ((200, 30, 200), (200, 30, 200)),
}


def person(cls: str, score: float, x: float, y: float = 100, h: float = 80, **scores: float) -> Detection:
    class_scores = {r: 0.01 for r in ROLES} | {cls: score} | scores
    return Detection(id="", class_name=cls, confidence=score, model_label=cls,
                     box=BoundingBox(x_min=x, y_min=y, x_max=x + h * 0.4, y_max=y + h), class_scores=class_scores)


def ball(x: float = 900) -> Detection:
    return Detection(id="", class_name="ball", confidence=0.5, model_label="ball",
                     box=BoundingBox(x_min=x, y_min=300, x_max=x + 5, y_max=305))


def frame(people: list[tuple[Detection, str]], size=(360, 1100)) -> np.ndarray:
    """Grass, with each person's box painted: shirt above, shorts below."""
    image = np.zeros((*size, 3), np.uint8)
    image[:] = GRASS
    for d, kit_name in people:
        shirt, shorts = KITS[kit_name]
        x0, y0, x1, y1 = (int(round(v)) for v in d.box.as_list())
        h = y1 - y0
        image[y0:y0 + int(0.5 * h), x0:x1] = shirt
        image[y0 + int(0.5 * h):y0 + int(0.75 * h), x0:x1] = shorts
    return image


def two_teams(odd: tuple[Detection, str] | None = None, red_as: str = "player"):
    """Four red and four blue people, and optionally one more."""
    people = [(person(red_as, 0.9, 30 + 70 * i), "red") for i in range(4)]
    people += [(person("player", 0.9, 330 + 70 * i), "blue") for i in range(4)]
    if odd is not None:
        people.append(odd)
    return people


# ------------------------------------------------------------ duplicates

def test_duplicates_of_one_person_become_one_detection_with_both_scores() -> None:
    a = person("player", 0.45, 100, goalkeeper=0.05)
    b = person("goalkeeper", 0.30, 101, player=0.04)
    merged = merge_duplicates([b, a])
    assert len(merged) == 1
    d = merged[0]
    assert d.box == a.box and d.confidence == pytest.approx(0.45)
    assert d.class_name == "player" and d.merged_duplicates == 1
    assert d.class_scores["goalkeeper"] == pytest.approx(0.30) and d.class_scores["player"] == pytest.approx(0.45)


def test_merging_keeps_separate_people_and_kinds_apart() -> None:
    a = person("player", 0.8, 100)
    beside = person("player", 0.7, 115)  # IoU about 0.3
    over = Detection(id="", class_name="ball", confidence=0.5, model_label="ball",
                     box=BoundingBox(x_min=100, y_min=100, x_max=132, y_max=180))
    out = merge_duplicates([a, beside, over])
    assert len(out) == 3 and all(d.merged_duplicates == 0 for d in out)


# ------------------------------------------------------------------- kit

def test_same_kits_are_close_and_different_kits_far() -> None:
    people = [(person("player", 0.9, 50 + 60 * i), k) for i, k in enumerate(["red", "red", "blue", "yellow"])]
    image = frame(people)
    descriptors, valid = kit.describe(image, [d.box.as_list() for d, _ in people])
    assert valid.all() and descriptors.shape[1] == kit.descriptor_size()
    d = kit.distances(descriptors, valid)
    assert d[0, 1] < 0.05
    assert d[0, 2] > 0.6 and d[2, 3] > 0.6
    assert np.allclose(np.diag(d), 0)


def test_a_shirt_in_sun_and_in_shade_is_one_kit() -> None:
    sun = (person("player", 0.9, 50), "yellow")
    shade = (person("player", 0.9, 150), "yellow")
    image = frame([sun, shade])
    x0, y0, x1, y1 = (int(v) for v in shade[0].box.as_list())
    image[y0:y1, x0:x1] = (image[y0:y1, x0:x1] * 0.55).astype(np.uint8)
    descriptors, valid = kit.describe(image, [sun[0].box.as_list(), shade[0].box.as_list()])
    assert kit.distances(descriptors, valid)[0, 1] < 0.2


def test_grass_is_ignored_and_a_grass_only_box_has_no_kit() -> None:
    image = frame([])
    descriptors, valid = kit.describe(image, [[10, 10, 40, 90], [0, 0, 1, 1]])
    assert not valid.any() and not descriptors.any()
    assert np.isnan(kit.distances(descriptors, valid)).all()


def test_region_slices_cover_the_descriptor() -> None:
    slices = kit.region_slices()
    assert [w for _, w in slices] == [0.65, 0.35]
    assert slices[1][0].stop == kit.descriptor_size()


# ------------------------------------------------------------ kit groups

def _groups(people):
    image = frame(people)
    descriptors, valid = kit.describe(image, [d.box.as_list() for d, _ in people])
    n = len(people)
    return find_kit_groups(descriptors, valid, np.ones(n, bool), kit.distances(descriptors, valid),
                           np.full(n, 0.9))


def test_two_teams_are_found_and_the_odd_kit_is_in_neither() -> None:
    groups = _groups(two_teams((person("player", 0.8, 700), "black")))
    assert {tuple(sorted(m.tolist())) for m in groups.members} == {(0, 1, 2, 3), (4, 5, 6, 7)}
    assert min(g[8] for g in groups.distance) > 0.5


def test_a_referee_pair_is_not_a_team() -> None:
    people = [(person("player", 0.9, 30 + 70 * i), "red") for i in range(5)]
    people += [(person("referee", 0.9, 500), "black"), (person("referee", 0.9, 600), "black")]
    groups = _groups(people)
    assert len(groups.members) == 1 and sorted(groups.members[0].tolist()) == [0, 1, 2, 3, 4]


def test_covered_share_measures_how_hidden_a_box_is() -> None:
    boxes = np.array([[0, 0, 10, 10], [5, 0, 15, 10], [100, 0, 110, 10]], float)
    share = covered_share(boxes, np.ones(3, bool))
    assert share.tolist() == pytest.approx([0.5, 0.5, 0.0])
    assert covered_share(boxes, np.array([False, True, True]))[1] == 0.0


# --------------------------------------------------------------- rules

def test_a_team_the_network_calls_referees_is_a_team() -> None:
    people = two_teams(red_as="referee")
    detections = [d for d, _ in people] + [ball()]
    out, info = check_roles(detections, frame(people))
    assert [d.class_name for d in out[:8]] == ["player"] * 8
    assert all(d.network_class == "referee" and d.role_rule == "team_kit" for d in out[:4])
    assert all(d.network_class is None and d.role_rule is None for d in out[4:8])
    assert out[8].class_name == "ball" and out[8].kit_group is None
    assert info.changed == 4 and info.kit_groups == 2 and info.rules == ["team_kit", "odd_kit"]


def test_a_player_in_a_kit_neither_team_wears_is_an_official() -> None:
    people = two_teams((person("player", 0.8, 700), "black"))
    out, info = check_roles([d for d, _ in people], frame(people))
    assert out[8].class_name == "referee" and out[8].network_class == "player" and out[8].role_rule == "odd_kit"
    assert out[8].kit_group is None and {out[0].kit_group, out[4].kit_group} == {0, 1}
    assert [d.class_name for d in out[:8]] == ["player"] * 8 and info.changed == 1


def test_an_odd_kit_the_network_thinks_a_goalkeeper_becomes_a_goalkeeper() -> None:
    people = two_teams((person("player", 0.8, 700, goalkeeper=0.2, referee=0.05), "magenta"))
    out, _ = check_roles([d for d, _ in people], frame(people))
    assert out[8].class_name == "goalkeeper" and out[8].role_rule == "odd_kit"


def test_the_odd_kit_rule_holds_back_when_unsure() -> None:
    odd = (person("player", 0.8, 700), "black")
    people = two_teams(odd)
    image = frame(people)
    # Turned off.
    out, info = check_roles([d for d, _ in people], image, KitCheckSettings(odd_kit=False))
    assert out[8].class_name == "player" and info.rules == ["team_kit"]
    # Only one team in view: "neither team" cannot be judged.
    one_team = people[:4] + [odd]
    out, info = check_roles([d for d, _ in one_team], frame(one_team))
    assert out[4].class_name == "player" and info.kit_groups == 1
    # Half hidden behind a player: its kit is not its own.
    hidden = (person("player", 0.8, 241), "black")
    people = two_teams(hidden)
    out, _ = check_roles([d for d, _ in people], frame(people))
    assert out[8].class_name == "player"
    # Too unsure to be compared: below the context confidence.
    people = two_teams((person("player", 0.2, 700), "black"))
    out, _ = check_roles([d for d, _ in people], frame(people))
    assert out[8].class_name == "player"


def test_roles_the_network_got_right_are_left_alone() -> None:
    people = two_teams((person("referee", 0.8, 700), "black"))
    out, info = check_roles([d for d, _ in people], frame(people))
    assert [d.class_name for d in out] == ["player"] * 8 + ["referee"] and info.changed == 0


def test_the_odd_kit_rule_waits_while_the_network_sees_a_referee() -> None:
    # The network found the referee; an odd-looking "player" is more likely a
    # player with a blurred kit than a second official.
    people = two_teams((person("referee", 0.8, 700), "black")) + [(person("player", 0.8, 800), "magenta")]
    out, _ = check_roles([d for d, _ in people], frame(people))
    assert out[9].class_name == "player" and out[9].network_class is None
    # A referee the network is unsure of does not hold the rule back.
    people = two_teams((person("referee", 0.4, 700), "black")) + [(person("player", 0.8, 800), "magenta")]
    out, _ = check_roles([d for d, _ in people], frame(people))
    assert out[9].class_name == "referee"


def _pitch(where: dict[int, tuple[float, float]]) -> PitchFrame:
    """Feet at x pixel ``k`` stand at ``where[k]`` (centred metres); others at the centre spot."""

    def to_pitch(points: np.ndarray) -> np.ndarray:
        out = np.zeros((len(points), 2))
        for n, (u, _) in enumerate(points):
            out[n] = where.get(int(round(u)), (0.0, 0.0))
        return out

    return PitchFrame(to_pitch)


def test_with_a_calibration_the_penalty_area_tells_goalkeepers_from_referees() -> None:
    # Network scores say goalkeeper for both odd kits; position decides.
    keeper = (person("player", 0.8, 700, goalkeeper=0.3, referee=0.01), "magenta")
    official = (person("player", 0.8, 900, goalkeeper=0.3, referee=0.01), "black")
    people = two_teams(keeper) + [official]
    feet = {round(700 + 16): (50.0, 3.0), round(900 + 16): (10.0, -20.0)}
    out, info = check_roles([d for d, _ in people], frame(people), pitch=_pitch(feet))
    assert out[8].class_name == "goalkeeper" and out[9].class_name == "referee"
    assert info.positions and "keeper_position" in info.rules


def test_a_goalkeeper_far_from_both_penalty_areas_is_a_referee() -> None:
    far = (person("goalkeeper", 0.8, 700), "magenta")
    people = two_teams(far)
    out, _ = check_roles([d for d, _ in people], frame(people), pitch=_pitch({716: (0.0, 10.0)}))
    assert out[8].class_name == "referee" and out[8].role_rule == "keeper_position"
    out, _ = check_roles([d for d, _ in people], frame(people), pitch=_pitch({716: (-45.0, 5.0)}))
    assert out[8].class_name == "goalkeeper" and out[8].role_rule is None


def test_penalty_area_test() -> None:
    g = PitchGeometry()
    assert in_penalty_area(np.array([45.0, 10.0]), g, 0.0)
    assert in_penalty_area(np.array([-52.0, -19.0]), g, 0.0)
    assert not in_penalty_area(np.array([30.0, 0.0]), g, 2.0)
    assert in_penalty_area(np.array([30.0, 0.0]), g, 8.0)
    assert not in_penalty_area(np.array([45.0, 25.0]), g, 2.0)


# ------------------------------------------------------- offside errors

def test_offside_errors_count_officials_as_players_lost_players_and_duplicates() -> None:
    tally = DetectionTally()
    ref = Box("referee", 0, 0, 10, 30)
    defender = Box("player", 50, 0, 60, 30)
    keeper = Box("goalkeeper", 100, 0, 110, 30)
    tally.add([Box("player", 0, 0, 10, 30, 0.9),         # the referee, shown as a player
               Box("referee", 50, 0, 60, 30, 0.8),       # a defender, shown as a referee
               Box("goalkeeper", 100, 0, 110, 30, 0.9),
               Box("player", 100, 0, 110, 31, 0.7)],     # the keeper again
              [ref, defender, keeper], 100)
    tally.add([Box("referee", 0, 0, 10, 30, 0.9), Box("player", 50, 0, 60, 30, 0.9)], [ref, defender], 100)
    o = tally.offside({"player": 0.5, "referee": 0.5, "goalkeeper": 0.5})
    assert o["frames"] == 2
    assert (o["officials_as_players"], o["players_lost"], o["duplicates"]) == (1, 1, 1)
    assert (o["frames_official_as_player"], o["frames_player_lost"], o["frames_duplicate"], o["frames_any"]) == (
        1, 1, 1, 1)
    assert o["rate_any"] == 0.5
    # Below its threshold, the duplicate is not shown.
    assert tally.offside({"player": 0.8, "referee": 0.5, "goalkeeper": 0.5})["duplicates"] == 0
    assert "offside" in tally.summary()


# ---------------------------------------------------------- corrections

def test_role_corrections_keep_the_automatic_role_and_undo() -> None:
    from datetime import datetime, timezone

    from backend.api.detection_corrections import CorrectionError, carry_over, set_role
    from backend.vision.detection import DetectorInfo, FrameDetections, ImageInfo

    detections = [person("player", 0.9, 100).model_copy(update={"id": "det_0"}),
                  person("referee", 0.4, 300).model_copy(update={"id": "det_1"}),
                  ball(500).model_copy(update={"id": "det_2"})]
    info = DetectorInfo(name="t", package="t", package_version=None, device="cpu", models=[], keep_threshold=0.15,
                        classes=["player", "referee", "ball"])
    result = FrameDetections(created_at=datetime.now(timezone.utc),
                             image=ImageInfo(width=1100, height=360, pixel_sha256="x"), detector=info,
                             detections=detections, elapsed_s=0.0)
    fixed = set_role(result, "det_0", "referee")
    d = fixed.detections[0]
    assert (d.class_name, d.source, d.automatic_class) == ("referee", "corrected", "player")
    # Corrected again: still remembers the automatic role; choosing it undoes.
    again = set_role(fixed, "det_0", "goalkeeper").detections[0]
    assert (again.class_name, again.automatic_class) == ("goalkeeper", "player")
    undone = set_role(fixed, "det_0", "player").detections[0]
    assert (undone.class_name, undone.source, undone.automatic_class) == ("player", "automatic", None)
    assert set_role(fixed, "det_0", None).detections[0] == undone
    with pytest.raises(CorrectionError):
        set_role(result, "det_2", "player")
    with pytest.raises(CorrectionError):
        set_role(result, "det_0", "ball")
    with pytest.raises(KeyError):
        set_role(result, "det_9", "player")

    # Detected again: the correction follows the person whose box overlaps.
    moved = [detections[0].model_copy(update={"id": "det_5", "box": BoundingBox(x_min=101, y_min=100, x_max=133,
                                                                                    y_max=181)}),
             detections[2]]
    new = result.model_copy(update={"detections": moved})
    carried, lost = carry_over(fixed, new)
    assert lost == 0 and carried.detections[0].class_name == "referee" and carried.detections[0].source == "corrected"
    gone, lost = carry_over(fixed, new.model_copy(update={"detections": [detections[2]]}))
    assert lost == 1 and gone.detections[0].class_name == "ball"


# ------------------------------------------------------ default model

def test_the_preferred_role_checkpoint_and_its_record_decide_the_settings(tmp_path, monkeypatch) -> None:
    import json

    from backend.vision.detection import detector

    v1, v2 = tmp_path / "v1.pth", tmp_path / "v2.pth"
    monkeypatch.setattr(detector, "ROLE_CHECKPOINTS", (v2, v1))
    assert detector.role_checkpoint() is None
    for path, kit_check in ((v1, True), (v2, False)):
        path.write_bytes(b"weights")
        path.with_suffix(".json").write_text(json.dumps({
            "variant": "RFDETRMedium", "shape": [544, 960], "thresholds": {"player": 0.3},
            "role_limits": {"referee": 2}, "kit_check": kit_check}), encoding="utf-8")
    assert detector.role_checkpoint() == v2
    settings = detector.default_settings("cpu")
    assert settings.detection.weights == v2 and settings.kit_check is None and settings.role_limits == {"referee": 2}
    old = detector.role_settings(v1, "cpu")
    assert old.kit_check is not None and old.role_limits is None
    assert detector.role_settings(v1, "cpu", use_kit_check=False).kit_check is None

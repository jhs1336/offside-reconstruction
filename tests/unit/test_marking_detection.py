"""Classical pitch-marking detection on small synthetic frames.

The main frame is drawn from the pitch template through a known
pitch-to-image homography, so every marking's true image position is known.
It has mowing stripes, a hard shadow across the lines, a crowd band, players
and noise, which are the conditions the detector has to survive on real
broadcast frames.
"""

from __future__ import annotations

import cv2
import numpy as np
import pytest

from backend.vision.calibration import homography as hg
from backend.vision.calibration import landmark_map, markings
from backend.vision.calibration.marking_detection import (
    DetectionSettings,
    MarkingDetection,
    detect_markings,
    run_stages,
)
from backend.vision.calibration.marking_detection import ridges as rd
from backend.vision.calibration.marking_detection.segments import junctions, merge_collinear

W, H = 1280, 720
CROWD_HEIGHT = H // 6
WHITE_PLAYER = (900, 300)
# Things that legitimately produce segments without being markings, as
# (u0, v0, u1, v1) boxes: the crowd's edge and a player in a white kit.
DISTRACTORS = [(0, 0, W, CROWD_HEIGHT + 15), (WHITE_PLAYER[0] - 15, WHITE_PLAYER[1] - 35, WHITE_PLAYER[0] + 15, WHITE_PLAYER[1] + 35)]
# A broadcast-like view of the left penalty area: pitch (x, z) metres to pixels.
H_PITCH_TO_IMAGE = cv2.getPerspectiveTransform(
    np.float32([(0, 5), (30, 5), (30, 63), (0, 63)]),
    np.float32([(180, 150), (1150, 140), (1300, 700), (-100, 690)]),
).astype(np.float64)
LINE_BGR = (235, 240, 235)
GRASS_BGR = np.array([60, 140, 70], np.float32)


def _project(points_m: np.ndarray) -> np.ndarray:
    return hg.apply(H_PITCH_TO_IMAGE, points_m)


def _dense(points: tuple[tuple[float, float], ...], step: float = 0.05) -> np.ndarray:
    out = []
    for a, b in zip(points, points[1:]):
        n = max(2, int(np.hypot(b[0] - a[0], b[1] - a[1]) / step))
        out.append(np.linspace(a, b, n))
    return np.vstack(out)


def _marking_polylines() -> list[np.ndarray]:
    return [_project(_dense(m.points)) for m in markings()]


def _synthetic_frame(seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    vs, us = np.mgrid[0:H, 0:W].astype(np.float64)
    pitch = hg.apply(np.linalg.inv(H_PITCH_TO_IMAGE), np.column_stack([us.ravel(), vs.ravel()]))
    stripe = (np.floor(pitch[:, 0] / 5.0) % 2).reshape(H, W)  # 5 m mowing stripes
    image = np.broadcast_to(GRASS_BGR, (H, W, 3)) * (0.9 + 0.2 * stripe)[..., None]
    for line in _marking_polylines():
        pts = np.round(line * 16).astype(np.int32).reshape(-1, 1, 2)
        cv2.polylines(image, [pts], False, LINE_BGR, 3, cv2.LINE_AA, shift=4)
    # Players: dark kits and one white kit, clear of the lines.
    for centre, colour in (((700, 420), (120, 40, 20)), ((520, 560), (30, 30, 140)), (WHITE_PLAYER, (230, 230, 230))):
        cv2.ellipse(image, centre, (9, 26), 0, 0, 360, colour, -1)
    # Hard shadow over the left of the frame, crossing several lines.
    shadow = us < 0.45 * W + 0.3 * vs
    image[shadow] *= 0.55
    # Crowd above the far touchline: coloured texture, not grass.
    crowd = rng.integers(0, 255, (CROWD_HEIGHT, W // 4, 3)).astype(np.float32)
    image[:CROWD_HEIGHT] = cv2.resize(crowd, (W, CROWD_HEIGHT), interpolation=cv2.INTER_NEAREST)
    image += rng.normal(0, 4, image.shape)
    return np.clip(image, 0, 255).astype(np.uint8)


def _truth_distance() -> np.ndarray:
    mask = np.zeros((H, W), np.uint8)
    for line in _marking_polylines():
        pts = np.round(line * 16).astype(np.int32).reshape(-1, 1, 2)
        cv2.polylines(mask, [pts], False, 255, 1, cv2.LINE_8, shift=4)
    mask[:CROWD_HEIGHT] = 0  # under the crowd
    return cv2.distanceTransform(np.where(mask > 0, 0, 255).astype(np.uint8), cv2.DIST_L2, 5)


def _on_marking_fraction(segment, to_marking: np.ndarray, tol: float = 3.0) -> float:
    samples = np.linspace((segment.u1, segment.v1), (segment.u2, segment.v2), max(2, int(segment.length_px)))
    cols = np.clip(np.round(samples[:, 0]).astype(int), 0, W - 1)
    rows = np.clip(np.round(samples[:, 1]).astype(int), 0, H - 1)
    return float((to_marking[rows, cols] <= tol).mean())


def _inside(box: tuple[int, int, int, int], segment) -> bool:
    u0, v0, u1, v1 = box
    return all(u0 <= u <= u1 and v0 <= v <= v1 for u, v in ((segment.u1, segment.v1), (segment.u2, segment.v2)))


@pytest.fixture(scope="module")
def frame() -> np.ndarray:
    return _synthetic_frame()


@pytest.fixture(scope="module")
def detection(frame: np.ndarray) -> MarkingDetection:
    return detect_markings(frame)


def test_segments_lie_on_markings_or_known_distractors(detection: MarkingDetection) -> None:
    """Every segment is on a marking, except on the distractors this
    detector is known not to tell apart from paint: the crowd's straight
    lower edge and a player in a white kit. Telling those apart is left to
    a later stage that knows what each segment is."""
    to_marking = _truth_distance()
    on_marking = [s for s in detection.segments if _on_marking_fraction(s, to_marking) >= 0.95]
    assert len(on_marking) >= 8
    for s in detection.segments:
        if s not in on_marking:
            assert any(_inside(box, s) for box in DISTRACTORS), s


def test_markings_are_covered_by_segments(detection: MarkingDetection) -> None:
    covered = np.zeros((H, W), np.uint8)
    for s in detection.segments:
        cv2.line(covered, (round(s.u1), round(s.v1)), (round(s.u2), round(s.v2)), 255, 1)
    near_segment = cv2.distanceTransform(np.where(covered > 0, 0, 255).astype(np.uint8), cv2.DIST_L2, 5)
    truth = _truth_distance() == 0
    assert (near_segment[truth] <= 3.0).mean() >= 0.8


@pytest.mark.parametrize(
    ("landmark_id", "kind"),
    [
        ("left_penalty_area_corner_top", "L"),
        ("left_penalty_area_corner_bottom", "L"),
        ("left_goal_area_corner_top", "L"),
        ("left_goal_area_corner_bottom", "L"),
        ("left_penalty_area_goal_line_top", "T"),
        ("left_goal_area_goal_line_top", "T"),
        ("left_goal_area_goal_line_bottom", "T"),
    ],
)
def test_line_junctions_are_found_with_their_kind(detection: MarkingDetection, landmark_id: str, kind: str) -> None:
    lm = landmark_map()[landmark_id]
    expected = _project(np.array([[lm.x, lm.z]]))[0]
    found = np.array([(j.u, j.v) for j in detection.junctions])
    distances = np.hypot(*(found - expected).T)
    nearest = int(np.argmin(distances))
    assert distances[nearest] <= 3.0, landmark_id
    assert detection.junctions[nearest].kind == kind


def test_segment_fields_are_consistent(detection: MarkingDetection) -> None:
    for s in detection.segments:
        assert s.length_px == pytest.approx(np.hypot(s.u2 - s.u1, s.v2 - s.v1))
        assert 0 <= s.angle_deg < 180
        assert 0 <= s.support <= 1
    ids = {s.id for s in detection.segments}
    assert all(set(j.segment_ids) <= ids for j in detection.junctions)
    assert not detection.field_fallback
    assert detection.scale == pytest.approx(W / 960)


def test_coordinates_follow_the_source_resolution(frame: np.ndarray, detection: MarkingDetection) -> None:
    """The same view at another size gives the same lines, in that size's pixels."""
    small = cv2.resize(frame, (960, 540), interpolation=cv2.INTER_AREA)
    other = detect_markings(small)
    factor = W / 960
    lm = landmark_map()["left_penalty_area_corner_top"]
    corner = _project(np.array([[lm.x, lm.z]]))[0]
    nearest = min(other.junctions, key=lambda j: np.hypot(j.u * factor - corner[0], j.v * factor - corner[1]))
    assert np.hypot(nearest.u * factor - corner[0], nearest.v * factor - corner[1]) <= 3.0
    assert other.scale == 1.0


def test_crowd_texture_gives_no_segments(detection: MarkingDetection) -> None:
    inside_crowd = [s for s in detection.segments if max(s.v1, s.v2) < CROWD_HEIGHT - 5]
    assert inside_crowd == []


def test_whole_frame_is_searched_when_no_grass_is_found() -> None:
    grey = np.full((360, 640, 3), 90, np.uint8)
    cv2.line(grey, (20, 300), (620, 60), (240, 240, 240), 2)
    result = detect_markings(grey)
    assert result.field_fallback
    assert result.field_fraction == 1.0
    assert any("whole frame" in w for w in result.warnings)
    assert len(result.segments) >= 1


def test_rejects_non_bgr_input() -> None:
    with pytest.raises(ValueError):
        detect_markings(np.zeros((100, 100), np.uint8))
    with pytest.raises(ValueError):
        detect_markings(np.zeros((100, 100, 3), np.float32))


def test_stages_expose_intermediate_masks(frame: np.ndarray) -> None:
    stages, scale = run_stages(frame)
    assert stages.image.shape[:2] == (540, 960)
    assert stages.field.shape == stages.kept.shape == (540, 960)
    assert not stages.kept[~stages.centreline.mask].any()
    assert scale == pytest.approx(W / 960)


# --- ridge and centreline details ---------------------------------------------------


def _vertical_line(centre: float, width_sigma: float, peak: float, base: float = 60.0) -> np.ndarray:
    x = np.arange(200, dtype=np.float64)
    row = base + peak * np.exp(-0.5 * ((x - centre) / width_sigma) ** 2)
    return np.clip(np.tile(row, (120, 1)), 0, 255).astype(np.uint8)


@pytest.mark.parametrize("centre", [80.0, 80.3, 80.5, 80.75])
def test_centreline_is_sub_pixel_accurate(centre: float) -> None:
    channel = _vertical_line(centre, 1.2, 150.0)
    r = rd.ridges(channel, (1.0, 1.6, 2.6))
    line = rd.centreline(r.strength > 8, r)
    xs = line.points[20:100][line.mask[20:100]][:, 0]
    assert len(xs) >= 70
    assert abs(float(np.median(xs)) - centre) < 0.1


def test_gap_between_shadows_is_not_a_line() -> None:
    """Grass between two dark shadows is a ridge, but no brighter than the grass."""
    grass = np.full((120, 200), 120, np.float32)
    grass[:, 60:64] = 50  # two leg shadows
    grass[:, 67:71] = 50
    grass[:, 140:143] = 230  # a painted line
    channel = cv2.GaussianBlur(grass, (0, 0), 0.8).astype(np.uint8)
    r = rd.ridges(channel, (1.0, 1.6, 2.6))
    bright = rd.brighter_than_background(channel, 31, 8.0)
    ridge = r.strength > 8
    assert ridge[:, 64:67].any()  # the gap does look like a ridge...
    assert not (ridge & bright)[:, 55:75].any()  # ...but fails the brightness check
    assert (ridge & bright)[:, 139:144].any(axis=1).all()


def test_texture_suppression_keeps_lines_and_junctions_but_not_nets() -> None:
    image = np.full((200, 400), 70, np.uint8)
    cv2.line(image, (10, 150), (390, 150), 220, 2)  # a line...
    cv2.line(image, (100, 150), (100, 20), 220, 2)  # ...meeting another
    for k in range(250, 390, 6):  # a net: grid with 6 px cells
        cv2.line(image, (k, 10), (k, 110), 220, 1)
    for k in range(10, 110, 6):
        cv2.line(image, (250, k), (390, k), 220, 1)
    r = rd.ridges(image, (1.0, 1.6, 2.6))
    line = rd.centreline(r.strength > 8, r)
    kept = rd.suppress_texture(line, 35, 1.5)
    assert kept[148:153, 20:240].any(axis=0).mean() > 0.95  # horizontal line kept
    assert kept[30:140, 98:103].any(axis=1).mean() > 0.9  # vertical line kept up to the junction
    assert kept[148:153, 95:106].any()  # junction kept
    assert kept[30:100, 270:370].mean() < 0.01  # net removed


# --- segment merging and junction typing ---------------------------------------------

S = DetectionSettings()


def test_merge_joins_collinear_pieces_across_a_gap() -> None:
    segs = np.array([[0, 0, 100, 0], [110, 0.5, 200, 1.0]], float)
    merged = merge_collinear(segs, 2.0, 2.5, 25.0)
    assert len(merged) == 1
    assert min(merged[0][0], merged[0][2]) == pytest.approx(0, abs=1e-6)
    assert max(merged[0][0], merged[0][2]) == pytest.approx(200, abs=0.1)


@pytest.mark.parametrize(
    "other",
    [
        [110, 10, 200, 10],  # parallel, 10 px away
        [110, 0, 200, 20],  # at an angle
        [160, 0, 250, 0],  # collinear but 60 px beyond the gap allowance
    ],
)
def test_merge_keeps_separate_lines_apart(other: list[float]) -> None:
    segs = np.array([[0, 0, 100, 0], other], float)
    assert len(merge_collinear(segs, 2.0, 2.5, 25.0)) == 2


@pytest.mark.parametrize(
    ("second", "kind"),
    [
        ([100, 0, 100, 100], "L"),  # starts at the first one's end
        ([50, 0, 50, 100], "T"),  # starts in the first one's middle
        ([50, -50, 50, 50], "X"),  # crosses it
        ([105, 10, 105, 100], "L"),  # stops just short of the corner
    ],
)
def test_junction_kinds(second: list[float], kind: str) -> None:
    segs = np.array([[0, 0, 100, 0], second], float)
    found = junctions(segs, S)
    assert len(found) == 1
    u, v, got, i, j, angle = found[0]
    assert got == kind
    assert angle == pytest.approx(90)
    assert {i, j} == {0, 1}


def test_no_junction_for_near_parallel_or_distant_segments() -> None:
    assert junctions(np.array([[0, 0, 100, 0], [0, 5, 100, 15]], float), S) == []  # 5.7 degrees
    assert junctions(np.array([[0, 0, 100, 0], [150, 40, 150, 100]], float), S) == []  # too far


def test_nearby_junctions_are_merged() -> None:
    segs = np.array([[0, 0, 100, 0], [0, 1, 100, 1], [50, -50, 50, 50]], float)
    assert len(junctions(segs, S)) == 1

"""Tests for geometric correspondence matching and the pitch's symmetry.

Synthetic views draw the template's straight markings through a known
homography as the classical detector would report them (broken into
pieces, with a distractor line) and check that the matcher names them and
recovers the view, and that turning the pitch end for end and choosing the
end from other frames work. Accuracy on real frames is measured on SoccerNet
(see the experiment write-up), not here.
"""

from __future__ import annotations

import numpy as np
import pytest

from backend.vision.calibration.correspondence import (
    families,
    hypotheses,
    merge_lines,
    turned,
    turned_detection,
    turned_evidence,
    turned_homography,
)
from backend.vision.calibration.correspondence.matcher import axis, match_family, slots
from backend.vision.calibration.correspondence.symmetry import choose_end, turned_position
from backend.vision.calibration.hybrid_calibration.calibrator import PreparedFrame, fit_prepared
from backend.vision.calibration.hybrid_calibration.template import primitives, project
from backend.vision.calibration.camera_model.refine import CameraPrior
from backend.vision.calibration.pitch_model import DEFAULT_PITCH, landmark_map
from backend.vision.calibration.semantic_markings.classes import KEYPOINT_IDS, LINE_IDS
from tests.unit.test_hybrid_calibration import H, VIEW, W, camera_homography, synthetic_detection, synthetic_evidence

BEHIND_GOAL = camera_homography(1100.0, (-25.0, 34.0, 12.0), (14.0, 34.0))
RIGHT_END = camera_homography(2200.0, (70.0, 100.0, 18.0), (92.0, 30.0))


def segments_for(h: np.ndarray, seed: int = 0, distractor: bool = True) -> np.ndarray:
    """Straight markings through ``h`` as broken classical segments."""
    rng = np.random.default_rng(seed)
    segs = []
    for prim in primitives(DEFAULT_PITCH).values():
        if prim.kind != "line":
            continue
        img, front = project(h, prim.samples(0.05))
        ok = front & (img[:, 0] >= 0) & (img[:, 0] < W) & (img[:, 1] >= 0) & (img[:, 1] < H)
        img = img[ok]
        if len(img) < 2:
            continue
        arc = np.concatenate([[0], np.cumsum(np.hypot(*np.diff(img, axis=0).T))])
        t = 0.0
        while t < arc[-1]:
            length, gap = rng.uniform(40, 150), rng.uniform(0, 30)
            a = np.searchsorted(arc, t)
            b = min(np.searchsorted(arc, t + length), len(img) - 1)
            if b > a and arc[b] - arc[a] > 30:
                segs.append([*img[a], *img[b]])
            t += length + gap
    if distractor:
        segs.append([10, 30, 900, 60])  # an advertising board's edge, say
    return np.array(segs) + rng.normal(0, 0.3, (len(segs), 4))


def max_error(h_fit: np.ndarray, h_true: np.ndarray) -> float:
    pitch = np.array([[x, z] for x in np.linspace(0, 105, 22) for z in np.linspace(0, 68, 15)])
    a, fa = project(h_fit, pitch)
    b, fb = project(h_true, pitch)
    seen = fa & fb & (b[:, 0] > 0) & (b[:, 0] < W) & (b[:, 1] > 0) & (b[:, 1] < H)
    return float(np.max(np.hypot(*(a - b).T)[seen]))


# --- symmetry ------------------------------------------------------------------------


def test_turning_names_is_a_symmetry_of_the_template():
    assert turned("corner_top_left") == "corner_bottom_right"
    assert turned("penalty_area_left_top") == "penalty_area_right_bottom"
    assert turned("goal_left_post_top") == "goal_right_post_bottom"
    assert turned("halfway_line") == "halfway_line"
    assert set(map(turned, LINE_IDS)) == set(LINE_IDS)
    assert set(map(turned, KEYPOINT_IDS)) == set(KEYPOINT_IDS)
    d = DEFAULT_PITCH
    lm = landmark_map(d)
    for name, item in lm.items():
        twin = lm[turned(name)]
        assert (twin.x, twin.z) == pytest.approx((d.length - item.x, d.width - item.z))
        assert turned(turned(name)) == name


def test_turned_homography_maps_the_twin_points():
    h2 = turned_homography(VIEW, DEFAULT_PITCH)
    p = np.array([[16.5, 13.84]])
    assert np.allclose(project(h2, p)[0], project(VIEW, np.array([[105 - 16.5, 68 - 13.84]]))[0])


def test_turned_detection_and_evidence_rename_everything():
    det = synthetic_detection(VIEW)
    ev = synthetic_evidence(VIEW)
    t_det, t_ev = turned_detection(det), turned_evidence(ev)
    assert [k.landmark_id for k in t_det.keypoints] == [turned(k.landmark_id) for k in det.keypoints]
    c = LINE_IDS.index("penalty_area_left_top")
    assert np.array_equal(t_ev.probs[:, LINE_IDS.index("penalty_area_right_bottom")], ev.probs[:, c])
    assert np.array_equal(t_ev.points, ev.points)


def test_choose_end_follows_the_other_frames():
    d = DEFAULT_PITCH
    here = np.array([-20.0, 12.0, 34.0])           # behind the left goal
    there = turned_position(here, d)                 # behind the right goal
    assert choose_end(here, d, there + [1.0, 0.0, 2.0])
    assert not choose_end(here, d, here + [1.0, 0.0, -1.0])
    assert not choose_end(here, d, None)
    # A prior far from both ends says nothing.
    assert not choose_end(here, d, np.array([52.5, 15.0, 120.0]))


# --- lines and vanishing points --------------------------------------------------------


def test_broken_segments_merge_into_lines():
    lines = merge_lines(np.array([[0, 0, 100, 1], [150, 1.5, 300, 3], [0, 50, 100, 51]], float), W)
    assert len(lines) == 2
    long = max(lines, key=lambda ln: ln.length)
    assert long.length == pytest.approx(300, abs=1) and long.support == pytest.approx(250, abs=2)


def test_lines_fall_into_two_vanishing_point_families():
    fams = families(merge_lines(segments_for(VIEW, distractor=False), W))
    assert len(fams) == 2 and all(len(f.lines) >= 2 for f in fams)


def test_the_family_coordinate_is_affine_in_pitch_position():
    """Lines x = const, carried onto a transversal through the other
    family's vanishing point with that point sent to infinity, have
    coordinates affine in x: the property the spacing match relies on."""
    vx = VIEW @ np.array([1.0, 0.0, 0.0])  # image of the x direction
    vz = VIEW @ np.array([0.0, 1.0, 0.0])
    ax = axis(vx, vz, W, H)
    xs = np.array([0.0, 5.5, 16.5, 30.0])
    points = project(VIEW, np.column_stack([xs, np.full(4, 30.0)]))[0]
    s = ax.of_points(points)
    coef = np.polyfit(xs, s, 1)
    assert np.allclose(np.polyval(coef, xs), s, atol=1e-6)


def test_spacing_match_finds_the_template_lines():
    across, _ = slots(DEFAULT_PITCH)
    # Goal line, goal-area front and penalty-area front, seen 3 px per metre.
    s = 3.0 * np.array([0.0, 5.5, 16.5]) + 40.0
    matches = match_family(s, np.full(3, 1.0), across, 105.0, (90.0, 120.0))
    assert any(m.slot == (0, 1, 2) and m.alpha == pytest.approx(3.0) for m in matches)
    # Seen from the other side, the order is reversed (alpha < 0).
    matches = match_family(-s, np.full(3, 1.0), across, 105.0, (90.0, 120.0))
    assert any(m.slot == (0, 1, 2) and m.alpha < 0 for m in matches)
    assert all(m.matched >= 2 for m in matches)


# --- whole views -------------------------------------------------------------------------


@pytest.mark.parametrize("h", [VIEW, BEHIND_GOAL, RIGHT_END], ids=["main", "behind-goal", "right-end"])
def test_matcher_names_the_lines_of_a_view(h):
    found = hypotheses(segments_for(h), W, H, synthetic_evidence(h))
    assert found
    best = found[0]
    # Up to the end-for-end symmetry, which no line can settle.
    error = min(max_error(best.homography, h), max_error(turned_homography(best.homography, best.dimensions), h))
    assert error < 15.0
    assert best.matched >= 4


def test_matcher_prefers_the_near_side_camera():
    best = hypotheses(segments_for(VIEW), W, H, synthetic_evidence(VIEW))[0]
    assert best.details["camera"][1] > DEFAULT_PITCH.width / 2
    assert max_error(best.homography, VIEW) < 15.0


def test_matcher_with_too_few_lines_returns_nothing():
    assert hypotheses(np.array([[0, 0, 100, 0]], float), W, H, synthetic_evidence(VIEW)) == []


# --- the calibrator's end choice ----------------------------------------------------------


def _prepared(h: np.ndarray) -> PreparedFrame:
    return PreparedFrame(synthetic_detection(h), synthetic_evidence(h), None, {}, segments_for(h))


def test_swap_ends_turns_the_calibration():
    frame = _prepared(VIEW)
    plain = fit_prepared(frame, camera=False)
    swapped = fit_prepared(frame, swap_ends=True, camera=False)
    assert plain.ends == "as_detected" and swapped.ends == "swapped_by_user"
    h1, h2 = np.array(plain.homography_pitch_to_image), np.array(swapped.homography_pitch_to_image)
    assert max_error(h2, turned_homography(h1, plain.dimensions)) < 1.0


def test_other_frames_of_the_camera_choose_the_end():
    frame = _prepared(VIEW)
    plain = fit_prepared(frame)
    x, y, z = plain.camera.pose.position_m
    twin = turned_position(np.array([x, y, z]), plain.dimensions)
    chosen = fit_prepared(frame, camera_prior=CameraPrior(tuple(twin), 2.0))
    assert chosen.ends == "swapped_to_match_other_frames"
    assert chosen.camera.pose.position_m == pytest.approx(tuple(twin), abs=1.0)
    same = fit_prepared(frame, camera_prior=CameraPrior((x, y, z), 2.0))
    assert same.ends == "as_detected"
    assert "camera position from other frames" in same.camera.evidence

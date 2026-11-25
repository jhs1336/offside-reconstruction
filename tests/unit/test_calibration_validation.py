"""Calibration validation: measurements, decisions, debug image, and the
acceptance experiment's bookkeeping."""

from __future__ import annotations

import numpy as np
import pytest

from backend.vision.calibration.hybrid_calibration.models import map_image_to_pitch
from backend.vision.calibration.hybrid_calibration.template import primitives
from backend.vision.calibration.models import PitchDimensions
from backend.vision.calibration.pitch_model import DEFAULT_PITCH, landmark_map
from backend.vision.calibration.semantic_markings.classes import LINE_IDS
from backend.vision.calibration.semantic_markings.models import SemanticKeypoint
from backend.vision.calibration.validation import (
    AcceptanceRule,
    Click,
    Detections,
    Mapping,
    classical_detections,
    decide,
    measure,
    passes,
    validate,
    validate_manual,
)
from backend.vision.calibration.validation.measure import PolylineIndex, predicted_markings
from backend.vision.calibration.validation.overlay import draw_validation
from backend.vision.evaluation.acceptance import choose, evaluate, interval, judge, upper_bound

from tests.unit.synthetic_broadcast import broadcast_camera, make_world, render

W, H = 640, 360
#: A main-camera view of the left half, with a slight lens.
CAMERA = broadcast_camera(np.array([52.5, 19.0, 108.0]), -18.0, 13.0, 700.0, W, H, lens_k=0.03)


def _mapping(h: np.ndarray | None = None, k: float = CAMERA.lens_k) -> Mapping:
    return Mapping(CAMERA.ground_homography() if h is None else h, k, DEFAULT_PITCH, W, H)


def _shifted(dx_m: float) -> np.ndarray:
    """The true homography with the pitch slid ``dx_m`` along its length."""
    return CAMERA.ground_homography() @ np.array([[1.0, 0.0, -dx_m], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]])


def _perfect_detections(mapping: Mapping, step_m: float = 0.05) -> Detections:
    """Named paint exactly on every marking in view, and every landmark."""
    points, probs = [], []
    for class_id, prim in primitives(mapping.dimensions).items():
        image = mapping.to_image(prim.samples(step_m))
        keep = np.all(np.isfinite(image), axis=1) & (image[:, 0] >= 0) & (image[:, 0] <= W) \
            & (image[:, 1] >= 0) & (image[:, 1] <= H)
        for p in image[keep]:
            points.append(p)
            row = np.zeros(len(LINE_IDS), np.float32)
            row[LINE_IDS.index(class_id)] = 0.9
            probs.append(row)
    kps = []
    for lm in landmark_map(mapping.dimensions).values():
        (u, v), = mapping.to_image(np.array([[lm.x, lm.z]]))
        if np.isfinite(u) and 0 <= u <= W and 0 <= v <= H:
            kps.append(SemanticKeypoint(landmark_id=lm.id, u=float(u), v=float(v), confidence=0.9))
    return Detections(line_points=np.array(points), line_probs=np.array(probs), keypoints=tuple(kps))


def test_polyline_distances_are_exact() -> None:
    index = PolylineIndex([np.array([[0.0, 0.0], [10.0, 0.0], [10.0, 10.0]])])
    dist, foot = index.nearest(np.array([[5.0, 3.0], [12.0, 5.0], [-4.0, -3.0]]))
    assert dist == pytest.approx([3.0, 2.0, 5.0])
    assert foot == pytest.approx(np.array([[5.0, 0.0], [10.0, 5.0], [0.0, 0.0]]))
    empty, _ = PolylineIndex([]).nearest(np.array([[1.0, 1.0]]))
    assert np.isinf(empty).all()


def test_a_right_calibration_explains_perfect_detections() -> None:
    mapping = _mapping()
    m = measure(mapping, _perfect_detections(mapping))
    assert m.line_stats.count > 500 and m.line_stats.max_px < 0.05
    assert m.landmark_stats.count >= 4 and m.landmark_stats.max_px < 1e-6
    assert m.explained_share == 1.0
    assert m.predicted_coverage > 0.99
    # Residual vectors are drawn from named points to their own marking.
    assert m.vectors and max(v.error_px for v in m.vectors) < 0.05
    assert m.unexplained == []


def test_a_wrong_calibration_shows_in_every_measurement() -> None:
    truth = _mapping()
    detections = _perfect_detections(truth)
    wrong = measure(_mapping(_shifted(2.0)), detections)
    assert wrong.landmark_stats.median_px > 10
    assert wrong.line_stats.p90_px > 5
    assert wrong.explained_share < 0.8 and wrong.predicted_coverage < 0.8
    assert wrong.unexplained


def test_mirrored_names_are_measured_against_the_twin_marking() -> None:
    """The automatic fit may use a left-right mirrored name; the named
    residual takes whichever of a marking and its twin the points fit."""
    mapping = _mapping()
    d = _perfect_detections(mapping)
    swap = [LINE_IDS.index(c.replace("left", "@").replace("right", "left").replace("@", "right")) for c in LINE_IDS]
    mirrored = Detections(d.line_points, d.line_probs[:, swap], keypoints=())
    assert measure(mapping, mirrored).line_stats.max_px < 0.05


def test_clicks_and_landmarks_are_reported_with_world_positions() -> None:
    mapping = _mapping()
    lm = landmark_map()["left_penalty_area_corner_top"]
    (u, v), = mapping.to_image(np.array([[lm.x, lm.z]]))
    m = measure(mapping, None, [Click(lm.id, u + 3.0, v + 4.0, lm.x, 0.0, lm.z)])
    (click,) = m.landmarks
    assert click.source == "click" and click.error_px == pytest.approx(5.0)
    assert (click.x, click.y, click.z) == (lm.x, 0.0, lm.z)
    assert m.click_stats.count == 1 and m.landmark_stats.count == 0
    # Without a camera a click above the ground cannot be placed.
    above = measure(mapping, None, [Click("left_crossbar_top", 10.0, 10.0, 0.0, 2.44, 30.34)])
    assert above.landmarks[0].error_px is None


def test_the_world_grid_labels_map_back_to_their_pitch_positions() -> None:
    mapping = _mapping()
    m = measure(mapping, None)
    assert {g.axis for g in m.grid} == {"x", "z"}
    assert m.labels
    back = map_image_to_pitch(mapping.homography, mapping.lens_k, W, H, np.array([(l.u, l.v) for l in m.labels]))
    assert back == pytest.approx(np.array([(l.x, l.z) for l in m.labels]), abs=1e-6)


def test_manual_validation_against_the_classical_detector_on_real_pixels() -> None:
    """On a rendered frame, the classical detector's paint lies on the true
    calibration and not on a wrong one; no network is needed."""
    frame = render(make_world(), CAMERA)
    detections = classical_detections(frame)
    assert detections.line_probs is None and len(detections.line_points) > 100
    manual = validate_manual(CAMERA.ground_homography(), DEFAULT_PITCH, W, H, None, detections, [])
    assert manual.method == "manual" and manual.evidence == "classical"
    # The truth has a lens, which a manual homography leaves out; measure
    # the true mapping, lens included, against a wrong one.
    right = validate(_mapping(), detections, method="manual")
    wrong = validate(_mapping(_shifted(1.5)), detections, method="manual")
    assert right.evidence == "classical" and right.line_stats.count == 0
    # Some detected "paint" is crowd texture, so not all of it is explained;
    # what lies on the pitch lines lies on them closely.
    assert right.explained_share > 0.6 and right.any_line_stats.median_px < 1.0
    assert right.predicted_coverage > 0.8
    assert wrong.explained_share < right.explained_share - 0.2
    assert wrong.predicted_coverage < right.predicted_coverage - 0.3
    assert wrong.any_line_stats.median_px > 3.0
    assert right.acceptance.basis == "user" and right.acceptance.decision == "needs_review"
    assert any("no names" in w for w in right.warnings)


def test_validate_manual_without_a_fit_says_what_to_do() -> None:
    v = validate_manual(None, DEFAULT_PITCH, W, H, None, None, [])
    assert v.acceptance.decision == "failed" and "four ground landmarks" in v.acceptance.reasons[0]


FEATURES = {"confidence": "high", "uncertainty_px": 0.8, "landmark_max_px": 3.0, "line_p90_px": 0.9,
            "explained_share": 0.7, "coverage": 0.85, "camera_beside_pitch": True}


def test_the_rule_accepts_only_when_every_check_passes() -> None:
    rule = AcceptanceRule(max_uncertainty_px=1.0, max_line_p90_px=1.5, min_coverage=0.8, camera_beside_pitch=True)
    assert passes(FEATURES, rule)
    a = decide(FEATURES, rule, by_rule=True, width=1920)
    assert a.decision == "accepted" and a.basis == "rule" and a.reasons == []
    # Thresholds are shown in the frame's pixels (here twice 960 wide).
    unc = next(c for c in a.checks if c.id == "max_uncertainty_px")
    assert unc.threshold == pytest.approx(2.0) and unc.value == pytest.approx(1.6)
    for change, reason in (({"coverage": 0.5}, "predicted markings"), ({"confidence": "medium"}, "confidence is"),
                           ({"camera_beside_pitch": False}, "ends"), ({"uncertainty_px": 3.0}, "loose"),
                           ({"uncertainty_px": None}, "could not be measured")):
        worse = {**FEATURES, **change}
        assert not passes(worse, rule)
        d = decide(worse, rule, by_rule=True)
        assert d.decision == "needs_review" and any(reason in r for r in d.reasons), change
    # With a person's points the rule only advises.
    advice = decide(FEATURES, rule, by_rule=False)
    assert advice.basis == "user" and advice.decision == "needs_review" and advice.reliability is None
    # Advice leaves out what could not be measured (a manual fit has no uncertainty).
    manual = decide({**FEATURES, "uncertainty_px": None, "confidence": None}, rule, by_rule=False)
    assert "max_uncertainty_px" not in {c.id for c in manual.checks} and manual.reasons == []


def test_the_default_rule_is_the_experiments() -> None:
    from backend.vision.calibration.validation.acceptance import DEFAULT_RULE

    assert DEFAULT_RULE.confidences == ("high",)
    assert DEFAULT_RULE.max_uncertainty_px == 1.25 and DEFAULT_RULE.max_landmark_px == 12.0
    no_landmarks = decide({**FEATURES, "landmark_max_px": None}, by_rule=True)
    assert no_landmarks.decision == "needs_review"
    assert no_landmarks.reasons == ["The network found no landmark to check the calibration against."]


def test_rules_round_trip_through_json() -> None:
    rule = AcceptanceRule(confidences=("high", "medium"), max_landmark_px=5.0)
    assert AcceptanceRule.from_dict(rule.as_dict()) == rule


def test_the_debug_image_draws_every_layer() -> None:
    mapping = _mapping()
    detections = _perfect_detections(mapping)
    v = validate(mapping, detections, [Click("left_penalty_spot", 100.0, 200.0, 11.0, 0.0, 34.0)], method="manual")
    frame = np.full((H, W, 3), 90, np.uint8)
    out = draw_validation(frame, mapping, v)
    assert out.shape == frame.shape and out.dtype == np.uint8
    assert (out != (frame * 0.55).astype(np.uint8)).any(axis=2).mean() > 0.02
    # Without a mapping (a failed calibration) it still draws the panel.
    failed = validate_manual(None, DEFAULT_PITCH, W, H, None, None, [])
    assert draw_validation(frame, None, failed).shape == frame.shape


# --- the acceptance experiment ------------------------------------------------


def _record(name: str, hybrid: float, turned: float, ceiling: float = 1.0, confidence: str = "high",
            coverage: float = 0.9, judged: int = 3) -> dict:
    marks = [f"m{i}" for i in range(judged)]
    return {
        "name": name, "status": "ok",
        "validation": {**FEATURES, "confidence": confidence, "coverage": coverage},
        "marking_errors_px": {"hybrid": {m: hybrid for m in marks}, "hybrid_turned": {m: turned for m in marks},
                              "ceiling": {m: ceiling for m in marks}},
    }


def test_frames_are_judged_only_on_markings_the_annotations_fit() -> None:
    right = judge(_record("a", 3.0, 500.0))
    assert right.wrong_geometry is False and right.wrong_strict is False
    turned = judge(_record("b", 500.0, 3.0))
    assert turned.wrong_geometry is False and turned.wrong_strict is True
    off = judge(_record("c", 30.0, 400.0))
    assert off.wrong_geometry is True
    # Annotations the pitch model cannot fit cannot judge the frame.
    assert judge(_record("d", 30.0, 30.0, ceiling=20.0)).wrong_geometry is None
    assert judge(_record("e", 30.0, 30.0, judged=1)).wrong_geometry is None
    failed = judge({"name": "f", "status": "failed", "validation": None, "marking_errors_px": {}})
    assert not failed.calibrated and failed.wrong_geometry is None


def test_clopper_pearson_bounds() -> None:
    assert upper_bound(0, 299) == pytest.approx(0.00997, abs=2e-4)  # the "rule of three"
    low, high = interval(5, 100)
    assert low < 0.05 < high and low == pytest.approx(0.0164, abs=1e-3) and high == pytest.approx(0.1128, abs=1e-3)
    assert upper_bound(0, 0) == 1.0


def test_choose_keeps_the_upper_bound_under_the_target() -> None:
    # 400 right frames with high coverage; 40 wrong ones, all with low coverage.
    frames = [judge(_record(f"r{i}", 2.0, 500.0, coverage=0.9)) for i in range(400)]
    frames += [judge(_record(f"w{i}", 40.0, 500.0, coverage=0.45)) for i in range(40)]
    rule, curve = choose(frames, target=0.02)
    assert rule.min_coverage is not None and 0.45 < rule.min_coverage <= 0.9
    result = evaluate(rule, frames, "val")
    assert result["accepted"]["frames"] == 400 and result["accepted"]["wrong"] == 0
    assert result["needs_review"]["wrong"] == 40
    assert result["accepted"]["wrong_rate_upper_95"] <= 0.02
    # The simplest rule wins: no check that is not needed.
    assert rule.max_uncertainty_px is None and rule.max_landmark_px is None and not rule.camera_beside_pitch
    assert [c["target"] for c in curve][:2] == [0.005, 0.01]


def test_dimensions_other_than_the_default_are_measured() -> None:
    dims = PitchDimensions(length=100.0, width=64.0)
    m = Mapping(CAMERA.ground_homography(), CAMERA.lens_k, dims, W, H)
    assert predicted_markings(m)

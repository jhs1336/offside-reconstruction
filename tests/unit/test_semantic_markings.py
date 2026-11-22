"""Tests for the learned semantic pitch-marking detector's deterministic parts.

The network's accuracy is measured by the SoccerNet benchmark, not here.
These tests pin down everything around it: the class vocabulary against the
pitch template, label derivation from SoccerNet-style annotations (built by
projecting the template through a known homography), mirroring, targets,
decoding, checkpoints, and a tiny end-to-end training run on CPU.
"""

from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path

import cv2
import numpy as np
import pytest
import torch

from backend.vision.calibration import homography as hg
from backend.vision.calibration.pitch_model import DEFAULT_PITCH, landmark_map, markings
from backend.vision.calibration.semantic_markings import classes as cl
from backend.vision.calibration.semantic_markings.dataset import (
    Augmentation,
    SampleGeometry,
    index_affine,
    is_validation_match,
    prepare,
    random_affine,
)
from backend.vision.calibration.semantic_markings.decode import DecodeSettings, decode, fit_straight, resolve_mirrors
from backend.vision.calibration.semantic_markings.detector import (
    SemanticMarkingDetector,
    build_network,
    calibrate,
    correspondences,
    save_checkpoint,
)
from backend.vision.calibration.semantic_markings.labels import (
    SemanticLabels,
    cross_straight,
    derive_keypoints,
    from_soccernet,
)
from backend.vision.calibration.semantic_markings.detector import line_crossings
from backend.vision.calibration.semantic_markings.models import SemanticDetection, SemanticKeypoint, SemanticLine
from backend.vision.calibration.semantic_markings.network import SemanticMarkingNet
from backend.vision.calibration.semantic_markings.targets import render
from backend.vision.calibration.semantic_markings import train as train_module
from backend.vision.calibration.semantic_markings.train import TrainConfig, quality_focal_loss, train
from backend.vision.evaluation.soccernet_calibration import split_of

W, H = 960, 540
#: A broadcast-like view of the left penalty area: pitch (x, z) metres to pixels.
VIEW = cv2.getPerspectiveTransform(
    np.float32([(0, 5), (30, 5), (30, 63), (0, 63)]),
    np.float32([(120, 110), (870, 100), (1010, 530), (-80, 520)]),
).astype(np.float64)
VISIBLE = {
    "corner_top_left", "left_penalty_area_goal_line_top", "left_penalty_area_corner_top",
    "left_penalty_arc_top", "left_penalty_arc_bottom", "left_penalty_area_corner_bottom",
    "left_goal_area_goal_line_top", "left_goal_area_corner_top", "left_goal_area_corner_bottom",
    "left_goal_area_goal_line_bottom", "left_goal_post_top", "left_goal_post_bottom",
}
POST_HEIGHT_PX = 40.0


def _dense(points, step: float) -> np.ndarray:
    out = [np.asarray(points[0], dtype=float)]
    for a, b in zip(points[:-1], points[1:]):
        a, b = np.asarray(a, float), np.asarray(b, float)
        n = max(1, int(np.ceil(np.hypot(*(b - a)) / step)))
        out += [a + (b - a) * t for t in np.linspace(0, 1, n + 1)[1:]]
    return np.array(out)


def _visible_run(img: np.ndarray, width: float, height: float) -> np.ndarray | None:
    inside = (img[:, 0] >= 0) & (img[:, 0] <= width) & (img[:, 1] >= 0) & (img[:, 1] <= height)
    best, start = None, None
    for i, ok in enumerate(list(inside) + [False]):
        if ok and start is None:
            start = i
        elif not ok and start is not None:
            if best is None or i - start > best[1] - best[0]:
                best = (start, i)
            start = None
    return None if best is None or best[1] - best[0] < 2 else img[best[0]:best[1]]


def soccernet_polylines(h: np.ndarray, width: float = W, height: float = H) -> dict[str, np.ndarray]:
    """What a SoccerNet annotator would draw for the template seen through
    ``h``: the visible part of each marking, posts rising from the goal line
    and the crossbar joining their tops."""
    out = {}
    for c in cl.LINE_CLASSES:
        pitch = cl.line_pitch_points(c)
        if pitch is None:
            continue
        run = _visible_run(hg.apply(h, _dense(pitch, 0.25)), width, height)
        if run is not None:
            out[c.soccernet] = run[[0, -1]] if c.kind == "straight" else run[::8]
    d = DEFAULT_PITCH
    for side, x0 in (("left", 0.0), ("right", d.length)):
        bases = {}
        for end, z in (("top", d.width / 2 - d.goal_width / 2), ("bottom", d.width / 2 + d.goal_width / 2)):
            base = hg.apply(h, np.array([[x0, z]]))[0]
            if 0 <= base[0] <= width and POST_HEIGHT_PX <= base[1] <= height:
                bases[end] = base
                out[cl.LINE_BY_ID[f"goal_{side}_post_{end}"].soccernet] = np.array([base, base - (0, POST_HEIGHT_PX)])
        if len(bases) == 2:
            out[cl.LINE_BY_ID[f"goal_{side}_crossbar"].soccernet] = np.array(
                [bases["top"] - (0, POST_HEIGHT_PX), bases["bottom"] - (0, POST_HEIGHT_PX)])
    return out


def _projected(landmark_id: str, h: np.ndarray = VIEW) -> np.ndarray:
    return hg.apply(h, np.array([cl.keypoint_pitch_position(landmark_id)]))[0]


def _synthetic_image(polylines: dict[str, np.ndarray]) -> np.ndarray:
    image = np.full((H, W, 3), (60, 140, 70), np.uint8)
    for line in polylines.values():
        pts = np.round(line * 16).astype(np.int32).reshape(-1, 1, 2)
        cv2.polylines(image, [pts], False, (235, 240, 235), 3, cv2.LINE_AA, shift=4)
    return image


# --- vocabulary ---------------------------------------------------------------


def test_every_soccernet_class_maps_to_one_line_class():
    names = [c.soccernet for c in cl.LINE_CLASSES]
    assert len(set(names)) == len(names) == 26
    assert len(set(cl.LINE_IDS)) == len(cl.LINE_IDS)


def test_line_classes_point_at_template_geometry():
    template = {m.id: m.points for m in markings()}
    for c in cl.LINE_CLASSES:
        if c.kind == "goal_frame":
            assert c.marking_id is None and cl.line_pitch_points(c) is None
            continue
        assert c.marking_id in template
        pts = cl.line_pitch_points(c)
        assert len(pts) == (2 if c.kind == "straight" else len(template[c.marking_id]))


def test_keypoints_lie_on_both_of_their_lines_in_the_template():
    lm = landmark_map()
    for kp in cl.KEYPOINT_CLASSES:
        assert kp.id in lm
        p = np.array(cl.keypoint_pitch_position(kp.id))
        for line_id in kp.lines:
            pitch = cl.line_pitch_points(cl.LINE_BY_ID[line_id])
            if pitch is None:  # a goal post: its base is on the goal line, checked via the other line
                continue
            dense = _dense(pitch, 0.01)
            assert np.min(np.hypot(*(dense - p).T)) < 0.02, (kp.id, line_id)


def test_crossing_order_runs_from_the_top_of_the_straight_line():
    for kp in cl.KEYPOINT_CLASSES:
        if kp.crossing is None:
            continue
        z = cl.keypoint_pitch_position(kp.id)[1]
        partner = next(k for k in cl.KEYPOINT_CLASSES if k.lines == kp.lines and k.id != kp.id)
        z_partner = cl.keypoint_pitch_position(partner.id)[1]
        assert (z < z_partner) == (kp.crossing == "first")


def test_mirroring_swaps_sides_and_matches_template_symmetry():
    L = DEFAULT_PITCH.length
    for name in cl.KEYPOINT_IDS:
        twin = cl.mirrored(name)
        assert cl.mirrored(twin) == name and twin in cl.KEYPOINT_BY_ID
        x, z = cl.keypoint_pitch_position(name)
        assert np.allclose(cl.keypoint_pitch_position(twin), (L - x, z))
    for c in cl.LINE_CLASSES:
        twin = cl.LINE_BY_ID[cl.mirrored(c.id)]
        assert twin.kind == c.kind
        a, b = cl.line_pitch_points(c), cl.line_pitch_points(twin)
        if a is not None:
            mirrored = {(round(L - x, 6), round(z, 6)) for x, z in a}
            assert mirrored == {(round(x, 6), round(z, 6)) for x, z in b}
    flips = cl.line_flip_indices()
    assert all(flips[flips[i]] == i for i in range(len(flips)))


# --- labels -------------------------------------------------------------------


def test_keypoints_derived_from_annotations_match_the_projected_template():
    labels = from_soccernet(soccernet_polylines(VIEW), W, H)
    assert set(labels.keypoints) == VISIBLE
    for name, p in labels.keypoints.items():
        assert np.hypot(*(p - _projected(name))) < 0.5, name


def test_unknown_classes_and_single_points_are_ignored():
    polylines = soccernet_polylines(VIEW)
    polylines["Line unknown"] = np.array([[1.0, 1.0], [50.0, 50.0]])
    polylines["Side line top"] = polylines["Side line top"][:1]
    labels = from_soccernet(polylines, W, H)
    assert "touchline_top" not in labels.lines and "corner_top_left" not in labels.keypoints


def test_shallow_crossings_and_distant_extrapolations_are_not_labelled():
    a = np.array([[0.0, 100.0], [400.0, 100.0]])
    assert cross_straight(a, np.array([[0.0, 90.0], [400.0, 150.0]]), 10.0) is None  # ~8.5 degrees
    assert cross_straight(a, np.array([[200.0, 0.0], [200.0, 400.0]]), 10.0) is not None
    lines = {"goal_line_left": np.array([[100.0, 0.0], [100.0, 500.0]]),
             "goal_area_left_top": np.array([[160.0, 200.0], [400.0, 200.0]])}  # stops 60 px short
    assert derive_keypoints(lines, W, H) == {}


def test_a_single_arc_crossing_is_named_by_where_the_arc_lies():
    front = np.array([[100.0, 0.0], [100.0, 300.0]])
    # The lower half of a penalty arc: it leaves the box line at v=120 and
    # bulges upwards out of the frame, so only the bottom crossing exists.
    t = np.linspace(0, np.pi / 2, 10)
    arc = np.column_stack([100 + 30 * np.sin(t), 120 - 20 * (1 - np.cos(t))])
    found = derive_keypoints({"penalty_area_left_front": front, "penalty_arc_left": arc}, W, H)
    assert set(found) == {"left_penalty_arc_bottom"}
    assert np.allclose(found["left_penalty_arc_bottom"], (100, 120), atol=1e-6)


def test_mirrored_labels_equal_labels_of_the_mirrored_annotation():
    labels = from_soccernet(soccernet_polylines(VIEW), W, H)
    mirrored = labels.mirrored()
    assert set(mirrored.keypoints) == {cl.mirrored(k) for k in VISIBLE}
    rederived = derive_keypoints(mirrored.lines, W, H)
    assert set(rederived) == set(mirrored.keypoints)
    for name, p in rederived.items():
        assert np.allclose(p, mirrored.keypoints[name], atol=1e-6)
    p = labels.keypoints["left_goal_post_top"]
    assert np.allclose(mirrored.keypoints["right_goal_post_top"], (W - p[0], p[1]))


def test_transform_moves_points_and_drops_those_leaving_the_frame():
    labels = SemanticLabels(100, 100, {"halfway_line": np.array([[10.0, 0.0], [10.0, 100.0]])},
                            {"halfway_top": np.array([10.0, 5.0]), "halfway_bottom": np.array([90.0, 95.0])})
    moved = labels.transformed(np.array([[2.0, 0, -20], [0, 2.0, 0]]), 100, 100)
    assert set(moved.keypoints) == {"halfway_top"}
    assert np.allclose(moved.keypoints["halfway_top"], (0, 10))
    assert np.allclose(moved.lines["halfway_line"], [[0, 0], [0, 200]])


# --- targets and augmentation -------------------------------------------------


def test_heatmaps_peak_on_lines_and_points_with_the_requested_width():
    labels = SemanticLabels(40, 30, {"halfway_line": np.array([[20.5, 0.0], [20.5, 30.0]])},
                            {"halfway_top": np.array([10.5, 10.5])})
    heat = render(labels, 40, 30, line_sigma=1.0, point_sigma=1.5)
    line = heat[cl.LINE_IDS.index("halfway_line")]
    assert line[15, 20] == pytest.approx(1.0)
    assert line[15, 21] == pytest.approx(np.exp(-0.5))
    assert line[15, 24] == 0.0
    point = heat[len(cl.LINE_IDS) + cl.KEYPOINT_IDS.index("halfway_top")]
    assert np.unravel_index(point.argmax(), point.shape) == (10, 10) and point.max() == pytest.approx(1.0)
    assert heat.sum() == pytest.approx(line.sum() + point.sum())


def test_prepare_places_targets_at_scaled_label_positions():
    labels = from_soccernet(soccernet_polylines(VIEW), W, H)
    image = _synthetic_image(soccernet_polylines(VIEW))
    geometry = SampleGeometry()
    inp, target = prepare(image, labels, geometry, None, None)
    assert inp.shape == (360, 640, 3) and target.shape == (58, 180, 320)
    scale = 640 / W / geometry.stride
    for name in ("left_goal_area_corner_top", "left_penalty_area_corner_bottom"):
        heat = target[len(cl.LINE_IDS) + cl.KEYPOINT_IDS.index(name)]
        row, col = np.unravel_index(heat.argmax(), heat.shape)
        expect = labels.keypoints[name] * scale
        assert abs(col + 0.5 - expect[0]) <= 0.5 and abs(row + 0.5 - expect[1]) <= 0.5


def test_flip_augmentation_moves_classes_to_the_other_side():
    labels = from_soccernet(soccernet_polylines(VIEW), W, H)
    image = _synthetic_image(soccernet_polylines(VIEW))
    only_flip = Augmentation(flip=1.0, geometric=0.0, colour=0, contrast=0, blur=0, noise=0)
    inp, target = prepare(image, labels, SampleGeometry(), np.random.default_rng(0), only_flip)
    plain, _ = prepare(image, labels, SampleGeometry(), None, None)
    assert np.abs(inp.astype(int) - cv2.flip(plain, 1).astype(int)).mean() < 2
    k = len(cl.LINE_IDS)
    assert target[k + cl.KEYPOINT_IDS.index("left_goal_post_top")].max() == 0
    assert target[k + cl.KEYPOINT_IDS.index("right_goal_post_top")].max() > 0.9


def test_random_crops_never_show_outside_the_frame():
    rng = np.random.default_rng(1)
    aug = Augmentation(geometric=1.0, rotate=1.0)
    corners = np.array([[0, 0, 1], [640, 0, 1], [640, 360, 1], [0, 360, 1]], float)
    for _ in range(300):
        m = random_affine(rng, (W, H), (640, 360), aug)
        inverse = np.linalg.inv(np.vstack([m, [0, 0, 1]]))
        src = corners @ inverse.T
        assert np.all(src[:, 0] >= -1e-6) and np.all(src[:, 0] <= W + 1e-6)
        assert np.all(src[:, 1] >= -1e-6) and np.all(src[:, 1] <= H + 1e-6)


def test_index_affine_matches_continuous_coordinates():
    m = np.array([[0.5, 0.0, 3.0], [0.0, 0.5, 1.0]])
    idx = index_affine(m)
    # The pixel at index (4, 6) has its centre at continuous (4.5, 6.5).
    cont = m @ np.array([4.5, 6.5, 1.0])
    assert np.allclose(idx @ np.array([4.0, 6.0, 1.0]), cont - 0.5)


def test_validation_matches_are_deterministic_and_about_a_tenth():
    matches = [f"league/season/match {i}" for i in range(2000)]
    share = np.mean([is_validation_match(m) for m in matches])
    assert 0.07 < share < 0.13
    assert [is_validation_match(m) for m in matches[:50]] == [is_validation_match(m) for m in matches[:50]]


# --- decoding -----------------------------------------------------------------


def test_decoding_rendered_targets_recovers_keypoints_and_lines():
    labels = from_soccernet(soccernet_polylines(VIEW), W, H)
    geometry = SampleGeometry()
    _, target = prepare(_synthetic_image(soccernet_polylines(VIEW)), labels, geometry, None, None)
    scale = (geometry.stride * W / 640, geometry.stride * H / 360)
    keypoints, lines = decode(target, scale, DecodeSettings(), frame=(W, H))
    assert {k.landmark_id for k in keypoints} == VISIBLE
    for k in keypoints:
        assert np.hypot(k.u - labels.keypoints[k.landmark_id][0], k.v - labels.keypoints[k.landmark_id][1]) < 1.0
    assert {ln.class_id for ln in lines} == set(labels.lines)
    for ln in lines:
        truth, pts = labels.lines[ln.class_id], np.array(ln.points)
        if ln.kind == "curve":
            # Binned arcs keep the heatmap's rounded halo at their two ends.
            error = np.array([np.min(np.hypot(*(_dense(truth, 0.5) - p).T)) for p in pts])
            assert np.median(error) < 1.0 and error.max() < 5.0, ln.class_id
            continue
        direction = (truth[-1] - truth[0]) / np.hypot(*(truth[-1] - truth[0]))
        across = (pts - truth[0]) @ np.array([-direction[1], direction[0]])
        assert np.abs(across).max() < 1.0, ln.class_id
        length, true_length = np.hypot(*(pts[1] - pts[0])), np.hypot(*(truth[-1] - truth[0]))
        assert true_length - 6 < length < true_length + 6, ln.class_id


def test_ransac_keeps_the_stronger_of_two_parallel_marks():
    heat = np.zeros((60, 100))
    heat[20, 10:90] = 0.9
    heat[40, 30:60] = 0.5
    ys, xs = np.nonzero(heat)
    pts, w = np.column_stack([xs + 0.5, ys + 0.5]), heat[ys, xs]
    ends, _, _ = fit_straight(pts, w, DecodeSettings(), np.random.default_rng(0))
    assert np.allclose(ends[:, 1], 20.5) and ends[:, 0].min() < 11 and ends[:, 0].max() > 89


def _kp(name: str, u: float, v: float, confidence: float) -> SemanticKeypoint:
    return SemanticKeypoint(landmark_id=name, u=u, v=v, confidence=confidence)


def _line(name: str, points, confidence: float) -> SemanticLine:
    c = cl.LINE_BY_ID[name]
    return SemanticLine(class_id=name, kind=c.kind, marking_id=c.marking_id, edge=c.edge,
                        points=[tuple(map(float, p)) for p in points], confidence=confidence)


def test_a_class_on_top_of_its_mirror_keeps_the_frames_side():
    # Most of the frame says "left end", so the more confident right-hand
    # duplicate of the front edge and of the goal post goes.
    keypoints = [_kp("left_goal_post_top", 100, 100, 0.6), _kp("right_goal_post_top", 102, 100, 0.8),
                 _kp("left_goal_area_corner_top", 300, 120, 0.9), _kp("left_penalty_area_corner_top", 500, 90, 0.9)]
    lines = [_line("penalty_area_left_front", [(500, 90), (480, 400)], 0.6),
             _line("penalty_area_right_front", [(499, 100), (482, 380)], 0.7),
             _line("goal_area_left_top", [(80, 120), (300, 120)], 0.9)]
    kept_points, kept_lines = resolve_mirrors(keypoints, lines, overlap_px=9.6)
    assert {k.landmark_id for k in kept_points} == {"left_goal_post_top", "left_goal_area_corner_top",
                                                    "left_penalty_area_corner_top"}
    assert {ln.class_id for ln in kept_lines} == {"penalty_area_left_front", "goal_area_left_top"}


def test_mirrored_classes_apart_from_each_other_are_both_kept():
    # A wide view can show both ends; nothing overlaps, so nothing goes.
    keypoints = [_kp("left_goal_post_top", 50, 300, 0.9), _kp("right_goal_post_top", 900, 300, 0.8)]
    lines = [_line("goal_line_left", [(40, 100), (10, 500)], 0.9), _line("goal_line_right", [(920, 100), (950, 500)], 0.9)]
    kept_points, kept_lines = resolve_mirrors(keypoints, lines, overlap_px=9.6)
    assert len(kept_points) == 2 and len(kept_lines) == 2


def test_mirror_resolution_can_be_switched_off():
    labels = from_soccernet(soccernet_polylines(VIEW), W, H)
    _, target = prepare(_synthetic_image(soccernet_polylines(VIEW)), labels, SampleGeometry(), None, None)
    k = len(cl.LINE_IDS)
    left, right = cl.KEYPOINT_IDS.index("left_goal_post_top"), cl.KEYPOINT_IDS.index("right_goal_post_top")
    target[k + right] = target[k + left] * 0.9  # the network hedges: same place, both names
    scale = (3.0, 3.0)
    on, _ = decode(target, scale, DecodeSettings(), frame=(W, H))
    off, _ = decode(target, scale, DecodeSettings(resolve_mirrors=False), frame=(W, H))
    assert "right_goal_post_top" not in {p.landmark_id for p in on}
    assert "right_goal_post_top" in {p.landmark_id for p in off}


def test_nothing_is_decoded_from_empty_heatmaps():
    keypoints, lines = decode(np.zeros((58, 20, 30), np.float32), (3.0, 3.0))
    assert keypoints == [] and lines == []


# --- network, checkpoints and template matching ---------------------------------


@pytest.mark.parametrize("size", [(72, 128), (45, 80)])
def test_network_output_is_half_the_input_size(size):
    net = SemanticMarkingNet(len(cl.LINE_IDS), len(cl.KEYPOINT_IDS), "resnet18", pretrained=False).eval()
    with torch.no_grad():
        out = net(torch.zeros(2, 3, *size))
    assert out.shape == (2, 58, (size[0] + 1) // 2, (size[1] + 1) // 2)


def test_quality_focal_loss_vanishes_at_the_target():
    target = torch.tensor([0.0, 0.3, 1.0])
    exact = torch.logit(target.clamp(1e-6, 1 - 1e-6))
    assert float(quality_focal_loss(exact, target)) < 1e-6
    assert float(quality_focal_loss(torch.zeros(3), target)) > 0.1


CONFIG = {"backbone": "resnet18", "input_width": 128, "stride": 2, "context_layers": 1,
          "line_sigma": 1.0, "point_sigma": 1.5}


def test_checkpoint_round_trip_and_class_check(tmp_path):
    path = tmp_path / "model.pt"
    save_checkpoint(path, build_network(CONFIG), CONFIG, {"decode": {"keypoint_threshold": 0.42}})
    detector = SemanticMarkingDetector(path, device="cpu")
    assert detector.settings.keypoint_threshold == 0.42
    detection = detector.detect(np.zeros((90, 160, 3), np.uint8))
    assert (detection.image_width, detection.image_height, detection.input_width) == (160, 90, 128)
    payload = torch.load(path, weights_only=True)
    payload["keypoint_ids"] = payload["keypoint_ids"][:-1]
    torch.save(payload, path)
    with pytest.raises(ValueError, match="different classes"):
        SemanticMarkingDetector(path, device="cpu")
    with pytest.raises(FileNotFoundError):
        SemanticMarkingDetector(tmp_path / "missing.pt", device="cpu")


def test_detected_landmarks_calibrate_through_the_manual_solver():
    keypoints = [SemanticKeypoint(landmark_id=k, u=float(_projected(k)[0]), v=float(_projected(k)[1]),
                                  confidence=0.9) for k in sorted(VISIBLE)]
    detection = SemanticDetection(model="test", image_width=W, image_height=H, input_width=640,
                                  input_height=360, keypoints=keypoints)
    pairs = correspondences(detection)
    lm = landmark_map()
    assert all((c.x, c.z) == (lm[c.landmark_id].x, lm[c.landmark_id].z) for c in pairs)
    fit = calibrate(detection)
    assert fit.status == "ok" and fit.quality.rms_image_px < 1e-3
    h = np.array(fit.homography_pitch_to_image)
    probe = np.array([[11.0, 34.0], [16.5, 20.0]])
    assert np.allclose(hg.apply(h, probe), hg.apply(VIEW, probe), atol=1e-6)
    assert correspondences(detection, min_confidence=0.95) == []


def _projected_lines(names: list[str]) -> list[SemanticLine]:
    out = []
    for name in names:
        c = cl.LINE_BY_ID[name]
        pts = hg.apply(VIEW, np.array(cl.line_pitch_points(c)))
        out.append(SemanticLine(class_id=name, kind=c.kind, marking_id=c.marking_id, edge=c.edge,
                                points=[tuple(p) for p in pts], confidence=0.9))
    return out


def test_line_crossings_calibrate_a_frame_without_landmarks():
    names = ["penalty_area_left_front", "penalty_area_left_top", "goal_area_left_front",
             "goal_area_left_top", "goal_line_left", "touchline_top"]
    detection = SemanticDetection(model="test", image_width=W, image_height=H, input_width=640,
                                  input_height=360, lines=_projected_lines(names))
    crossings = line_crossings(detection)
    assert crossings and all(c.landmark_id.startswith("cross:") for c in crossings)
    for c in crossings:
        assert np.allclose(hg.apply(VIEW, np.array([[c.x, c.z]]))[0], (c.u, c.v), atol=1e-6)
    # Parallel template lines never cross; the two front edges are parallel.
    assert not any({"penalty_area_left_front", "goal_area_left_front"} <= set(c.landmark_id[6:].split("+"))
                   for c in crossings)
    assert calibrate(detection).status == "insufficient_points"
    fit = calibrate(detection, use_lines=True)
    assert fit.status == "ok"
    probe = np.array([[11.0, 34.0], [20.0, 50.0]])
    assert np.allclose(hg.apply(np.array(fit.homography_pitch_to_image), probe), hg.apply(VIEW, probe), atol=1e-4)


def test_line_crossings_leave_detected_landmarks_to_the_keypoints():
    corner = "left_penalty_area_corner_top"
    p = _projected(corner)
    detection = SemanticDetection(
        model="test", image_width=W, image_height=H, input_width=640, input_height=360,
        keypoints=[SemanticKeypoint(landmark_id=corner, u=float(p[0]), v=float(p[1]), confidence=0.9)],
        lines=_projected_lines(["penalty_area_left_front", "penalty_area_left_top"]))
    assert line_crossings(detection) == []


# --- end-to-end training --------------------------------------------------------


def _match_names() -> tuple[str, str]:
    """One match name that lands in training and one in validation."""
    train_match = val_match = None
    for i in range(1000):
        name = f"synthetic/2020/match {i}"
        if split_of(name) != "dev":
            continue
        if is_validation_match(name):
            val_match = val_match or name
        else:
            train_match = train_match or name
        if train_match and val_match:
            return train_match, val_match
    raise AssertionError("no suitable match names")


def _write_frame(folder: Path, name: str, h: np.ndarray) -> None:
    polylines = soccernet_polylines(h)
    cv2.imwrite(str(folder / name), _synthetic_image(polylines))
    data = {k: [{"x": float(u) / W, "y": float(v) / H} for u, v in pts] for k, pts in polylines.items()}
    (folder / name).with_suffix(".json").write_text(json.dumps(data), encoding="utf-8")


@pytest.fixture
def tiny_soccernet(tmp_path: Path) -> Path:
    """A SoccerNet-format folder: three training frames and one validation frame."""
    train_match, val_match = _match_names()
    info = {}
    shifted = np.array([[1.0, 0, 15], [0, 1.0, 10], [0, 0, 1.0]]) @ VIEW
    for i, (match, h) in enumerate([(train_match, VIEW), (train_match, shifted),
                                    (train_match, VIEW), (val_match, shifted)]):
        name = f"{i:05d}.jpg"
        _write_frame(tmp_path, name, h)
        league, season, game = match.split("/")
        info[name] = {"league": league, "season": season, "match": f" {game}"}
    (tmp_path / "match_info.json").write_text(json.dumps(info), encoding="utf-8")
    return tmp_path


def _tiny_config(folder: Path, **changes) -> TrainConfig:
    cfg = TrainConfig(data=folder, out=folder / "model.pt", backbone="resnet18", input_width=128,
                      context_layers=1, pretrained=False, epochs=1, batch_size=2, threads=2, warmup_steps=1,
                      val_limit=None, device="cpu")
    return replace(cfg, **changes)


def test_training_runs_end_to_end_and_saves_a_usable_checkpoint(tiny_soccernet):
    cfg = _tiny_config(tiny_soccernet)
    out = cfg.out
    logs: list[str] = []
    assert train(cfg, log=logs.append) == out
    payload = torch.load(out, weights_only=True)
    assert payload["training"]["best_epoch"] == 1 and payload["training"]["train_frames"] == 3
    assert set(payload["decode"]) >= {"keypoint_threshold", "line_threshold"}
    assert out.with_name("model.last.pt").is_file()
    detection = SemanticMarkingDetector(out, device="cpu").detect(_synthetic_image(soccernet_polylines(VIEW)))
    assert detection.image_width == W and any("val loss" in line for line in logs)

    # Resuming continues after the last finished epoch.
    logs.clear()
    train(replace(cfg, epochs=2, resume=True), log=logs.append)
    assert any("resuming after epoch 1" in line for line in logs)
    history = torch.load(out.with_name("model.last.pt"), weights_only=True)["training"]["history"]
    assert [h["epoch"] for h in history] == [1, 2]


def test_training_skips_a_batch_that_runs_out_of_device_memory(tiny_soccernet, monkeypatch):
    real, calls = train_module.heatmap_loss, []

    def flaky(*args, **kwargs):
        calls.append(1)
        if len(calls) == 1:
            raise RuntimeError("level_zero backend failed with error: 39 (UR_RESULT_ERROR_OUT_OF_DEVICE_MEMORY)")
        return real(*args, **kwargs)

    monkeypatch.setattr(train_module, "heatmap_loss", flaky)
    monkeypatch.setattr(train_module.time, "sleep", lambda seconds: None)
    logs: list[str] = []
    out = train(_tiny_config(tiny_soccernet), log=logs.append)
    assert any("out of device memory" in line for line in logs)
    history = torch.load(out, weights_only=True)["training"]["history"]
    assert history[0]["skipped_batches"] == 1


def test_training_does_not_swallow_other_errors(tiny_soccernet, monkeypatch):
    def broken(*args, **kwargs):
        raise RuntimeError("shape mismatch")

    monkeypatch.setattr(train_module, "heatmap_loss", broken)
    with pytest.raises(RuntimeError, match="shape mismatch"):
        train(_tiny_config(tiny_soccernet), log=lambda line: None)

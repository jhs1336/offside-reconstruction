"""Player/ball detection: class mapping, masks, source-pixel coordinates,
mask matching and the result schema. No network is loaded."""

from __future__ import annotations

from datetime import datetime, timezone

import numpy as np
import pytest
import supervision as sv

from backend.vision.detection import (
    BoundingBox,
    Detection,
    DetectorInfo,
    FrameDetections,
    ImageInfo,
    ModelInfo,
    attach_masks,
    class_map,
    decode_mask,
    encode_mask,
)
from backend.vision.detection.detector import _numbered, _to_detections
from backend.vision.detection.masks import iou, mask_box, match_greedy
from backend.vision.detection.overlay import draw, shown


def test_coco_labels_map_to_person_and_ball_only() -> None:
    mapping = class_map(["person", "car", "sports ball", "chair"])
    assert mapping == {"person": "person", "sports ball": "ball"}


def test_role_labels_keep_their_names() -> None:
    labels = ["player", "goalkeeper", "referee", "other_person", "ball"]
    assert class_map(labels) == {name: name for name in labels}


def test_rle_round_trip_and_coco_layout() -> None:
    mask = np.zeros((4, 3), bool)
    mask[1:3, 1] = True
    mask[0, 2] = True
    rle = encode_mask(mask)
    # Column-major: column 0 (4 zeros), column 1 (0, 1, 1, 0), column 2 (1, 0, 0, 0).
    assert rle.counts == [5, 2, 1, 1, 3]
    assert rle.size == (4, 3) and rle.area == 3
    assert np.array_equal(decode_mask(rle), mask)


def test_rle_starting_with_ones_and_edge_cases() -> None:
    full = np.ones((2, 2), bool)
    assert encode_mask(full).counts == [0, 4]
    assert np.array_equal(decode_mask(encode_mask(full)), full)
    empty = np.zeros((3, 5), bool)
    assert encode_mask(empty).counts == [15] and encode_mask(empty).area == 0
    rng = np.random.default_rng(1)
    noise = rng.random((37, 23)) > 0.6
    assert np.array_equal(decode_mask(encode_mask(noise)), noise)
    with pytest.raises(ValueError):
        encode_mask(np.zeros((2, 2, 2)))


def test_iou_and_greedy_matching() -> None:
    a = np.array([[0, 0, 10, 10], [20, 20, 30, 30]])
    b = np.array([[5, 0, 15, 10], [20, 20, 30, 30], [100, 100, 101, 101]])
    m = iou(a, b)
    assert m[0, 0] == pytest.approx(50 / 150)
    assert m[1, 1] == pytest.approx(1.0) and m[0, 2] == 0
    assert match_greedy(m, 0.3) == [(1, 1), (0, 0)]
    assert match_greedy(m, 0.5) == [(1, 1)]


def test_mask_box_is_in_pixel_edges() -> None:
    mask = np.zeros((10, 10), bool)
    mask[2:5, 3:7] = True
    assert mask_box(mask).as_list() == [3, 2, 7, 5]
    assert mask_box(np.zeros((3, 3), bool)) is None


def _sv(boxes, scores, names, masks=None) -> sv.Detections:
    return sv.Detections(xyxy=np.array(boxes, dtype=np.float32), confidence=np.array(scores, dtype=np.float32),
                         class_id=np.zeros(len(boxes), int), mask=masks,
                         data={"class_name": np.array(names)})


def test_model_output_keeps_source_pixels_and_drops_unknown_labels() -> None:
    found = _sv([[100.5, 200.25, 140.0, 300.0], [-5, 10, 20, 30], [10, 10, 20, 20], [700, 400, 900, 900]],
                [0.9, 0.8, 0.7, 0.6], ["person", "sports ball", "car", "person"])
    out = _to_detections(found, ["person", "sports ball", "car"], width=800, height=600, with_masks=False)
    assert [d.class_name for d in out] == ["person", "ball", "person"]
    # Unchanged inside the frame, clipped to it at the edges; never rescaled.
    assert out[0].box.as_list() == [100.5, 200.25, 140.0, 300.0]
    assert out[1].box.as_list() == [0.0, 10.0, 20.0, 30.0]
    assert out[2].box.as_list() == [700.0, 400.0, 800.0, 600.0]
    assert out[0].model_label == "person" and out[1].model_label == "sports ball"
    assert all(d.mask is None for d in out)


def test_same_model_masks_are_kept_at_frame_size() -> None:
    masks = np.zeros((1, 60, 80), bool)
    masks[0, 10:20, 30:35] = True
    out = _to_detections(_sv([[30, 10, 35, 20]], [0.5], ["person"], masks), ["person"], 80, 60, with_masks=True)
    assert out[0].mask is not None and out[0].mask.size == (60, 80) and out[0].mask_source == "same_model"
    assert np.array_equal(decode_mask(out[0].mask), masks[0])


def _det(cls, box, conf=0.9, mask=None) -> Detection:
    return Detection(id="", class_name=cls, confidence=conf, model_label=cls,
                     box=BoundingBox(x_min=box[0], y_min=box[1], x_max=box[2], y_max=box[3]), mask=mask)


def test_masks_attach_by_overlap_within_kind() -> None:
    m1 = encode_mask(np.eye(4, dtype=bool))
    m2 = encode_mask(np.ones((4, 4), bool))
    roles = [_det("goalkeeper", (0, 0, 10, 20)), _det("referee", (50, 0, 60, 20)), _det("ball", (0, 0, 2, 2))]
    segmented = [_det("person", (1, 0, 10, 20), mask=m1), _det("ball", (0, 0, 2, 2), mask=m2),
                 _det("person", (200, 0, 210, 20), mask=m2)]
    out = attach_masks(roles, segmented, 0.5)
    assert out[0].mask == m1 and out[0].mask_source == "matched_segmentation"
    assert out[0].mask_match_iou == pytest.approx(0.9)
    assert out[1].mask is None  # nothing overlaps it
    assert out[2].mask == m2  # the ball takes the ball's mask, not a person's
    assert out[0].class_name == "goalkeeper"  # the role is never changed


def _result(detections, thresholds=None) -> FrameDetections:
    info = DetectorInfo(
        name="rf-detr", package="rfdetr", package_version="x", device="cpu",
        models=[ModelInfo(role="detection", architecture="RFDETRMedium", weights="w.pth", trained_on="test",
                          input_size=(576, 576), labels=["person"])],
        keep_threshold=0.15, thresholds=thresholds, classes=["person", "ball"])
    return FrameDetections(created_at=datetime.now(timezone.utc),
                           image=ImageInfo(width=80, height=60, pixel_sha256="0" * 64),
                           detector=info, detections=detections, elapsed_s=0.1)


def test_detections_are_numbered_by_confidence_and_serialise() -> None:
    dets = _numbered([_det("person", (1, 1, 5, 9), 0.3), _det("ball", (2, 2, 3, 3), 0.8)])
    assert [(d.id, d.class_name) for d in dets] == [("det_000", "ball"), ("det_001", "person")]
    result = _result(dets)
    again = FrameDetections.model_validate_json(result.model_dump_json())
    assert again == result
    assert again.image.coordinate_frame == "source_pixels_top_left"
    assert [d.id for d in again.of_class("person")] == ["det_001"]


def test_thresholds_decide_what_is_shown_and_the_overlay_draws() -> None:
    result = _result(_numbered([_det("person", (10, 10, 20, 40), 0.3), _det("ball", (40, 40, 44, 44), 0.6)]),
                     thresholds={"person": 0.5, "ball": 0.2})
    assert [shown(result, d) for d in result.detections] == [True, False]
    image = np.zeros((60, 80, 3), np.uint8)
    drawn = draw(image, result)
    assert drawn.shape == image.shape and drawn.any()


def test_each_query_is_one_detection_with_every_class_score() -> None:
    from backend.vision.detection.detector import query_detections

    boxes = np.array([[10, 20, 30, 80], [100, 100, 104, 104], [0, 0, 5, 5], [-10, 50, 5, 90]], float)
    scores = np.array([[0.2, 0.7, 0.05], [0.01, 0.02, 0.6], [0.1, 0.1, 0.1], [0.9, 0.0, 0.0]])
    out = query_detections(boxes, scores, ["player", "goalkeeper", "ball"], 1920, 1080, keep_threshold=0.15)
    assert [d.class_name for d in out] == ["goalkeeper", "ball", "player"]
    assert out[0].class_scores == {"player": 0.2, "goalkeeper": 0.7, "ball": 0.05}
    assert out[2].box.as_list() == [0.0, 50.0, 5.0, 90.0]  # clipped to the frame, never rescaled


def test_role_limits_move_the_weakest_extras_to_their_next_class() -> None:
    from backend.vision.detection.detector import apply_role_limits

    def ref(score, player, x):
        return Detection(id="", class_name="referee", confidence=score, model_label="referee",
                         box=BoundingBox(x_min=x, y_min=0, x_max=x + 5, y_max=20),
                         class_scores={"referee": score, "player": player, "goalkeeper": 0.01, "ball": 0.3})

    dets = [ref(0.9, 0.1, 0), ref(0.5, 0.4, 10), ref(0.7, 0.2, 20), _det("ball", (0, 0, 1, 1), 0.9)]
    out = apply_role_limits(dets, {"referee": 2})
    assert [d.class_name for d in out] == ["referee", "player", "referee", "ball"]
    assert out[1].confidence == 0.5 and out[1].role_limited_from == "referee"
    assert out[0].role_limited_from is None
    # A person never becomes the ball, and detections without class scores stay as they are.
    assert apply_role_limits([_det("referee", (0, 0, 1, 1)), _det("referee", (2, 0, 3, 1))], {"referee": 1})[1].class_name == "referee"

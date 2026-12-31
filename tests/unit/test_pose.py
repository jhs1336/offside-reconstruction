"""2D pose landmarks: canonical mapping, cropping, decoding, association."""

from __future__ import annotations

import numpy as np
import pytest

from backend.vision.pose.association import Person, associate, overlaps
from backend.vision.pose.estimators import MODELS, PoseModel, SimccPoseModel, crop_geometry, onnx_providers
from backend.vision.pose.landmarks import (
    FORMAT_SIZE,
    INDEX,
    LANDMARKS,
    PAIRS,
    native_flip_index,
    to_landmarks,
)


def _points(fmt: str, n: int = 2) -> np.ndarray:
    rng = np.random.default_rng(0)
    pts = rng.uniform(0, 100, (n, FORMAT_SIZE[fmt], 3))
    pts[..., 2] = rng.uniform(0.2, 1.0, (n, FORMAT_SIZE[fmt]))
    return pts


def test_coco_derives_neck_and_pelvis_and_lacks_head_top_and_feet():
    pts = _points("coco17")
    out, sources = to_landmarks(pts, "coco17")
    assert out.shape == (2, len(LANDMARKS), 3)
    neck = INDEX["neck"]
    assert sources[neck] == "derived"
    np.testing.assert_allclose(out[:, neck, :2], (pts[:, 5, :2] + pts[:, 6, :2]) / 2)
    np.testing.assert_allclose(out[:, neck, 2], np.minimum(pts[:, 5, 2], pts[:, 6, 2]))
    assert sources[INDEX["pelvis"]] == "derived"
    for name in ("head_top", "left_heel", "right_big_toe"):
        assert sources[INDEX[name]] == "missing"
        assert np.isnan(out[:, INDEX[name], 0]).all() and (out[:, INDEX[name], 2] == 0).all()


def test_halpe_gives_every_landmark_itself():
    out, sources = to_landmarks(_points("halpe26"), "halpe26")
    assert set(sources) == {"model"}
    assert np.isfinite(out[..., 0]).all()


@pytest.mark.parametrize("fmt", ["wholebody133", "synthpose52"])
def test_foot_formats_give_feet_and_derive_neck(fmt):
    _, sources = to_landmarks(_points(fmt), fmt)
    for name in ("left_heel", "right_heel", "left_big_toe", "right_big_toe", "left_small_toe", "right_small_toe"):
        assert sources[INDEX[name]] == "model"
    assert sources[INDEX["neck"]] == "derived"
    assert sources[INDEX["head_top"]] == "missing"


def test_wrong_keypoint_count_is_refused():
    with pytest.raises(ValueError):
        to_landmarks(np.zeros((1, 17, 3)), "halpe26")


@pytest.mark.parametrize("fmt", ["coco17", "halpe26", "wholebody133"])
def test_flip_index_is_an_involution_that_swaps_sides(fmt):
    flip = native_flip_index(fmt)
    assert len(flip) == FORMAT_SIZE[fmt]
    assert all(flip[flip[i]] == i for i in range(len(flip)))
    assert flip[5] == 6 and flip[15] == 16  # shoulders, ankles


def test_pairs_are_left_right():
    assert ("left_heel", "right_heel") in PAIRS and all(a.startswith("left_") for a, _ in PAIRS)


class _CentreModel(PoseModel):
    """Puts every keypoint at the centre of the input crop."""

    def __init__(self, unbiased: bool) -> None:
        super().__init__(MODELS["rtmpose-l-halpe26"])
        self.unbiased = unbiased

    def load(self) -> None:
        pass

    def _run(self, crops: np.ndarray) -> np.ndarray:
        W, H = self.spec.input_size
        c = ((W - 1) / 2, (H - 1) / 2) if self.unbiased else (W / 2, H / 2)
        out = np.zeros((len(crops), self.keypoint_count, 3))
        out[..., 0], out[..., 1], out[..., 2] = c[0], c[1], 1.0
        return out


@pytest.mark.parametrize("unbiased", [True, False])
def test_crop_maps_back_to_the_box_centre(unbiased):
    image = np.zeros((200, 300, 3), np.uint8)
    boxes = np.array([[50.0, 20.0, 80.0, 120.0], [200.0, 100.0, 260.0, 130.0]])
    out = _CentreModel(unbiased).estimate(image, boxes)
    np.testing.assert_allclose(out[:, 0, 0], [65.0, 230.0], atol=1e-6)
    np.testing.assert_allclose(out[:, 0, 1], [70.0, 115.0], atol=1e-6)


def test_crop_geometry_keeps_the_input_aspect_and_pads():
    cx, cy, w, h = crop_geometry(np.array([0, 0, 30, 100]), (192, 256), 1.25)
    assert (cx, cy) == (15, 50)
    assert w / h == pytest.approx(192 / 256)
    assert h == pytest.approx(125)


class _FakeSession:
    def __init__(self, sx: np.ndarray, sy: np.ndarray) -> None:
        self.sx, self.sy = sx, sy

    def run(self, _names, _feeds):
        return [self.sx, self.sy]


_CPU, _DML, _CUDA = "CPUExecutionProvider", "DmlExecutionProvider", "CUDAExecutionProvider"


@pytest.mark.parametrize(("device", "available", "expected"), [
    (None, [_DML, _CPU], [_DML, _CPU]),  # the Windows package
    (None, ["TensorrtExecutionProvider", _CUDA, _CPU], [_CUDA, _CPU]),  # the NVIDIA one on Linux
    (None, [_CPU], [_CPU]),
    ("xpu", [_DML, _CPU], [_DML, _CPU]),
    ("cuda:0", [_CUDA, _CPU], [_CUDA, _CPU]),
    ("cuda", [_DML, _CPU], [_CPU]),  # the GPU asked for, or none
    ("cpu", [_CUDA, _DML, _CPU], [_CPU]),
])
def test_onnx_models_run_on_the_gpu_there_is(device, available, expected):
    assert onnx_providers(device, available) == expected


def test_simcc_decodes_argmax_at_half_pixels():
    model = SimccPoseModel(MODELS["rtmpose-l-halpe26"])
    W, H = model.spec.input_size
    sx = np.zeros((1, 26, 2 * W), np.float32)
    sy = np.zeros((1, 26, 2 * H), np.float32)
    sx[0, :, 101] = 0.9  # x = 50.5
    sy[0, :, 40] = 0.6  # y = 20
    model._session, model._input, model._mean, model._std, model._to_rgb = _FakeSession(sx, sy), "input", 0, 1, True
    out = model._run(np.zeros((1, H, W, 3), np.uint8))
    np.testing.assert_allclose(out[0, 0], [50.5, 20.0, 0.6])


def _upright(box, n=26):
    x0, y0, x1, y1 = box
    lm = np.zeros((n, 3))
    lm[:, 0] = (x0 + x1) / 2
    lm[:, 1] = np.linspace(y0 + 2, y1 - 2, n)
    lm[:, 2] = 0.9
    return lm


def test_association_clear_crowded_and_doubtful():
    a, b, far = np.array([0, 0, 20, 60.0]), np.array([10, 0, 30, 60.0]), np.array([100, 0, 120, 60.0])
    lm = np.stack([_upright(a), _upright(b), _upright(far)])
    links = associate(lm, [Person(a), Person(b), Person(far)], 0.5)
    assert [x.status for x in links] == ["crowded", "crowded", "clear"]
    # The first person's skeleton fitted to the third, far away.
    lm[0] = _upright(far)
    links = associate(lm, [Person(a), Person(b), Person(far)], 0.5)
    assert links[0].status == "doubtful" and links[0].on_others == 26 and links[0].on_person == 0


def test_association_uses_the_mask_and_span():
    box = np.array([0, 0, 20, 60.0])
    mask = np.zeros((80, 40), bool)
    mask[0:60, 5:15] = True
    lm = _upright(box)[None]
    assert associate(lm, [Person(box, mask)], 0.5)[0].reference == "mask"
    assert associate(lm, [Person(box, mask)], 0.5)[0].status == "clear"
    # Everything squeezed into the top tenth of the box.
    lm[0, :, 1] = np.linspace(1, 6, 26)
    assert associate(lm, [Person(box, mask)], 0.5)[0].status == "doubtful"
    # Unseen landmarks do not count; too few seen cannot be judged.
    lm[0, :, 2] = 0.1
    lm[0, :3, 2] = 0.9
    link = associate(lm, [Person(box, mask)], 0.5)[0]
    assert link.status == "sparse"
    lm[0, :, 2] = 0.1
    assert associate(lm, [Person(box, mask)], 0.5)[0].span == 0


def test_overlaps():
    np.testing.assert_allclose(overlaps(np.array([[0, 0, 10, 10], [5, 0, 15, 10], [50, 50, 60, 60]])), [0.5, 0.5, 0])

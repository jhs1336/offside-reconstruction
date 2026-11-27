"""The role detector's training data: targets in RF-DETR's format, and
augmentation that keeps boxes on what they mark. No network is loaded."""

from __future__ import annotations

import random
from pathlib import Path

import cv2
import numpy as np
import pytest
import torch

from backend.vision.detection.train import MEAN, STD, GsrTrainingSet, kit_identity, recolour_kits
from backend.vision.evaluation.soccernet_gsr import GsrBox, GsrFrame


def _frame(tmp_path: Path) -> GsrFrame:
    """A 192x108 frame, black except a white goalkeeper box and a red ball box."""
    image = np.zeros((108, 192, 3), np.uint8)
    image[20:80, 40:60] = 255
    image[90:96, 150:156] = (0, 0, 255)  # BGR red
    path = tmp_path / "000001.png"
    cv2.imwrite(str(path), image)
    boxes = (GsrBox("goalkeeper", 40, 20, 60, 80), GsrBox("ball", 150, 90, 156, 96))
    return GsrFrame("SNGS-000", 0, path, 192, 108, boxes)


def test_targets_are_normalised_centre_boxes_with_role_indices(tmp_path: Path) -> None:
    image, target = GsrTrainingSet([_frame(tmp_path)], (64, 128), augment=False)[0]
    assert image.shape == (3, 64, 128)
    assert target["labels"].tolist() == [1, 4]  # goalkeeper, ball in ROLE_LABELS order
    assert torch.allclose(target["boxes"][0], torch.tensor([50 / 192, 50 / 108, 20 / 192, 60 / 108]))
    assert target["size"].tolist() == [64, 128]
    # Normalised with ImageNet statistics: black pixels sit at -mean/std.
    assert image[0, 0, 0].item() == pytest.approx(-MEAN[0] / STD[0], abs=1e-5)


def test_augmented_boxes_still_cover_their_object(tmp_path: Path) -> None:
    dataset = GsrTrainingSet([_frame(tmp_path)], (108, 192), augment=True)
    random.seed(3)
    torch.manual_seed(3)
    for _ in range(20):
        image, target = dataset[0]
        assert target["boxes"].shape[1] == 4 and len(target["boxes"]) == len(target["labels"])
        assert ((target["boxes"] >= 0) & (target["boxes"] <= 1)).all()
        # Undo the normalisation and check the goalkeeper box is mostly white.
        pixels = image * torch.tensor(STD)[:, None, None] + torch.tensor(MEAN)[:, None, None]
        for (cx, cy, w, h), label in zip(target["boxes"].tolist(), target["labels"].tolist()):
            if label != 1 or w * h < 0.01:
                continue
            x0, x1 = int((cx - w / 2) * 192) + 1, int((cx + w / 2) * 192) - 1
            y0, y1 = int((cy - h / 2) * 108) + 1, int((cy + h / 2) * 108) - 1
            assert pixels[:, y0:y1, x0:x1].mean() > 0.6


def test_kit_recolouring_is_consistent_within_a_kit_and_leaves_grass_alone() -> None:
    image = np.zeros((120, 200, 3), np.uint8)
    image[:] = (40, 140, 50)  # grass, RGB
    boxes = np.array([[10, 10, 30, 70], [50, 10, 70, 70], [100, 10, 120, 70], [150, 50, 156, 56]], float)
    kits = [(220, 30, 30), (220, 30, 30), (240, 230, 40), (250, 250, 250)]
    for (x0, y0, x1, y1), colour in zip(boxes.astype(int), kits):
        image[y0:y1, x0:x1] = colour
    labelled = (GsrBox("player", *boxes[0], team="left"), GsrBox("player", *boxes[1], team="left"),
                GsrBox("referee", *boxes[2]), GsrBox("ball", *boxes[3]))
    identities = [kit_identity(b, k) for k, b in enumerate(labelled)]
    assert identities == ["player:left", "player:left", "referee", None]
    changed = 0
    for seed in range(8):
        out = recolour_kits(image, boxes, identities, random.Random(seed))
        a, b = out[30, 20], out[30, 60]
        assert np.array_equal(a, b)  # one kit, one new colour
        assert np.array_equal(out[100, 100], image[100, 100])  # grass
        assert np.array_equal(out[52, 152], image[52, 152])  # the ball
        changed += not np.array_equal(a, image[30, 20]) or not np.array_equal(out[30, 110], image[30, 110])
    assert changed >= 6


def test_training_set_recolours_without_breaking_targets(tmp_path: Path) -> None:
    dataset = GsrTrainingSet([_frame(tmp_path)], (108, 192), augment=True, recolour=1.0)
    random.seed(1)
    for _ in range(5):
        image, target = dataset[0]
        assert image.shape == (3, 108, 192) and len(target["boxes"]) == len(target["labels"])

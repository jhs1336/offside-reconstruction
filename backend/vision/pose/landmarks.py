"""The body landmarks every pose model is reported in, whatever it predicts.

Pose networks are trained on different keypoint sets: COCO's 17 (the face,
shoulders to ankles), Halpe's 26 (COCO's plus the top of the head, the
neck, the pelvis and three points on each foot), COCO-WholeBody's 133 (COCO's
plus six foot points, the face and the hands) and SynthPose's 52 (COCO's
plus anatomical markers). Each model's keypoints are mapped onto one
**canonical** set, Halpe's 26 by meaning, so that models can be compared and
the 3D reconstruction checked against any of them:

- a landmark the model predicts is copied (``source = "model"``);
- the neck and the pelvis, where the model has none, are the midpoints of
  the shoulders and of the hips (``source = "derived"``, confidence the
  lower of the two). The neck is then the base of the neck between the
  shoulders, which is what Halpe's neck marks too;
- a landmark the model cannot give (the top of the head from a COCO model,
  the feet from a COCO model) is missing (``source = "missing"``, NaN).

A few foot markers are close but not the same point: SynthPose's heel is the
back of the calcaneus (Halpe and COCO-WholeBody's heel is the bottom of it)
and its fifth metatarsal head stands in for the small toe, about 4 cm
behind the toe's tip (``APPROXIMATE``).
"""

from __future__ import annotations

from typing import Literal

import numpy as np

KeypointFormat = Literal["coco17", "halpe26", "wholebody133", "synthpose52"]
LandmarkSource = Literal["model", "derived", "missing"]

#: The canonical landmarks, in output order.
LANDMARKS: tuple[str, ...] = (
    "head_top", "nose", "left_eye", "right_eye", "left_ear", "right_ear", "neck",
    "left_shoulder", "right_shoulder", "left_elbow", "right_elbow", "left_wrist", "right_wrist",
    "pelvis", "left_hip", "right_hip", "left_knee", "right_knee", "left_ankle", "right_ankle",
    "left_heel", "right_heel", "left_big_toe", "right_big_toe", "left_small_toe", "right_small_toe",
)
INDEX = {name: i for i, name in enumerate(LANDMARKS)}
#: Each leg below the hip.
LEGS: tuple[tuple[int, ...], ...] = tuple(
    tuple(INDEX[f"{side}_{joint}"] for joint in ("knee", "ankle", "heel", "big_toe", "small_toe")) for side in ("left", "right"))

#: The groups the request names, for reporting.
GROUPS: dict[str, tuple[str, ...]] = {
    "head": ("head_top", "nose", "left_eye", "right_eye", "left_ear", "right_ear"),
    "neck": ("neck",),
    "shoulders": ("left_shoulder", "right_shoulder"),
    "elbows": ("left_elbow", "right_elbow"),
    "wrists": ("left_wrist", "right_wrist"),
    "hips": ("pelvis", "left_hip", "right_hip"),
    "knees": ("left_knee", "right_knee"),
    "ankles": ("left_ankle", "right_ankle"),
    "feet": ("left_heel", "right_heel", "left_big_toe", "right_big_toe", "left_small_toe", "right_small_toe"),
}

#: Lines drawn between landmarks (a stick figure).
BONES: tuple[tuple[str, str], ...] = (
    ("head_top", "nose"), ("nose", "neck"), ("left_eye", "nose"), ("right_eye", "nose"),
    ("left_ear", "left_eye"), ("right_ear", "right_eye"),
    ("neck", "left_shoulder"), ("neck", "right_shoulder"),
    ("left_shoulder", "left_elbow"), ("left_elbow", "left_wrist"),
    ("right_shoulder", "right_elbow"), ("right_elbow", "right_wrist"),
    ("neck", "pelvis"), ("pelvis", "left_hip"), ("pelvis", "right_hip"),
    ("left_hip", "left_knee"), ("left_knee", "left_ankle"),
    ("right_hip", "right_knee"), ("right_knee", "right_ankle"),
    ("left_ankle", "left_heel"), ("left_heel", "left_big_toe"), ("left_heel", "left_small_toe"),
    ("left_big_toe", "left_small_toe"),
    ("right_ankle", "right_heel"), ("right_heel", "right_big_toe"), ("right_heel", "right_small_toe"),
    ("right_big_toe", "right_small_toe"),
)

#: Left/right pairs, for flip testing and for swap checks.
PAIRS: tuple[tuple[str, str], ...] = tuple(
    (n, "right_" + n[5:]) for n in LANDMARKS if n.startswith("left_")
)

COCO17: tuple[str, ...] = (
    "nose", "left_eye", "right_eye", "left_ear", "right_ear", "left_shoulder", "right_shoulder",
    "left_elbow", "right_elbow", "left_wrist", "right_wrist", "left_hip", "right_hip",
    "left_knee", "right_knee", "left_ankle", "right_ankle",
)

#: Each format's keypoint index for the canonical landmarks it gives.
_SOURCES: dict[KeypointFormat, dict[str, int]] = {
    "coco17": {name: i for i, name in enumerate(COCO17)},
    "halpe26": {
        **{name: i for i, name in enumerate(COCO17)},
        "head_top": 17, "neck": 18, "pelvis": 19,
        "left_big_toe": 20, "right_big_toe": 21, "left_small_toe": 22, "right_small_toe": 23,
        "left_heel": 24, "right_heel": 25,
    },
    "wholebody133": {
        **{name: i for i, name in enumerate(COCO17)},
        "left_big_toe": 17, "left_small_toe": 18, "left_heel": 19,
        "right_big_toe": 20, "right_small_toe": 21, "right_heel": 22,
    },
    # SynthPose: COCO's 17 first, then markers (ground_positions.skeleton).
    "synthpose52": {
        **{name: i for i, name in enumerate(COCO17)},
        "left_heel": 46, "right_heel": 47, "left_big_toe": 45, "right_big_toe": 44,
        "left_small_toe": 41, "right_small_toe": 40,
    },
}
FORMAT_SIZE: dict[KeypointFormat, int] = {"coco17": 17, "halpe26": 26, "wholebody133": 133, "synthpose52": 52}

#: Landmarks a format gives as a nearby marker rather than the same point.
APPROXIMATE: dict[KeypointFormat, frozenset[str]] = {
    "synthpose52": frozenset({"left_heel", "right_heel", "left_small_toe", "right_small_toe"}),
}

_DERIVED = {"neck": ("left_shoulder", "right_shoulder"), "pelvis": ("left_hip", "right_hip")}


def native_flip_index(fmt: KeypointFormat, names: tuple[str, ...] | None = None) -> tuple[int, ...]:
    """For each of a format's keypoints, its mirror image's index. ``names``
    are the format's own keypoint names when its pairs are not all in the
    canonical set (SynthPose's markers). COCO-WholeBody's face and hands are
    not mirrored: only the body and feet are."""
    if names is not None:
        from ..ground_positions.skeleton import FLIP_INDEX, KEYPOINTS

        if names == KEYPOINTS:
            return FLIP_INDEX
    size = FORMAT_SIZE[fmt]
    flip = list(range(size))
    source = _SOURCES[fmt]
    for left, right in PAIRS:
        if left in source and right in source:
            flip[source[left]], flip[source[right]] = source[right], source[left]
    return tuple(flip)


def in_synthpose_layout(landmarks: np.ndarray) -> np.ndarray:
    """Canonical landmarks ``(N, 26, 3)`` in the places SynthPose's 52
    keypoints have them, the others left unseen (zeros): ground positions
    and their saved records use that layout whichever network made them,
    and ``to_landmarks(..., "synthpose52")`` gives the landmarks back."""
    landmarks = np.asarray(landmarks, np.float64)
    out = np.zeros((len(landmarks), FORMAT_SIZE["synthpose52"], 3))
    for name, i in _SOURCES["synthpose52"].items():
        point = landmarks[:, INDEX[name]]
        out[:, i] = np.where(np.isfinite(point).all(axis=1, keepdims=True), point, 0.0)
    return out


def to_landmarks(points: np.ndarray, fmt: KeypointFormat) -> tuple[np.ndarray, list[LandmarkSource]]:
    """A model's keypoints ``(N, K, 3)`` (``u, v, confidence``) as canonical
    landmarks ``(N, len(LANDMARKS), 3)``, with each landmark's source.
    Missing landmarks are NaN with confidence 0."""
    points = np.asarray(points, np.float64)
    if points.shape[1] != FORMAT_SIZE[fmt]:
        raise ValueError(f"{fmt} has {FORMAT_SIZE[fmt]} keypoints, got {points.shape[1]}.")
    n = len(points)
    out = np.full((n, len(LANDMARKS), 3), np.nan)
    out[:, :, 2] = 0.0
    sources: list[LandmarkSource] = ["missing"] * len(LANDMARKS)
    for name, k in _SOURCES[fmt].items():
        out[:, INDEX[name]] = points[:, k]
        sources[INDEX[name]] = "model"
    for name, (a, b) in _DERIVED.items():
        i, ia, ib = INDEX[name], INDEX[a], INDEX[b]
        if sources[i] == "missing" and sources[ia] == "model" and sources[ib] == "model":
            out[:, i, :2] = (out[:, ia, :2] + out[:, ib, :2]) / 2
            out[:, i, 2] = np.minimum(out[:, ia, 2], out[:, ib, 2])
            sources[i] = "derived"
    return out, sources

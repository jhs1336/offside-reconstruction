"""The keypoints of the MHR body model, and how they meet the project's
canonical 2D landmarks.

SAM 3D Body fits the Momentum Human Rig (MHR) and reports its first 70
keypoints (``MHR70``): COCO's 17, three points on each foot, 21 on each
hand, the olecranons, cubital fossae and acromions, and the neck. Most of
the canonical landmarks (``pose.landmarks``, Halpe-26 by meaning) have an
MHR70 keypoint of the same name. Two do not: the top of the head (MHR70
has none) and the pelvis (derived here, as in ``pose.landmarks``, as the
midpoint of the hips).

Names match by meaning; where the definitions differ (where an annotator
puts a hip, how far up the heel point sits) is not known yet. The
hand-labelled players will show it as a constant offset per landmark, as
3DSP did for its shoulders and hips (docs/experiments/pose-2d.md).
"""

from __future__ import annotations

import numpy as np

from backend.vision.pose.landmarks import INDEX, LANDMARKS

#: MHR70 keypoints in output order (``third_party/sam_3d_body/metadata/mhr70.py``).
MHR70: tuple[str, ...] = (
    "nose", "left_eye", "right_eye", "left_ear", "right_ear", "left_shoulder", "right_shoulder",
    "left_elbow", "right_elbow", "left_hip", "right_hip", "left_knee", "right_knee", "left_ankle",
    "right_ankle", "left_big_toe", "left_small_toe", "left_heel", "right_big_toe", "right_small_toe",
    "right_heel",
    *(f"right_{finger}_{part}" for finger in ("thumb", "index", "middle", "ring", "pinky")
      for part in ("tip", "first_joint", "second_joint", "third_joint")),
    "right_wrist",
    *(f"left_{finger}_{part}" for finger in ("thumb", "index", "middle", "ring", "pinky")
      for part in ("tip", "first_joint", "second_joint", "third_joint")),
    "left_wrist", "left_olecranon", "right_olecranon", "left_cubital_fossa", "right_cubital_fossa",
    "left_acromion", "right_acromion", "neck",
)
MHR_INDEX = {name: i for i, name in enumerate(MHR70)}
assert len(MHR70) == 70 and MHR_INDEX["right_wrist"] == 41 and MHR_INDEX["left_wrist"] == 62

#: Each canonical landmark's MHR70 keypoint, where there is one (the
#: names are the same; MHR70's toes are the tips of the toes).
CANONICAL_TO_MHR: dict[str, int] = {name: MHR_INDEX[name] for name in LANDMARKS if name in MHR_INDEX}
assert set(LANDMARKS) - set(CANONICAL_TO_MHR) == {"head_top", "pelvis"}

#: The keypoints the upstream model prompts with first (its ``KEY_BODY``:
#: shoulders, elbows, hips, knees, ankles, wrists), and the feet, which
#: put the body on the ground.
KEY_BODY: tuple[str, ...] = (
    "left_shoulder", "right_shoulder", "left_elbow", "right_elbow", "left_hip", "right_hip",
    "left_knee", "right_knee", "left_ankle", "right_ankle", "left_wrist", "right_wrist",
)
FEET: tuple[str, ...] = (
    "left_heel", "right_heel", "left_big_toe", "right_big_toe", "left_small_toe", "right_small_toe",
)
#: The keypoints of the feet, ankles included: their horizontal centre is
#: where the person stands, as ground positions define it (midway between
#: the feet).
SUPPORT: tuple[int, ...] = tuple(MHR_INDEX[n] for n in ("left_ankle", "right_ankle", *FEET))


def to_canonical(mhr: np.ndarray) -> np.ndarray:
    """MHR70 points ``(70, D)`` as canonical landmarks ``(26, D)``: NaN for
    the top of the head, the pelvis midway between the hips."""
    mhr = np.asarray(mhr, np.float64)
    out = np.full((len(LANDMARKS), mhr.shape[1]), np.nan)
    for name, k in CANONICAL_TO_MHR.items():
        out[INDEX[name]] = mhr[k]
    out[INDEX["pelvis"]] = (mhr[MHR_INDEX["left_hip"]] + mhr[MHR_INDEX["right_hip"]]) / 2
    return out

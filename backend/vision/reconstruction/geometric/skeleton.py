"""The skeleton approach B fits: the 26 canonical landmarks as 3D joints,
the bones that join them, their approximate proportions, and a standing
template pose.

**Joints.** Every canonical landmark (``pose.landmarks``) is a free 3D
point, so the fitted skeleton projects straight onto the 2D landmarks it
is compared with. The neck and the pelvis are free too, held near the
middle of the shoulders and of the hips (``MIDPOINTS``): Halpe's neck is a
model output, not exactly that midpoint.

**Proportions.** One template (``TEMPLATE``), a person of stature 1
standing upright, facing ``+z`` with their left towards ``+x``, gives
every bone's length as a share of the stature. The numbers follow the
usual anthropometric segment proportions (Drillis and Contini, as tabled
by Winter: shoulder height 0.818 H, hip 0.530 H, knee 0.285 H, ankle
0.039 H, foot 0.152 H, upper arm 0.186 H, forearm 0.146 H), placed where
2D annotators put the keypoints (the COCO hip is wider than the hip
joint). They are starting points: not measured on our keypoint
definitions, which the hand-labelled players and the fitted bone lengths
will show.

**Length groups.** Left and right bones share one length (``group``): a
person is taken to be symmetric. Each group's length is the stature
times the template's share times ``exp(delta)``, with ``delta`` a free
per-person value with a prior of ``log_sigma``.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from backend.vision.pose.landmarks import INDEX, LANDMARKS

J = len(LANDMARKS)

#: Template joint positions, stature 1: ``x`` to the person's left, ``y``
#: up from the soles, ``z`` forward. Left and right mirror each other.
_HALF: dict[str, tuple[float, float, float]] = {
    # name (left side; right is x mirrored): position
    "eye": (0.030, 0.940, 0.045),
    "ear": (0.0425, 0.930, -0.010),
    "shoulder": (0.115, 0.815, 0.000),
    "elbow": (0.130, 0.630, -0.010),
    "wrist": (0.130, 0.485, 0.020),
    "hip": (0.085, 0.530, 0.000),
    "knee": (0.090, 0.285, 0.010),
    "ankle": (0.090, 0.039, -0.010),
    "heel": (0.090, 0.005, -0.045),
    "big_toe": (0.075, 0.005, 0.105),
    "small_toe": (0.115, 0.005, 0.075),
}
_CENTRE: dict[str, tuple[float, float, float]] = {
    "head_top": (0.0, 1.000, -0.010),
    "nose": (0.0, 0.925, 0.060),
    "neck": (0.0, 0.820, 0.000),
    "pelvis": (0.0, 0.530, 0.000),
}


def _template() -> np.ndarray:
    out = np.zeros((J, 3))
    for name, p in _CENTRE.items():
        out[INDEX[name]] = p
    for part, (x, y, z) in _HALF.items():
        out[INDEX[f"left_{part}"]] = (x, y, z)
        out[INDEX[f"right_{part}"]] = (-x, y, z)
    return out


TEMPLATE = _template()
TEMPLATE.setflags(write=False)


@dataclass(frozen=True)
class Bone:
    parent: str
    child: str
    #: Length group (left and right share one).
    group: str

    @property
    def ij(self) -> tuple[int, int]:
        return INDEX[self.parent], INDEX[self.child]

    @property
    def ratio(self) -> float:
        """Length as a share of the stature, from the template."""
        i, j = self.ij
        return float(np.linalg.norm(TEMPLATE[j] - TEMPLATE[i]))


def _sides(parent: str, child: str, group: str) -> list[Bone]:
    def name(n: str, side: str) -> str:
        return n if n in _CENTRE else f"{side}_{n}"

    return [Bone(name(parent, s), name(child, s), group) for s in ("left", "right")]


#: The tree, root (pelvis) outwards; each bone's child appears once. Used
#: to build the first skeleton and for the depth flips.
TREE: tuple[Bone, ...] = (
    Bone("pelvis", "neck", "torso"),
    *_sides("pelvis", "hip", "hip_half"),
    *_sides("neck", "shoulder", "shoulder_half"),
    Bone("neck", "nose", "neck_nose"),
    Bone("neck", "head_top", "neck_top"),
    *_sides("nose", "eye", "nose_eye"),
    *_sides("eye", "ear", "eye_ear"),
    *_sides("shoulder", "elbow", "upper_arm"),
    *_sides("elbow", "wrist", "forearm"),
    *_sides("hip", "knee", "thigh"),
    *_sides("knee", "ankle", "shank"),
    *_sides("ankle", "heel", "ankle_heel"),
    *_sides("ankle", "big_toe", "ankle_toe"),
    *_sides("ankle", "small_toe", "ankle_small_toe"),
)
assert sorted(b.child for b in TREE) == sorted(n for n in LANDMARKS if n != "pelvis")

#: Extra lengths that make the head and the feet rigid.
BRACES: tuple[Bone, ...] = (
    Bone("left_ear", "right_ear", "ears"),
    Bone("nose", "head_top", "nose_top"),
    *_sides("heel", "big_toe", "foot"),
    *_sides("big_toe", "small_toe", "toes"),
)
BONES: tuple[Bone, ...] = TREE + BRACES
GROUPS: tuple[str, ...] = tuple(dict.fromkeys(b.group for b in BONES))
GROUP_INDEX = {g: i for i, g in enumerate(GROUPS)}

#: Prior spread of each group's length about the template's share (log
#: scale: 0.08 is about 8%). Long bones vary least between adults; the
#: keypoint definitions of the head and feet are the loosest.
LOG_SIGMA: dict[str, float] = {
    "torso": 0.08, "hip_half": 0.15, "shoulder_half": 0.12, "neck_nose": 0.2, "neck_top": 0.15,
    "nose_eye": 0.3, "eye_ear": 0.3, "upper_arm": 0.08, "forearm": 0.08, "thigh": 0.08, "shank": 0.08,
    "ankle_heel": 0.25, "ankle_toe": 0.15, "ankle_small_toe": 0.2, "ears": 0.2, "nose_top": 0.2,
    "foot": 0.12, "toes": 0.35,
}
assert set(LOG_SIGMA) == set(GROUPS)

#: ``(joint, a, b, other end, sigma across, sigma along)``: the joint is
#: held on the line through the middle of ``a`` and ``b`` along the trunk
#: (towards ``other end``), within ``sigma across``; its offset along the
#: trunk only within ``sigma along``. Halpe's neck is at the base of the
#: neck, above the shoulders' middle: holding it at that middle in 3D
#: pushed it along its ray towards the camera and tipped every trunk
#: towards the camera (about 10 degrees, every player of a real incident).
MIDPOINTS: tuple[tuple[str, str, str, str, float, float], ...] = (
    ("neck", "left_shoulder", "right_shoulder", "pelvis", 0.03, 0.08),
    ("pelvis", "left_hip", "right_hip", "neck", 0.02, 0.06),
)

#: Prior stature (m, mean and spread) by detection class: top-flight
#: outfield players average about 1.81 m with a spread of about 6.5 cm.
STATURE_PRIOR: dict[str, tuple[float, float]] = {
    "player": (1.81, 0.065), "goalkeeper": (1.88, 0.06), "referee": (1.79, 0.07),
}
DEFAULT_STATURE = (1.80, 0.075)

#: Typical largest acceleration (m/s^2) of each joint: the spread of the
#: temporal term. The trunk moves with the body's centre; hands and feet
#: swing. A kick's foot can far exceed this, which is why the term is
#: robust (it grows linearly, not quadratically, beyond about twice it).
ACCELERATION: dict[str, float] = {
    "head_top": 40, "nose": 40, "left_eye": 40, "right_eye": 40, "left_ear": 40, "right_ear": 40,
    "neck": 25, "left_shoulder": 30, "right_shoulder": 30, "left_elbow": 60, "right_elbow": 60,
    "left_wrist": 90, "right_wrist": 90, "pelvis": 20, "left_hip": 25, "right_hip": 25,
    "left_knee": 60, "right_knee": 60, "left_ankle": 100, "right_ankle": 100,
    "left_heel": 100, "right_heel": 100, "left_big_toe": 110, "right_big_toe": 110,
    "left_small_toe": 110, "right_small_toe": 110,
}
assert set(ACCELERATION) == set(LANDMARKS)

FOOT_POINTS: dict[str, tuple[int, ...]] = {
    side: tuple(INDEX[f"{side}_{p}"] for p in ("heel", "big_toe", "small_toe")) for side in ("left", "right")
}
#: The feet with their ankles: their horizontal centre is where the person
#: stands, as ground positions define it (midway between the feet).
SUPPORT: tuple[int, ...] = tuple(INDEX[f"{s}_{p}"] for s in ("left", "right")
                                 for p in ("ankle", "heel", "big_toe", "small_toe"))
#: Lowest heights (m) above the pitch: an ankle sits above its sole, and
#: only the feet (and a knee or a hand, in a fall) reach the ground. A
#: single foot point may dip 3 cm below: its 2D landmark's noise moves it
#: up and down, and a hard floor on each point would lift the whole body
#: (and, along the camera's rays, bring it nearer). Each foot's sole as a
#: whole (the mean of its points) is held at or above the pitch instead.
MIN_HEIGHT: dict[str, float] = {
    **{f"{s}_{p}": -0.03 for s in ("left", "right") for p in ("heel", "big_toe", "small_toe")},
    "left_ankle": 0.04, "right_ankle": 0.04,
}
#: Every other joint's lowest height.
MIN_HEIGHT_OTHER = 0.03

#: Left/right pairs (canonical indices), for label swaps.
PAIRS: tuple[tuple[int, int], ...] = tuple(
    (INDEX[n], INDEX["right_" + n[5:]]) for n in LANDMARKS if n.startswith("left_"))
LEG_PAIRS: tuple[tuple[int, int], ...] = tuple(
    (INDEX[f"left_{p}"], INDEX[f"right_{p}"])
    for p in ("hip", "knee", "ankle", "heel", "big_toe", "small_toe"))


def descendants(child: str) -> list[int]:
    """The joint and every joint below it in ``TREE``."""
    out = [INDEX[child]]
    frontier = [child]
    while frontier:
        n = frontier.pop()
        for b in TREE:
            if b.parent == n:
                out.append(INDEX[b.child])
                frontier.append(b.child)
    return out


def body_frame(joints: np.ndarray) -> np.ndarray:
    """The body's axes from its torso, ``(..., 3, 3)`` with columns
    ``left, up, forward`` (unit): up from the pelvis to the neck, left from
    the right hip to the left hip made square to it, forward their cross
    product. ``joints`` is ``(..., J, 3)``."""
    up = joints[..., INDEX["neck"], :] - joints[..., INDEX["pelvis"], :]
    up = up / np.maximum(np.linalg.norm(up, axis=-1, keepdims=True), 1e-9)
    left = joints[..., INDEX["left_hip"], :] - joints[..., INDEX["right_hip"], :]
    left = left - (left * up).sum(-1, keepdims=True) * up
    left = left / np.maximum(np.linalg.norm(left, axis=-1, keepdims=True), 1e-9)
    forward = np.cross(left, up)
    return np.stack([left, up, forward], axis=-1)


def template_at(stature: float, origin: np.ndarray, axes: np.ndarray) -> np.ndarray:
    """The template of a stature, its soles' centre at ``origin`` (world),
    turned to ``axes`` (columns left, up, forward)."""
    return origin + stature * TEMPLATE @ np.asarray(axes).T

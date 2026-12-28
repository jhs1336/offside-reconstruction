"""The body keypoints the pose network gives, and which of them are feet.

The network is SynthPose (``pose``): ViTPose-B fine-tuned on synthetic
people to give the 17 COCO keypoints and 35 anatomical markers, among them
both malleoli, the heel, the fifth metatarsal head and two toes of each
foot. COCO keypoints alone stop at the ankle, which is 7 to 9 cm above the
sole and over the back of the foot; the foot markers say where the foot
itself is.

Each foot point has a nominal height above the pitch when the foot is flat
on it (:data:`FLAT_HEIGHT_M`). A foot point seen at pixel ``p`` is then on
the ray through ``p`` at that height, and the ground under it is that
point dropped to the pitch: the camera's height (and the camera itself)
turns a few centimetres of height into the right horizontal shift, which
is larger the flatter the camera looks.
"""

from __future__ import annotations

from typing import Literal

Side = Literal["left", "right"]

#: SynthPose's keypoints in output order (its ``config.id2label``).
KEYPOINTS: tuple[str, ...] = (
    "Nose", "L_Eye", "R_Eye", "L_Ear", "R_Ear", "L_Shoulder", "R_Shoulder", "L_Elbow", "R_Elbow", "L_Wrist",
    "R_Wrist", "L_Hip", "R_Hip", "L_Knee", "R_Knee", "L_Ankle", "R_Ankle", "sternum", "rshoulder", "lshoulder",
    "r_lelbow", "l_lelbow", "r_melbow", "l_melbow", "r_lwrist", "l_lwrist", "r_mwrist", "l_mwrist", "r_ASIS",
    "l_ASIS", "r_PSIS", "l_PSIS", "r_knee", "l_knee", "r_mknee", "l_mknee", "r_ankle", "l_ankle", "r_mankle",
    "l_mankle", "r_5meta", "l_5meta", "r_toe", "l_toe", "r_big_toe", "l_big_toe", "l_calc", "r_calc", "C7", "L2",
    "T11", "T6",
)
INDEX = {name: i for i, name in enumerate(KEYPOINTS)}

#: Each foot's points: the COCO ankle, the lateral and medial malleoli,
#: then the sole points (heel, fifth metatarsal head, toes).
FOOT_POINTS: dict[Side, tuple[str, ...]] = {
    "left": ("L_Ankle", "l_ankle", "l_mankle", "l_calc", "l_5meta", "l_toe", "l_big_toe"),
    "right": ("R_Ankle", "r_ankle", "r_mankle", "r_calc", "r_5meta", "r_toe", "r_big_toe"),
}
#: Both feet: when one of someone behind another is the other's, the one left says
#: too little of where they stand.
BOTH_FEET: tuple[tuple[int, ...], ...] = (tuple(INDEX[n] for names in FOOT_POINTS.values() for n in names),)
ANKLE_POINTS = frozenset({"L_Ankle", "R_Ankle", "l_ankle", "r_ankle", "l_mankle", "r_mankle"})

#: Height of each foot point above the pitch with the foot flat on it, in
#: a football boot (m): the malleoli are 7 to 9 cm up (the medial one a
#: little higher), the heel marker sits on the back of the heel and the
#: forefoot markers on the side of the foot and the toe box, a few cm up.
#: Assumed, not measured; a 1 cm error moves the ground point by about
#: 1 cm times the camera's distance over its height (2-3 cm for a main
#: camera).
FLAT_HEIGHT_M: dict[str, float] = {
    "L_Ankle": 0.08, "R_Ankle": 0.08, "l_ankle": 0.08, "r_ankle": 0.08, "l_mankle": 0.09, "r_mankle": 0.09,
    "l_calc": 0.04, "r_calc": 0.04, "l_5meta": 0.03, "r_5meta": 0.03, "l_toe": 0.03, "r_toe": 0.03,
    "l_big_toe": 0.03, "r_big_toe": 0.03,
}

#: Points used when the feet are hidden: the hips' midpoint stands above
#: the feet's midpoint in an upright player.
HIP_POINTS = ("L_Hip", "R_Hip")
KNEE_POINTS = ("L_Knee", "R_Knee")


def _mirror(name: str) -> str:
    for a, b in (("L_", "R_"), ("l_", "r_"), ("lshoulder", "rshoulder")):
        if name.startswith(a):
            return b + name[len(a):]
        if name.startswith(b):
            return a + name[len(b):]
    return name


#: For each keypoint, its mirror image (left <-> right), for flip testing.
FLIP_INDEX: tuple[int, ...] = tuple(INDEX[_mirror(n)] for n in KEYPOINTS)

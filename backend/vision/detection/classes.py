"""The project's detection classes, and how each model's labels map onto them.

People on a football pitch are split by role:

- ``player``: an outfield player;
- ``goalkeeper``;
- ``referee``: the referee and the assistant referees;
- ``other_person``: anyone else the model recognises as not playing or
  officiating (staff, ball crew, spectators);
- ``person``: a person whose role the model cannot tell. A detector that
  knows only "person", such as one trained on COCO, gives this class; it is
  never guessed into one of the roles above.

``ball`` is the ball. Ball-specific handling (tracking, height) is separate;
here it is only one more detected object.
"""

from __future__ import annotations

from typing import Literal, get_args

DetectionClass = Literal["player", "goalkeeper", "referee", "other_person", "person", "ball"]

DETECTION_CLASSES: tuple[DetectionClass, ...] = get_args(DetectionClass)
#: Classes that are people (everything except the ball).
PERSON_CLASSES: frozenset[DetectionClass] = frozenset(c for c in DETECTION_CLASSES if c != "ball")
#: Classes that carry a role; ``person`` does not.
ROLE_CLASSES: frozenset[DetectionClass] = frozenset({"player", "goalkeeper", "referee", "other_person"})

#: COCO-pretrained models: only these two labels are kept; every other COCO
#: object (cars, chairs, ...) is dropped.
COCO_LABELS: dict[str, DetectionClass] = {"person": "person", "sports ball": "ball"}

#: Labels of a model fine-tuned for this project, in training order.
ROLE_LABELS: tuple[DetectionClass, ...] = ("player", "goalkeeper", "referee", "other_person", "ball")


def class_map(label_names: tuple[str, ...] | list[str]) -> dict[str, DetectionClass]:
    """Map a model's label names onto project classes.

    A label that already names a project class keeps it; the COCO names
    ``person`` and ``sports ball`` become ``person`` and ``ball``. Labels
    that map to nothing are dropped by the detector.
    """
    out: dict[str, DetectionClass] = {}
    for name in label_names:
        if name in DETECTION_CLASSES:
            out[name] = name  # type: ignore[assignment]
        elif name in COCO_LABELS:
            out[name] = COCO_LABELS[name]
    return out

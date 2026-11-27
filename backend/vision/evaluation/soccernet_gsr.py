"""SoccerNet Game State Reconstruction (GSR) frames and their person/ball boxes.

Expected layout (the unzipped ``SN-GSR-2025`` splits)::

    <root>/<split>/SNGS-XXX/Labels-GameState.json
    <root>/<split>/SNGS-XXX/img1/000001.jpg ...

Each clip is 30 s of broadcast video at 25 fps, 1920x1080. Every frame is
labelled with a box (``bbox_image``, pixels, top-left ``x, y`` and ``w, h``)
for each player, goalkeeper, referee (including assistants), other person
on or by the pitch, and the ball. Players and goalkeepers also have a team
(``left`` or ``right``), and most boxes the pitch position of their bottom
centre (``bbox_pitch``: metres from the centre spot, ``x`` along the length,
``y`` across). The clips of a split come from only three matches
(``info.game_id``). Spectators, staff off the field of play
and people in replays' picture-in-picture are not labelled, so a detection
of them counts as a false positive: those people are not relevant here.

The official splits are used as they are: ``train`` for training,
``valid`` for choosing models and thresholds, ``test`` held out. The
dataset is GPL-3.0 licensed; it stays local under ``data/``.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

from ..detection.classes import DetectionClass

REPO_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_GSR = REPO_ROOT / "data" / "samples" / "soccernet-gsr"
SPLITS = ("train", "valid", "test")

#: GSR role names to project classes.
ROLE_TO_CLASS: dict[str, DetectionClass] = {
    "player": "player",
    "goalkeeper": "goalkeeper",
    "referee": "referee",
    "other": "other_person",
    "ball": "ball",
}
#: GSR category IDs, for annotations without a role attribute.
CATEGORY_TO_CLASS: dict[int, DetectionClass] = {1: "player", 2: "goalkeeper", 3: "referee", 4: "ball", 7: "other_person"}


@dataclass(frozen=True)
class GsrBox:
    class_name: DetectionClass
    x_min: float
    y_min: float
    x_max: float
    y_max: float
    track_id: int | None = None
    #: ``left`` or ``right`` for players and goalkeepers.
    team: str | None = None
    #: The box's bottom centre on the pitch (metres from the centre spot).
    pitch: tuple[float, float] | None = None

    def as_list(self) -> list[float]:
        return [self.x_min, self.y_min, self.x_max, self.y_max]


@dataclass(frozen=True)
class GsrFrame:
    sequence: str
    index: int
    path: Path
    width: int
    height: int
    boxes: tuple[GsrBox, ...]

    @property
    def key(self) -> str:
        return f"{self.sequence}/{self.path.name}"


def _class_of(annotation: dict) -> DetectionClass | None:
    role = (annotation.get("attributes") or {}).get("role")
    if role in ROLE_TO_CLASS:
        return ROLE_TO_CLASS[role]
    return CATEGORY_TO_CLASS.get(annotation.get("category_id"))


def read_sequence(folder: Path) -> list[GsrFrame]:
    """Every labelled frame of one clip, in order."""
    labels = json.loads((folder / "Labels-GameState.json").read_text(encoding="utf-8"))
    im_dir = labels.get("info", {}).get("im_dir", "img1")
    boxes: dict[str, list[GsrBox]] = {}
    for a in labels["annotations"]:
        if a.get("supercategory") != "object" or "bbox_image" not in a:
            continue
        cls = _class_of(a)
        if cls is None:
            continue
        b = a["bbox_image"]
        if b["w"] <= 0 or b["h"] <= 0:
            continue
        on_pitch = a.get("bbox_pitch") or {}
        x, y = on_pitch.get("x_bottom_middle"), on_pitch.get("y_bottom_middle")
        boxes.setdefault(str(a["image_id"]), []).append(
            GsrBox(cls, float(b["x"]), float(b["y"]), float(b["x"] + b["w"]), float(b["y"] + b["h"]),
                   a.get("track_id"), (a.get("attributes") or {}).get("team"),
                   (float(x), float(y)) if x is not None and y is not None else None))
    frames = []
    for i, image in enumerate(labels["images"]):
        if not image.get("is_labeled", True) or not image.get("has_labeled_person", True):
            continue
        frames.append(GsrFrame(sequence=folder.name, index=i, path=folder / im_dir / image["file_name"],
                               width=int(image["width"]), height=int(image["height"]),
                               boxes=tuple(boxes.get(str(image["image_id"]), ()))))
    return frames


class GsrSplit:
    def __init__(self, root: Path = DEFAULT_GSR, split: str = "valid") -> None:
        if split not in SPLITS:
            raise ValueError(f"Unknown split {split!r}; expected one of {SPLITS}.")
        self.folder = root / split
        if not self.folder.is_dir():
            raise FileNotFoundError(f"No GSR split at {self.folder}; download and unzip SN-GSR-2025 there.")
        self.split = split

    def sequences(self) -> list[Path]:
        return sorted(p for p in self.folder.iterdir() if (p / "Labels-GameState.json").is_file())

    def frames(self, step: int = 25, offset: int = 0, sequences: int | None = None) -> list[GsrFrame]:
        """Every ``step``-th labelled frame of each clip, starting at
        ``offset``; a step of 25 is one frame a second."""
        out: list[GsrFrame] = []
        for folder in self.sequences()[:sequences]:
            out.extend(read_sequence(folder)[offset::step])
        return out

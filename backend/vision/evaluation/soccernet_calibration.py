"""Loader for SoccerNet Camera Calibration frames and their line annotations.

Each ``NNNNN.jpg`` has a ``NNNNN.json`` mapping a class name (``"Side line
top"``, ``"Circle central"``, ``"Goal left crossbar"``, ...) to a polyline of
points normalised to ``[0, 1]`` by the image size. Straight lines usually
have two points; arcs have a handful, so the annotated arcs are coarse.
Polylines run straight through players that hide the line.

``match_info.json`` in the same folder names the match of each frame. Splits
are made per match, so frames from one match never land in both the tuning
and the held-out set.
"""

from __future__ import annotations

import hashlib
import json
import random
from collections.abc import Iterator
from dataclasses import dataclass
from functools import cached_property
from pathlib import Path
from typing import Literal

import cv2
import numpy as np
from PIL import Image

Split = Literal["dev", "test"]

#: Share of matches held out for final testing.
TEST_FRACTION = 0.2

#: Goal posts and crossbars are white and often detected, but they are not
#: painted on the ground. Metrics treat them as neither right nor wrong.
GOAL_PREFIX = "Goal"
CIRCLE_PREFIX = "Circle"


def is_goal_class(name: str) -> bool:
    return name.strip().startswith(GOAL_PREFIX)


def is_circle_class(name: str) -> bool:
    return name.strip().startswith(CIRCLE_PREFIX)


@dataclass(frozen=True)
class AnnotatedFrame:
    image_path: Path
    match: str
    width: int
    height: int
    #: Class name -> ``(n, 2)`` polyline in image pixels.
    polylines: dict[str, np.ndarray]

    @property
    def markings(self) -> dict[str, np.ndarray]:
        """Painted ground markings: everything except goal frames."""
        return {k: v for k, v in self.polylines.items() if not is_goal_class(k)}

    @property
    def goals(self) -> dict[str, np.ndarray]:
        return {k: v for k, v in self.polylines.items() if is_goal_class(k)}

    def read_image(self) -> np.ndarray:
        image = cv2.imread(str(self.image_path), cv2.IMREAD_COLOR)
        if image is None:
            raise OSError(f"Could not read {self.image_path}")
        return image


def split_of(match: str) -> Split:
    """Deterministic per-match split, stable across machines and runs."""
    digest = hashlib.sha1(match.encode("utf-8")).digest()
    return "test" if digest[0] / 256 < TEST_FRACTION else "dev"


class SoccerNetCalibrationSet:
    """One folder of SoccerNet calibration frames (e.g. ``.../train``)."""

    def __init__(self, folder: Path) -> None:
        self.folder = Path(folder)
        if not (self.folder / "match_info.json").is_file():
            raise FileNotFoundError(f"No match_info.json in {self.folder}")

    @cached_property
    def _match_info(self) -> dict[str, dict]:
        return json.loads((self.folder / "match_info.json").read_text(encoding="utf-8"))

    def match_of(self, image_name: str) -> str:
        info = self._match_info[image_name]
        return f"{info['league']}/{info['season']}/{info['match'].strip()}"

    def names(self, split: Split | None = None) -> list[str]:
        out = sorted(self._match_info)
        if split is not None:
            out = [n for n in out if split_of(self.match_of(n)) == split]
        return out

    def load(self, image_name: str) -> AnnotatedFrame:
        image_path = self.folder / image_name
        raw = json.loads(image_path.with_suffix(".json").read_text(encoding="utf-8"))
        with Image.open(image_path) as header:  # reads the size, not the pixels
            width, height = header.size
        polylines = {
            name.strip(): np.array([(p["x"] * width, p["y"] * height) for p in points], dtype=np.float64)
            for name, points in raw.items()
            if points
        }
        return AnnotatedFrame(image_path, self.match_of(image_name), width, height, polylines)

    def sample(self, split: Split, per_match: int, seed: int = 0) -> list[str]:
        """Up to ``per_match`` frames from every match in ``split``."""
        by_match: dict[str, list[str]] = {}
        for name in self.names(split):
            by_match.setdefault(self.match_of(name), []).append(name)
        rng = random.Random(seed)
        out = []
        for match in sorted(by_match):
            frames = by_match[match]
            out += rng.sample(frames, min(per_match, len(frames)))
        return sorted(out)

    def frames(self, names: list[str]) -> Iterator[AnnotatedFrame]:
        for name in names:
            yield self.load(name)

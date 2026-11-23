"""The goals in 3D: the template's structures that stand above the ground.

The Laws of the Game fix the goal: 7.32 m between the posts' inner edges,
2.44 m from the ground to the crossbar's lower edge, and posts and crossbar
of the same width as the goal line, at most 12 cm. The posts stand on the
goal line with their back edges level with its back edge, so in the
template, whose lines are centrelines, a post's centreline rises from the
goal line ``x`` at ``z = width / 2 -+ (7.32 / 2 + 0.06)``.

Two kinds of geometry come from that:

- **Segments**, in world metres (see ``camera`` for the axes), for the
  semantic network's goal-frame classes: each post's and crossbar's
  centreline. The camera fit measures how far the network's lines lie from
  their images.
- **Landmarks** a user can click: the inside top corners of each goal
  mouth, where a post's inner edge meets the crossbar's lower edge. They
  pair with the goal-post bases of the ground template
  (``pitch_model``), which are the posts' inner edges on the goal line.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache

import numpy as np

from ..models import PitchDimensions
from ..pitch_model import DEFAULT_PITCH, SIDES

GOAL_HEIGHT_M = 2.44
#: Width of the posts and crossbar (the Laws' maximum, also the usual size).
POST_WIDTH_M = 0.12


@dataclass(frozen=True)
class GoalSegment:
    #: Semantic line class (``goal_{side}_post_top`` and so on).
    class_id: str
    a: tuple[float, float, float]
    b: tuple[float, float, float]

    def samples(self, n: int = 9) -> np.ndarray:
        t = np.linspace(0.0, 1.0, n)[:, None]
        return np.asarray(self.a) + t * (np.asarray(self.b) - np.asarray(self.a))


@dataclass(frozen=True)
class Landmark3D:
    """A point above the ground that a user can click."""

    id: str
    name: str
    group: str
    x: float
    y: float
    z: float

    @property
    def world(self) -> tuple[float, float, float]:
        return self.x, self.y, self.z


def _goal_line(dims: PitchDimensions, side: str) -> tuple[float, str]:
    return (0.0, "Left") if side == "left" else (dims.length, "Right")


@lru_cache(maxsize=64)
def goal_segments(dims: PitchDimensions = DEFAULT_PITCH) -> dict[str, GoalSegment]:
    """Post and crossbar centrelines by semantic class ID."""
    cz, hw, e = dims.width / 2, dims.goal_width / 2, POST_WIDTH_M / 2
    top = GOAL_HEIGHT_M + POST_WIDTH_M  # the crossbar's upper edge
    out = {}
    for side in SIDES:
        x0, _ = _goal_line(dims, side)
        z_top, z_bottom = cz - hw - e, cz + hw + e
        out[f"goal_{side}_post_top"] = GoalSegment(f"goal_{side}_post_top", (x0, 0.0, z_top), (x0, top, z_top))
        out[f"goal_{side}_post_bottom"] = GoalSegment(f"goal_{side}_post_bottom", (x0, 0.0, z_bottom),
                                                      (x0, top, z_bottom))
        bar = GOAL_HEIGHT_M + e
        out[f"goal_{side}_crossbar"] = GoalSegment(f"goal_{side}_crossbar", (x0, bar, cz - hw - 2 * e),
                                                   (x0, bar, cz + hw + 2 * e))
    return out


def landmarks_3d(dims: PitchDimensions = DEFAULT_PITCH) -> tuple[Landmark3D, ...]:
    cz, hw = dims.width / 2, dims.goal_width / 2
    out = []
    for side in SIDES:
        x0, title = _goal_line(dims, side)
        group = f"{title} goal frame (above the ground)"
        out += [
            Landmark3D(f"{side}_crossbar_top", f"{title} goal: crossbar × post, inside corner (top)", group,
                       x0, GOAL_HEIGHT_M, cz - hw),
            Landmark3D(f"{side}_crossbar_bottom", f"{title} goal: crossbar × post, inside corner (bottom)",
                       group, x0, GOAL_HEIGHT_M, cz + hw),
        ]
    return tuple(out)


def landmark_3d_map(dims: PitchDimensions = DEFAULT_PITCH) -> dict[str, Landmark3D]:
    return {lm.id: lm for lm in landmarks_3d(dims)}

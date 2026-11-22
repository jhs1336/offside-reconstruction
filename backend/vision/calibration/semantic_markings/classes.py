"""What the learned detector predicts, named in pitch-template terms.

Line classes
    One per straight edge of a template marking (each side of the penalty
    and goal areas is its own class), one per circle or arc, and the goal
    frame. Posts and crossbars stand above the ground, so they are not in
    the ground-plane template; they are predicted because they are strong
    visual cues and useful for a later full camera model.

Keypoint classes
    The template landmarks that the SoccerNet line annotations locate: every
    point where two markings cross, the centre circle and penalty arcs where
    they meet a straight line, and the goal-post bases on the goal line.
    Penalty and centre spots are not annotated in SoccerNet and the circle's
    side edges are not crossings, so those landmarks are not predicted.

"Top", "bottom", "left" and "right" are those of the template (see
``pitch_model``): the camera is assumed to be on the bottom touchline side,
which is how SoccerNet labels its frames.

Mirroring an image left to right swaps every ``left`` and ``right`` class
and keeps ``top`` and ``bottom``, which is what :func:`mirrored` does.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import cache
from typing import Literal

from ..models import PitchDimensions
from ..pitch_model import DEFAULT_PITCH, SIDES, landmark_map, markings

LineKind = Literal["straight", "curve", "goal_frame"]


@dataclass(frozen=True)
class LineClass:
    id: str
    kind: LineKind
    #: SoccerNet calibration annotation class.
    soccernet: str
    #: Template marking this line belongs to; ``None`` for the goal frame.
    marking_id: str | None = None
    #: For a straight edge of a template polyline, the index of its first
    #: point: the edge runs from ``points[edge]`` to ``points[edge + 1]``.
    #: ``None`` for curves, which are the whole marking.
    edge: int | None = None


@dataclass(frozen=True)
class KeypointClass:
    #: Template landmark ID.
    id: str
    #: The two line classes that cross here. For a straight line crossing a
    #: curve, the straight line comes first.
    lines: tuple[str, str]
    #: For a straight line crossing a curve twice, which crossing this is:
    #: the one nearer the top (``"first"``) or bottom (``"second"``) of the
    #: straight line, in template terms.
    crossing: Literal["first", "second"] | None = None


def _line_classes() -> tuple[LineClass, ...]:
    out = [
        LineClass("touchline_top", "straight", "Side line top", "touchline_top", 0),
        LineClass("touchline_bottom", "straight", "Side line bottom", "touchline_bottom", 0),
        LineClass("goal_line_left", "straight", "Side line left", "goal_line_left", 0),
        LineClass("goal_line_right", "straight", "Side line right", "goal_line_right", 0),
        LineClass("halfway_line", "straight", "Middle line", "halfway_line", 0),
        LineClass("centre_circle", "curve", "Circle central", "centre_circle"),
    ]
    for side in SIDES:
        for area, sn in (("penalty_area", "Big rect."), ("goal_area", "Small rect.")):
            marking = f"{area}_{side}"
            # Template polylines run top edge, front edge, bottom edge.
            out += [
                LineClass(f"{marking}_top", "straight", f"{sn} {side} top", marking, 0),
                LineClass(f"{marking}_front", "straight", f"{sn} {side} main", marking, 1),
                LineClass(f"{marking}_bottom", "straight", f"{sn} {side} bottom", marking, 2),
            ]
        out.append(LineClass(f"penalty_arc_{side}", "curve", f"Circle {side}", f"penalty_arc_{side}"))
    # SoccerNet names posts from the viewpoint of someone on the pitch facing
    # the goal, so the left goal's left post is its bottom one and the right
    # goal's left post is its top one.
    posts = {"left": ("right", "left"), "right": ("left", "right")}
    for side in SIDES:
        top, bottom = posts[side]
        out += [
            LineClass(f"goal_{side}_post_top", "goal_frame", f"Goal {side} post {top}"),
            LineClass(f"goal_{side}_post_bottom", "goal_frame", f"Goal {side} post {bottom}"),
            LineClass(f"goal_{side}_crossbar", "goal_frame", f"Goal {side} crossbar"),
        ]
    return tuple(out)


def _keypoint_classes() -> tuple[KeypointClass, ...]:
    out = [
        KeypointClass("corner_top_left", ("touchline_top", "goal_line_left")),
        KeypointClass("corner_bottom_left", ("touchline_bottom", "goal_line_left")),
        KeypointClass("corner_top_right", ("touchline_top", "goal_line_right")),
        KeypointClass("corner_bottom_right", ("touchline_bottom", "goal_line_right")),
        KeypointClass("halfway_top", ("halfway_line", "touchline_top")),
        KeypointClass("halfway_bottom", ("halfway_line", "touchline_bottom")),
        KeypointClass("centre_circle_top", ("halfway_line", "centre_circle"), "first"),
        KeypointClass("centre_circle_bottom", ("halfway_line", "centre_circle"), "second"),
    ]
    for s in SIDES:
        gl, pa, ga, arc = f"goal_line_{s}", f"penalty_area_{s}", f"goal_area_{s}", f"penalty_arc_{s}"
        out += [
            KeypointClass(f"{s}_penalty_area_goal_line_top", (gl, f"{pa}_top")),
            KeypointClass(f"{s}_penalty_area_corner_top", (f"{pa}_top", f"{pa}_front")),
            KeypointClass(f"{s}_penalty_arc_top", (f"{pa}_front", arc), "first"),
            KeypointClass(f"{s}_penalty_arc_bottom", (f"{pa}_front", arc), "second"),
            KeypointClass(f"{s}_penalty_area_corner_bottom", (f"{pa}_bottom", f"{pa}_front")),
            KeypointClass(f"{s}_penalty_area_goal_line_bottom", (gl, f"{pa}_bottom")),
            KeypointClass(f"{s}_goal_area_goal_line_top", (gl, f"{ga}_top")),
            KeypointClass(f"{s}_goal_area_corner_top", (f"{ga}_top", f"{ga}_front")),
            KeypointClass(f"{s}_goal_area_corner_bottom", (f"{ga}_bottom", f"{ga}_front")),
            KeypointClass(f"{s}_goal_area_goal_line_bottom", (gl, f"{ga}_bottom")),
            KeypointClass(f"{s}_goal_post_top", (gl, f"goal_{s}_post_top")),
            KeypointClass(f"{s}_goal_post_bottom", (gl, f"goal_{s}_post_bottom")),
        ]
    return tuple(out)


LINE_CLASSES: tuple[LineClass, ...] = _line_classes()
KEYPOINT_CLASSES: tuple[KeypointClass, ...] = _keypoint_classes()
LINE_IDS: tuple[str, ...] = tuple(c.id for c in LINE_CLASSES)
KEYPOINT_IDS: tuple[str, ...] = tuple(c.id for c in KEYPOINT_CLASSES)
LINE_BY_ID: dict[str, LineClass] = {c.id: c for c in LINE_CLASSES}
KEYPOINT_BY_ID: dict[str, KeypointClass] = {c.id: c for c in KEYPOINT_CLASSES}
LINE_BY_SOCCERNET: dict[str, LineClass] = {c.soccernet: c for c in LINE_CLASSES}


def mirrored(class_id: str) -> str:
    """The class a left-right mirror of the image turns ``class_id`` into."""
    swap = {"left": "right", "right": "left"}
    return "_".join(swap.get(token, token) for token in class_id.split("_"))


@cache
def _flip_indices(ids: tuple[str, ...]) -> tuple[int, ...]:
    index = {name: i for i, name in enumerate(ids)}
    return tuple(index[mirrored(name)] for name in ids)


def line_flip_indices() -> tuple[int, ...]:
    """``out[i]`` is the line channel that channel ``i`` becomes when mirrored."""
    return _flip_indices(LINE_IDS)


def keypoint_flip_indices() -> tuple[int, ...]:
    return _flip_indices(KEYPOINT_IDS)


def line_pitch_points(
    line: LineClass, dims: PitchDimensions = DEFAULT_PITCH
) -> tuple[tuple[float, float], ...] | None:
    """The line's template geometry in pitch metres; ``None`` for the goal frame."""
    if line.marking_id is None:
        return None
    points = {m.id: m.points for m in markings(dims)}[line.marking_id]
    return points if line.edge is None else points[line.edge:line.edge + 2]


def keypoint_pitch_position(class_id: str, dims: PitchDimensions = DEFAULT_PITCH) -> tuple[float, float]:
    lm = landmark_map(dims)[class_id]
    return lm.x, lm.z

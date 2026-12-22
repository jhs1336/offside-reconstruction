"""The two goals in the world, built from the pitch's dimensions.

The posts and crossbar are the ones the camera fit measures the goal frame
against (``calibration.camera_model.goal_frame``): the Laws of the Game
fix them. The posts stand on the goal line, 7.32 m apart between their
inner edges (``PitchDimensions.goal_width``), their centrelines on the
goal line's; the crossbar's lower edge is 2.44 m above the pitch; posts and
crossbar are 12 cm thick, round here. So the goals move with the pitch's
length and width, and line up with the calibration by construction.

The net is not in the Laws. It is modelled as the box net of most
professional grounds (``GoalSpec``): hung from the back of the posts and
crossbar, a flat roof back to ``net_depth_top_m`` behind the goal line, a
back down to the pitch ``net_depth_bottom_m`` behind it, two sides, and
L-shaped stanchions with bars along the pitch to hold it. Its parts are
marked ``standard=False``: assumed, not measured.

World metres: ``x`` along the length (the left goal on ``x = 0``, the right
one on ``x = length``), ``y`` up, ``z`` across from the top touchline.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache

import numpy as np

from ..calibration.camera_model.goal_frame import GOAL_HEIGHT_M, POST_WIDTH_M, goal_segments
from ..calibration.models import PitchDimensions
from ..calibration.pitch_model import SIDES
from .models import GoalMember, GoalNet, GoalNetPanel, Vector3, WorldGoal


@dataclass(frozen=True)
class GoalSpec:
    """The parts of a goal the Laws leave open (assumed)."""

    #: How far the roof reaches behind the goal line, and the back's foot.
    net_depth_top_m: float = 2.0
    net_depth_bottom_m: float = 2.0
    #: The net's mesh: strings this far apart (12 cm squares are usual).
    mesh_m: float = 0.12
    #: Thickness of the stanchions and ground bars.
    support_diameter_m: float = 0.04


DEFAULT_GOAL_SPEC = GoalSpec()


def _v(p) -> Vector3:
    return tuple(round(float(x), 4) for x in p)  # type: ignore[return-value]


def _hatch(corners: np.ndarray, spacing: float) -> list[tuple[Vector3, Vector3]]:
    """Strings across a flat, convex panel: lines parallel to its first edge
    (``corners[0] -> corners[1]``) and to its last (``corners[0] ->
    corners[3]``), ``spacing`` apart, each cut to the panel. The panel's
    edges are left to its frame."""
    out: list[tuple[Vector3, Vector3]] = []
    origin = corners[0]
    for a, b in ((corners[1] - origin, corners[3] - origin), (corners[3] - origin, corners[1] - origin)):
        along = a / np.linalg.norm(a)
        # Offsets across: along the other edge's component normal to ``along``.
        across = b - (b @ along) * along
        span = float(np.linalg.norm(across))
        if span <= spacing:
            continue
        across /= span
        normal = np.cross(along, across)
        n = int(np.floor(span / spacing - 1e-9))
        for i in range(1, n + 1):
            point = origin + i * spacing * across
            seg = _clip_line(corners, point, along, normal)
            if seg is not None:
                out.append((_v(seg[0]), _v(seg[1])))
    return out


def _clip_line(corners: np.ndarray, point: np.ndarray, direction: np.ndarray,
               normal: np.ndarray) -> tuple[np.ndarray, np.ndarray] | None:
    """The part of the line ``point + t direction`` inside a convex planar
    polygon (``normal``: the plane's normal)."""
    lo, hi = -np.inf, np.inf
    centre = corners.mean(axis=0)
    for i in range(len(corners)):
        p, q = corners[i], corners[(i + 1) % len(corners)]
        inward = np.cross(normal, q - p)
        if inward @ (centre - p) < 0:
            inward = -inward
        denom = inward @ direction
        dist = inward @ (point - p)
        if abs(denom) < 1e-12:
            if dist < 0:
                return None
            continue
        t = -dist / denom
        if denom > 0:
            lo = max(lo, t)
        else:
            hi = min(hi, t)
    if not hi - lo > 1e-6:
        return None
    return point + lo * direction, point + hi * direction


def build_goal(dims: PitchDimensions, side: str, spec: GoalSpec = DEFAULT_GOAL_SPEC) -> WorldGoal:
    """One goal: its frame (from the calibration's goal segments), its net
    and the net's supports."""
    segments = goal_segments(dims)
    x0 = 0.0 if side == "left" else float(dims.length)
    out = -1.0 if side == "left" else 1.0  # away from the pitch
    e = POST_WIDTH_M / 2
    cz = dims.width / 2

    members = [
        GoalMember(name=f"post_{end}", kind="post", a_m=_v(segments[f"goal_{side}_post_{end}"].a),
                   b_m=_v(segments[f"goal_{side}_post_{end}"].b), diameter_m=POST_WIDTH_M, standard=True)
        for end in ("top", "bottom")
    ]
    bar = segments[f"goal_{side}_crossbar"]
    members.append(GoalMember(name="crossbar", kind="crossbar", a_m=_v(bar.a), b_m=_v(bar.b),
                              diameter_m=POST_WIDTH_M, standard=True))

    # The net hangs from the back of the posts and crossbar, at their centrelines.
    z_ends = {"top": segments[f"goal_{side}_post_top"].a[2], "bottom": segments[f"goal_{side}_post_bottom"].a[2]}
    roof_y = bar.a[1]
    x_front = x0 + out * e
    x_top = x0 + out * (e + spec.net_depth_top_m)
    x_bottom = x0 + out * (e + spec.net_depth_bottom_m)

    def corner(x: float, y: float, end: str) -> np.ndarray:
        return np.array([x, y, z_ends[end]])

    front_top = {end: corner(x_front, roof_y, end) for end in z_ends}
    front_foot = {end: corner(x_front, 0.0, end) for end in z_ends}
    back_top = {end: corner(x_top, roof_y, end) for end in z_ends}
    back_foot = {end: corner(x_bottom, 0.0, end) for end in z_ends}

    panels = {
        "roof": np.array([front_top["top"], front_top["bottom"], back_top["bottom"], back_top["top"]]),
        "back": np.array([back_top["top"], back_top["bottom"], back_foot["bottom"], back_foot["top"]]),
        "side_top": np.array([front_foot["top"], back_foot["top"], back_top["top"], front_top["top"]]),
        "side_bottom": np.array([front_foot["bottom"], back_foot["bottom"], back_top["bottom"],
                                 front_top["bottom"]]),
    }
    lines: list[tuple[Vector3, Vector3]] = []
    for corners in panels.values():
        lines += _hatch(corners, spec.mesh_m)
    net = GoalNet(depth_top_m=spec.net_depth_top_m, depth_bottom_m=spec.net_depth_bottom_m, mesh_m=spec.mesh_m,
                  panels=[GoalNetPanel(name=name, corners_m=[_v(c) for c in corners])  # type: ignore[arg-type]
                          for name, corners in panels.items()],
                  lines=lines)

    d = spec.support_diameter_m
    for end in z_ends:
        members += [
            GoalMember(name=f"roof_bar_{end}", kind="support", a_m=_v(front_top[end]), b_m=_v(back_top[end]),
                       diameter_m=d, standard=False),
            GoalMember(name=f"rear_upright_{end}", kind="support", a_m=_v(back_top[end]), b_m=_v(back_foot[end]),
                       diameter_m=d, standard=False),
            GoalMember(name=f"ground_bar_{end}", kind="support", a_m=_v(front_foot[end]), b_m=_v(back_foot[end]),
                       diameter_m=d, standard=False),
        ]
    members.append(GoalMember(name="back_ground_bar", kind="support", a_m=_v(back_foot["top"]),
                              b_m=_v(back_foot["bottom"]), diameter_m=d, standard=False))

    return WorldGoal(
        side=side,  # type: ignore[arg-type]
        goal_line_x_m=x0, centre_m=(x0, 0.0, cz), outward=(out, 0.0, 0.0),
        width_m=dims.goal_width, height_m=GOAL_HEIGHT_M, members=members, net=net)


def build_goals(dims: PitchDimensions, spec: GoalSpec = DEFAULT_GOAL_SPEC) -> list[WorldGoal]:
    """Both goals: the left one on ``x = 0``, the right one on ``x = length``."""
    return list(_goals(dims, spec))


@lru_cache(maxsize=8)
def _goals(dims: PitchDimensions, spec: GoalSpec) -> tuple[WorldGoal, ...]:
    """The nets' strings take most of a scene's time, and are the same for
    every scene on a pitch of this size."""
    return tuple(build_goal(dims, side, spec) for side in SIDES)


__all__ = ["DEFAULT_GOAL_SPEC", "GoalSpec", "build_goal", "build_goals"]

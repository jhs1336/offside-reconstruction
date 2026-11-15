"""Pitch template: named landmarks and marking lines in pitch metres.

"Left", "right", "top" and "bottom" describe the pitch as drawn in the
calibration diagram, seen from above with x to the right and z down (see
``models`` for the axes). Landmark positions follow from the dimensions, so
a pitch with a different length or width gets matching positions.
"""

from __future__ import annotations

import math

from .models import Landmark, Marking, PitchDimensions, Point2

DEFAULT_PITCH = PitchDimensions()
SIDES = ("left", "right")


def _arc(cx: float, cz: float, r: float, start: float, end: float, segments: int) -> tuple[Point2, ...]:
    return tuple(
        (cx + r * math.cos(start + (end - start) * i / segments),
         cz + r * math.sin(start + (end - start) * i / segments))
        for i in range(segments + 1)
    )


def penalty_arc_half_angle(d: PitchDimensions) -> float:
    """Half the angle of the penalty arc, seen from the penalty spot. The arc
    is the part of the circle round the spot that lies outside the area."""
    return math.acos((d.penalty_area_depth - d.penalty_spot_distance) / d.centre_circle_radius)


def _end(d: PitchDimensions, side: str) -> tuple[float, float, str]:
    """Goal-line x, direction into the pitch, and title for one end."""
    return (0.0, 1.0, "Left") if side == "left" else (d.length, -1.0, "Right")


def landmarks(d: PitchDimensions = DEFAULT_PITCH) -> tuple[Landmark, ...]:
    L, W, cz, r = d.length, d.width, d.width / 2, d.centre_circle_radius

    def lm(id_: str, name: str, group: str, x: float, z: float, *lines: str,
           approximate: bool = False) -> Landmark:
        return Landmark(id=id_, name=name, group=group, x=x, z=z, lines=lines,
                        approximate=approximate)

    g = "Corners and halfway line"
    out = [
        lm("corner_top_left", "Top-left corner", g, 0, 0, "touchline_top", "goal_line_left"),
        lm("corner_bottom_left", "Bottom-left corner", g, 0, W, "touchline_bottom", "goal_line_left"),
        lm("corner_top_right", "Top-right corner", g, L, 0, "touchline_top", "goal_line_right"),
        lm("corner_bottom_right", "Bottom-right corner", g, L, W, "touchline_bottom", "goal_line_right"),
        lm("halfway_top", "Halfway line × top touchline", g, L / 2, 0, "halfway_line", "touchline_top"),
        lm("halfway_bottom", "Halfway line × bottom touchline", g, L / 2, W,
           "halfway_line", "touchline_bottom"),
    ]
    g = "Centre circle"
    out += [
        lm("centre_circle_top", "Centre circle × halfway line (top)", g, L / 2, cz - r,
           "centre_circle", "halfway_line"),
        lm("centre_spot", "Centre spot", g, L / 2, cz),
        lm("centre_circle_bottom", "Centre circle × halfway line (bottom)", g, L / 2, cz + r,
           "centre_circle", "halfway_line"),
    ]
    # The circle's furthest points from the halfway line, level with the
    # centre spot. No line crosses the circle there, so they are judged by eye
    # and kept in their own group so auto-advance never lands on them.
    g = "Centre circle edges (approximate)"
    out += [
        lm("centre_circle_left", "Centre circle left edge (approximate)", g, L / 2 - r, cz,
           "centre_circle", approximate=True),
        lm("centre_circle_right", "Centre circle right edge (approximate)", g, L / 2 + r, cz,
           "centre_circle", approximate=True),
    ]
    arc_dz = r * math.sin(penalty_arc_half_angle(d))
    hp, hg, hw = d.penalty_area_width / 2, d.goal_area_width / 2, d.goal_width / 2
    for side in SIDES:
        x0, s, t = _end(d, side)
        gl, pa, ga, arc = (f"goal_line_{side}", f"penalty_area_{side}",
                           f"goal_area_{side}", f"penalty_arc_{side}")
        xp, xg = x0 + s * d.penalty_area_depth, x0 + s * d.goal_area_depth
        g = f"{t} penalty area"
        out += [
            lm(f"{side}_penalty_area_goal_line_top", f"{t} goal line × penalty area (top)",
               g, x0, cz - hp, gl, pa),
            lm(f"{side}_penalty_area_corner_top", f"{t} penalty area corner (top)", g, xp, cz - hp, pa),
            lm(f"{side}_penalty_arc_top", f"{t} penalty arc × penalty area (top)",
               g, xp, cz - arc_dz, arc, pa),
            lm(f"{side}_penalty_spot", f"{t} penalty spot", g, x0 + s * d.penalty_spot_distance, cz),
            lm(f"{side}_penalty_arc_bottom", f"{t} penalty arc × penalty area (bottom)",
               g, xp, cz + arc_dz, arc, pa),
            lm(f"{side}_penalty_area_corner_bottom", f"{t} penalty area corner (bottom)",
               g, xp, cz + hp, pa),
            lm(f"{side}_penalty_area_goal_line_bottom", f"{t} goal line × penalty area (bottom)",
               g, x0, cz + hp, gl, pa),
        ]
        g = f"{t} goal area and goal"
        out += [
            lm(f"{side}_goal_area_goal_line_top", f"{t} goal line × goal area (top)",
               g, x0, cz - hg, gl, ga),
            lm(f"{side}_goal_area_corner_top", f"{t} goal area corner (top)", g, xg, cz - hg, ga),
            lm(f"{side}_goal_area_corner_bottom", f"{t} goal area corner (bottom)", g, xg, cz + hg, ga),
            lm(f"{side}_goal_area_goal_line_bottom", f"{t} goal line × goal area (bottom)",
               g, x0, cz + hg, gl, ga),
            lm(f"{side}_goal_post_top", f"{t} goal post base (top)", g, x0, cz - hw, gl),
            lm(f"{side}_goal_post_bottom", f"{t} goal post base (bottom)", g, x0, cz + hw, gl),
        ]
    return tuple(out)


def landmark_map(d: PitchDimensions = DEFAULT_PITCH) -> dict[str, Landmark]:
    return {item.id: item for item in landmarks(d)}


def markings(d: PitchDimensions = DEFAULT_PITCH) -> tuple[Marking, ...]:
    L, W, cz, r = d.length, d.width, d.width / 2, d.centre_circle_radius

    def mk(id_: str, name: str, points: tuple[Point2, ...]) -> Marking:
        return Marking(id=id_, name=name, points=points)

    out = [
        mk("touchline_top", "Top touchline", ((0, 0), (L, 0))),
        mk("touchline_bottom", "Bottom touchline", ((0, W), (L, W))),
        mk("goal_line_left", "Left goal line", ((0, 0), (0, W))),
        mk("goal_line_right", "Right goal line", ((L, 0), (L, W))),
        mk("halfway_line", "Halfway line", ((L / 2, 0), (L / 2, W))),
        mk("centre_circle", "Centre circle", _arc(L / 2, cz, r, 0, 2 * math.pi, 96)),
    ]
    half = penalty_arc_half_angle(d)
    hp, hg = d.penalty_area_width / 2, d.goal_area_width / 2
    for side in SIDES:
        x0, s, t = _end(d, side)
        xp, xg = x0 + s * d.penalty_area_depth, x0 + s * d.goal_area_depth
        spot = x0 + s * d.penalty_spot_distance
        facing = 0.0 if side == "left" else math.pi
        out += [
            mk(f"penalty_area_{side}", f"{t} penalty area",
               ((x0, cz - hp), (xp, cz - hp), (xp, cz + hp), (x0, cz + hp))),
            mk(f"goal_area_{side}", f"{t} goal area",
               ((x0, cz - hg), (xg, cz - hg), (xg, cz + hg), (x0, cz + hg))),
            mk(f"penalty_arc_{side}", f"{t} penalty arc",
               _arc(spot, cz, r, facing - half, facing + half, 32)),
        ]
    return tuple(out)

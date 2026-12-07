"""Whether the world scene hangs together: simple physical rules over the
placed objects, and the reprojection check's verdicts.

Each rule names what it compares and its limit. The limits are rules of
thumb (what a football scene can and cannot contain), not measured error
rates: a check is a pointer to look at an object, and no checks is not a
proof the scene is right.
"""

from __future__ import annotations

from itertools import combinations

import numpy as np

from .models import SceneCheck, SceneReprojection, WorldObject, WorldScene

#: Two people standing on the pitch whose ground points are closer than
#: this (m) are drawn inside each other: a torso is about 0.4 m across.
OVERLAP_M = 0.35
#: A person this far (m) outside the touch or goal lines is off the
#: pitch's surroundings: assistant referees run within about 2 m of it.
OFF_PITCH_M = 6.0
#: A body joint or foot this far below the pitch (m) goes into the
#: ground: the scene lifts bodies more than 5 cm under it.
BELOW_GROUND_M = 0.05
#: A person their track does not put in the air whose lowest foot is this
#: high (m) floats: a foot in a running stride is lower.
FLOATING_M = 0.3
#: A body's standing height (m) outside this range is not an adult player's.
STATURE_M = (1.5, 2.1)
#: A body this far (m) from where the frame saw the person's feet stands
#: somewhere else than the person.
BODY_OFFSET_M = 1.0
#: The ball's centre higher than this (m) is not a pass in a broadcast frame.
BALL_HEIGHT_M = 12.0
#: A recording camera lower than this (m) is not a broadcast camera.
CAMERA_HEIGHT_M = 2.0


def _people(scene: WorldScene) -> list[WorldObject]:
    return [o for o in scene.objects if o.kind == "person"]


def _airborne(o: WorldObject) -> bool:
    return o.ground is not None and o.ground.airborne is True


def _lowest(o: WorldObject) -> float | None:
    """The lowest placed foot or joint of a person's body (m above the pitch)."""
    heights = [f.height_m for f in o.feet] + [j.position_m[1] for j in o.pose]
    return min(heights) if heights else None


def _overlaps(people: list[WorldObject]) -> list[SceneCheck]:
    out = []
    grounded = [o for o in people if not _airborne(o)]
    for a, b in combinations(grounded, 2):
        d = float(np.hypot(a.pitch_m[0] - b.pitch_m[0], a.pitch_m[1] - b.pitch_m[1]))
        if d < OVERLAP_M:
            out.append(SceneCheck(kind="overlap", severity="warning", keys=[a.key, b.key], value=round(d, 3),
                                  detail=f"{a.key} and {b.key} stand {d:.2f} m apart: drawn inside each other "
                                         "(one of them is placed wrong, or they are one person detected twice)."))
    return out


def _off_pitch(scene: WorldScene, o: WorldObject) -> SceneCheck | None:
    x, z = o.pitch_m
    length, width = scene.dimensions.length, scene.dimensions.width
    outside = max(-x, x - length, -z, z - width, 0.0)
    if outside <= OFF_PITCH_M:
        return None
    return SceneCheck(kind="off_pitch", severity="warning", keys=[o.key], value=round(outside, 2),
                      detail=f"{o.key} stands {outside:.1f} m outside the pitch's lines.")


def _body_checks(o: WorldObject) -> list[SceneCheck]:
    out = []
    if o.body is None:
        return out
    low = _lowest(o)
    if low is not None and low < -BELOW_GROUND_M:
        out.append(SceneCheck(kind="below_ground", severity="warning", keys=[o.key], value=round(low, 3),
                              detail=f"{o.key}'s body goes {-low:.2f} m into the pitch."))
    feet = [f.height_m for f in o.feet]
    if feet and not _airborne(o) and min(feet) > FLOATING_M:
        out.append(SceneCheck(kind="floating", severity="warning", keys=[o.key], value=round(min(feet), 3),
                              detail=f"{o.key}'s feet are {min(feet):.2f} m above the pitch, but nothing says "
                                     "they are in the air (no track, or their track has them on the ground)."))
    lo, hi = STATURE_M
    if not lo <= o.body.stature_m <= hi:
        out.append(SceneCheck(kind="stature", severity="warning", keys=[o.key], value=round(o.body.stature_m, 3),
                              detail=f"{o.key}'s body is {o.body.stature_m:.2f} m tall standing: outside "
                                     f"{lo:.1f}-{hi:.1f} m."))
    offset = o.alignment.offset_m
    if offset is not None and o.alignment.mode == "kept" and offset > BODY_OFFSET_M:
        out.append(SceneCheck(kind="body_offset", severity="warning", keys=[o.key], value=round(offset, 3),
                              detail=f"{o.key}'s body stands {offset:.2f} m from where the frame shows their "
                                     "feet (its depth along the camera's rays is off)."))
    return out


def _reprojection_checks(scene: WorldScene, reprojection: SceneReprojection | None) -> list[SceneCheck]:
    out = []
    for p in reprojection.people if reprojection is not None else []:
        if p.verdict not in ("inconsistent", "check"):
            continue
        why = f": {p.reasons[0].rstrip('.')}" if p.reasons else ""
        o = scene.object(p.key)
        # A person in the air with no body is drawn by the pitch point under
        # them, which the frame does not show under their feet.
        aloft = p.source == "ground" and o is not None and _airborne(o)
        if aloft:
            why += ", but they are in the air: their ground point is under them, not at their feet"
        out.append(SceneCheck(
            kind="reprojection", severity="warning" if p.verdict == "inconsistent" and not aloft else "info",
            keys=[p.key],
            value=p.median_px,
            detail=(f"{p.key} drawn back into the frame does not match the player{why}." if p.verdict == "inconsistent"
                    else f"{p.key} drawn back into the frame partly matches the player{why}.")))
    return out


def _ball_checks(scene: WorldScene) -> list[SceneCheck]:
    ball = scene.object("ball")
    if ball is None:
        return []
    out = []
    if ball.height_m > BALL_HEIGHT_M:
        out.append(SceneCheck(kind="ball_height", severity="warning", keys=["ball"], value=round(ball.height_m, 2),
                              detail=f"The ball is {ball.height_m:.1f} m up."))
    if ball.ball is not None and ball.ball.state == "unknown":
        out.append(SceneCheck(kind="ball_unknown", severity="info", keys=["ball"], value=round(ball.height_m, 2),
                              detail="The evidence does not say whether the ball is on the ground or in the air: "
                                     "it is drawn at its most likely height."))
    return out


def _camera_checks(scene: WorldScene) -> list[SceneCheck]:
    camera = scene.camera
    if camera is None:
        return []
    out = []
    x, y, z = camera.position_m
    if y < CAMERA_HEIGHT_M:
        out.append(SceneCheck(kind="camera", severity="warning", keys=["camera"], value=round(y, 2),
                              detail=f"The recording camera is {y:.1f} m above the pitch: low for a broadcast "
                                     "camera (check the calibration)."))
    if 0 <= x <= scene.dimensions.length and 0 <= z <= scene.dimensions.width:
        out.append(SceneCheck(kind="camera", severity="info", keys=["camera"], value=round(y, 2),
                              detail="The recording camera is over the pitch itself (a cable camera, or a "
                                     "wrong calibration)."))
    return out


def check_scene(scene: WorldScene, reprojection: SceneReprojection | None = None) -> list[SceneCheck]:
    """Every check the scene fails, warnings first."""
    people = _people(scene)
    checks = _overlaps(people)
    for o in people:
        if (c := _off_pitch(scene, o)) is not None:
            checks.append(c)
        checks += _body_checks(o)
    checks += _reprojection_checks(scene, reprojection) + _ball_checks(scene) + _camera_checks(scene)
    return sorted(checks, key=lambda c: c.severity != "warning")

"""The ball's place along the attack at the moment it is played.

A player is only in an offside position when nearer the goal line than the
ball as well as the second-last opponent, so the ball is measured on the
same axis. Its place is the reconstructed 3D centre: a ball in the air is
where its height puts it on the camera's ray, not where that ray meets the
pitch, which is metres beyond it.

The Law does not say which part of the ball is meant. It is treated as the
players are, by its point nearest the goal line: the centre plus its
radius. The centre is kept beside it.
"""

from __future__ import annotations

import math

from ..selection.models import OffsideSelection
from ..world.models import BALL_RADIUS_M, WorldScene
from .attack import AttackFrame
from .ball_height import called_on_the_pitch
from .models import BallPosition, SecondLastOpponent


def ball_position(selection: OffsideSelection, scene: WorldScene, frame: AttackFrame,
                  second_last: SecondLastOpponent | None) -> BallPosition | None:
    placed = scene.object("ball")
    if placed is None or selection.ball is None:
        return None
    x, y, _ = placed.position_m
    reading = placed.ball
    centre = float(frame.attack_x(x))
    edge = centre + BALL_RADIUS_M
    on_ground = sigma = None
    notes = []
    camera = scene.camera
    if camera is not None and camera.position_m[1] - y > 1e-6:
        cx, cy, _ = camera.position_m
        # Along the ray, a metre of height is this many metres along the pitch.
        slope = (x - cx) / (y - cy)
        on_ground = float(frame.attack_x(x + slope * (BALL_RADIUS_M - y)))
        if reading is not None and reading.sigma_m is not None:
            sigma = abs(slope) * reading.sigma_m
    if reading is None:
        notes.append("No full camera: the ball's height could not be read, so its place assumes the height shown.")
    elif reading.state == "unknown":
        notes.append("Nothing says whether the ball is on the ground or in the air: it is taken to be on the ground.")
    elif reading.state == "airborne" and on_ground is not None:
        notes.append(f"In the air, {y:.2f} m up: taken to be on the ground it would be "
                     f"{abs(on_ground - centre):.2f} m {'nearer' if on_ground > centre else 'further from'} the goal line.")
    doubt = foot = None
    if reading is not None and reading.state == "ground" and reading.method == "ground_plane":
        doubt, foot = called_on_the_pitch(selection, scene, reading, placed.position_m)
    ahead = None
    if second_last is not None and second_last.attack_x_m is not None:
        ahead = round(edge - second_last.attack_x_m, 4)
    return BallPosition(
        world_m=placed.position_m, height_m=placed.height_m,
        height_sigma_m=reading.sigma_m if reading is not None else None,
        height_doubt_m=None if doubt is None else round(doubt, 4), at_foot_of=foot.key if foot is not None else None,
        radius_m=BALL_RADIUS_M,
        state=reading.state if reading is not None else None, method=reading.method if reading is not None else None,
        source=selection.ball.source, centre_attack_x_m=round(centre, 4), attack_x_m=round(edge, 4),
        sigma_m=None if sigma is None or not math.isfinite(sigma) else round(sigma, 4),
        goal_distance_m=round(max(frame.goal_distance(edge), 0.0), 4),
        on_ground_attack_x_m=None if on_ground is None else round(on_ground, 4), ahead_of_second_last_m=ahead,
        notes=notes)

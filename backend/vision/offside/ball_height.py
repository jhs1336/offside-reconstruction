"""How far off the height of a ball called "on the pitch" may be.

``world.ball`` gives a ball in the air an error of its own. One it calls on
the pitch has none, yet the call can be wrong: a ball 40 cm up looks much like
one on the ground further away, and with a low camera that is metres along the
pitch. What the call rests on says how wrong it can be (``GROUND_SIGMA_M``):

- **the path rolls**: through the frames around it, rolling explains the ball
  better than any flight;
- **someone is on the ball**: its place was compared with theirs;
- **neither**: the path looks like a flight that is too unsure to believe, and
  nobody is there to compare it with.

**The foot.** At the moment it is played the ball touches the player. Where
the camera's ray to the ball passes a foot of their reconstructed body, the
ball is where it does, give or take the foot's own error: a second reading of
the height (``foot_reading``), and with a low camera by far the better one,
since there a metre along the ray is only centimetres of height. The two are
weighed by their errors, and what they disagree by is kept as doubt
(``height_doubt``): a foot that agrees makes the height surer, one that does
not makes it less sure. The ball itself is not moved.

A ball that is not at a foot must not be tied to one: a ray can pass a foot
with the ball rolling a metre behind it. Then the foot would put the ball under
the pitch, and is not used.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from ..selection.models import OffsideSelection
from ..world.ball import MAX_RMS_PX
from ..world.models import BALL_RADIUS_M, BallReconstruction, WorldObject, WorldScene

#: The path speaks for rolling when its BIC beats the best flight's by this.
ROLLING_BIC = 6.0
#: One sigma (m), rounded up from the true heights of simulated balls that were
#: called on the pitch (720 passes and volleys through real camera tracks, equal
#: parts on the ground, lofted and 0.4-1 m up; docs/experiments/world-objects.md):
#: 0.07, 0.14 and 0.44.
GROUND_SIGMA_M = {"rolling": 0.07, "player": 0.15, "alone": 0.45}

FEET = {side: tuple(f"{side}_{part}" for part in ("ankle", "heel", "big_toe", "small_toe")) for side in ("left", "right")}
#: A foot's surface is about this far from the line through its joints (m).
FOOT_RADIUS_M = 0.04
#: Of a foot, along the view: the pose's own error, as ``uncertainty`` has it
#: for any body part (its depth is assumed, not measured).
FOOT_POSE_SHARE = {"high": 0.046, "medium": 0.072, "low": 0.100}
#: The ray may pass a foot by the ball's and the foot's radius and the pose's
#: error across the view, half of that along it. Where they stand does not count:
#: that error is along the view too, and a ball seen beside the feet is not at them.
ACROSS = 0.5
#: Below the pitch by more sigmas than this: the ball is beyond the foot.
BEYOND_SIGMAS = 2.0


@dataclass(frozen=True)
class FootReading:
    """The ball's centre where the ray to it passes a foot."""

    key: str
    side: str
    height_m: float
    sigma_m: float
    #: From the ray to the foot's joints.
    gap_m: float


def ground_sigma(reading: BallReconstruction) -> float:
    path = reading.trajectory
    # What it may be instead, by its chance: a ball that may well be a metre up is.
    other = math.sqrt(sum(a.probability * (a.height_m - BALL_RADIUS_M) ** 2 for a in reading.alternatives))
    if path is not None and path.rms_px <= MAX_RMS_PX and -path.flight_evidence >= ROLLING_BIC:
        return math.hypot(GROUND_SIGMA_M["rolling"], other)
    on_someone = any(h.kind == "contact" for h in reading.hypotheses)
    return math.hypot(GROUND_SIGMA_M["player" if on_someone else "alone"], other)


def _nearest(camera: np.ndarray, ray: np.ndarray, a: np.ndarray, b: np.ndarray) -> tuple[float, np.ndarray]:
    """How near the ray (a unit vector from the camera) passes to the segment
    from ``a`` to ``b``, and its point there."""
    along = b - a
    # Across the ray both are flat: the distance from the camera's point to a segment.
    flat = np.eye(3) - np.outer(ray, ray)
    p, d = flat @ (a - camera), flat @ along
    t = float(np.clip(-(p @ d) / max(d @ d, 1e-12), 0.0, 1.0))
    point = a + t * along
    on_ray = camera + ray * float((point - camera) @ ray)
    return float(np.linalg.norm(on_ray - point)), on_ray


def foot_reading(ball: np.ndarray, camera: np.ndarray, person: WorldObject) -> FootReading | None:
    """The best of a person's feet, or ``None``: they have no body, or the
    ball is not at either foot."""
    if person.body is None:
        return None
    ray = ball - camera
    ray = ray / np.linalg.norm(ray)
    joints = {j.name: j for j in person.pose}
    drop = -ray[1] / max(math.hypot(ray[0], ray[2]), 1e-9)
    found: list[FootReading] = []
    for side, names in FEET.items():
        seen = [joints[n] for n in names if n in joints]
        if len(seen) < 2:
            continue
        points = [np.asarray(j.position_m, np.float64) for j in seen]
        level = max((j.level or "medium" for j in seen), key=lambda v: FOOT_POSE_SHARE.get(v, 0.0))
        pose = FOOT_POSE_SHARE.get(level, FOOT_POSE_SHARE["medium"]) * person.body.stature_m
        touch = BALL_RADIUS_M + FOOT_RADIUS_M
        stands = person.uncertainty_m or 0.3
        gap, at = min((_nearest(camera, ray, a, b) for i, a in enumerate(points) for b in points[i + 1:]), key=lambda x: x[0])
        if gap > touch + ACROSS * pose:
            continue
        # Touching it, the ball is up to ``touch`` in front of the foot or behind it.
        sigma = drop * math.hypot(stands, pose, touch)
        if at[1] < BALL_RADIUS_M - BEYOND_SIGMAS * sigma:
            continue
        found.append(FootReading(person.key, side, float(at[1]), sigma, gap))
    return min(found, key=lambda f: f.gap_m, default=None)


def height_doubt(sigma: float, foot: FootReading | None) -> float:
    """One sigma (m) of a ball on the pitch, with what a foot says."""
    if foot is None or foot.sigma_m <= 0:
        return sigma
    weight = sigma ** 2 / (sigma ** 2 + foot.sigma_m ** 2)
    shift = weight * (foot.height_m - BALL_RADIUS_M)
    return math.hypot(foot.sigma_m * math.sqrt(weight), shift)


def called_on_the_pitch(selection: OffsideSelection, scene: WorldScene, reading: BallReconstruction,
                        ball_m) -> tuple[float, FootReading | None]:
    """One sigma of the height of a ball the system calls on the pitch, and
    the foot it is tied to (the passer's, or that of whoever it is on)."""
    sigma, foot = ground_sigma(reading), None
    if scene.camera is not None:
        on = next((h.key for h in reading.hypotheses if h.kind == "contact"), None)
        keys = selection.keys("passer") or ([on] if on is not None else [])
        people = [p for p in (scene.object(k) for k in keys) if p is not None]
        camera, ball = np.asarray(scene.camera.position_m, np.float64), np.asarray(ball_m, np.float64)
        foot = min((f for p in people if (f := foot_reading(ball, camera, p)) is not None), key=lambda f: f.gap_m, default=None)
    return height_doubt(sigma, foot), foot

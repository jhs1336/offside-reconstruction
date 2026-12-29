"""The ball in 3D: where its centre is at the incident frame, on the pitch or
in the air.

One frame cannot tell the ball's height: every point of its pixel's ray
looks the same, so the pitch homography of a ball in the air puts it on
the pitch *beyond* where it is, along that ray. The ball is put on its
ray at a height read from this evidence:

- **ground plane**: on the pitch its centre is ``BALL_RADIUS_M`` up; the
  ray meets that plane. Right for a rolling or still ball.
- **apparent size**: the detector's box is the ball's diameter in pixels,
  which gives its distance from the camera (``f D / size``). In one frame
  it is a rough reading (``SIZE_LOG_SIGMA``: about 10% of the distance,
  metres of height); over many frames it constrains the path.
- **trajectory**: the ball's detections in the neighbouring frames, each
  through its own frame's camera (the camera track), read as a chain of
  rolls, flights, bounces and touches (``ball_path``). Gravity is what makes
  the height measurable: a path of known downward acceleration has one scale
  along the rays, which a path in straight lines would leave free. Every
  plausible chain is weighed, and what the others say is in the error.
- **contact**: the incident frame is the moment the ball is played, so
  the ball touches a player then: it is where its ray passes over that
  person's ground projection, give or take how far the part it is on reaches
  (``ball_path.PARTS``: a head is over the body, a kicking foot is not). When
  only the person's box says it is on them (``contact_from``), any reach
  (``CONTACT_REACH_M``). The path's touches are tied to the players in the
  other frames in the same way (``ball_path.Meeting``). Without a path, the
  contact reading alone is used.
- **manual**: the user's height, or their click on the pitch point under
  the ball (its ray meets the vertical through that point); always used
  when set, beside the system's own reading.

Only the detector's outputs are evidence (``ball.models``): the track's
detected points, and in a frame the tracker bridged (by flow or by
interpolation) the frame's own candidate that lies on the tracker's point
(within ``ON_PATH_PX``): the detector saw the ball there, below the score
the tracker associates at (the ball against heads and the crowd, in a
header). Predicted points are never used.

Coordinates: world metres (``frames``), frame pixels with the lens; times
in seconds from the incident frame.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from backend.vision.calibration.camera_model.camera import Camera

from .ball_path import BODY, FLY, PARTS, Chain, Meeting, PathReading, Sighting, about, read_path
from .frames import image_rays, image_to_world_at_height, image_to_world_over
from .models import (
    BALL_DIAMETER_M,
    BALL_RADIUS_M,
    BallAlternative,
    BallChange,
    BallHypothesis,
    BallMethod,
    BallPathPoint,
    BallReconstruction,
    BallState,
    BallTrajectory,
)

#: Detections this far (s) either side of the incident frame are used.
WINDOW_S = 1.2
#: Where a player touches the ball, horizontally from their ground
#: projection (one sigma, m): a foot reaching out, a head over the toes.
CONTACT_REACH_M = 0.35
#: A ball pixel within a person's box grown by this share of its size on
#: each side is on that person.
CONTACT_MARGIN = 0.15
#: Alone (no path), the contact lifts the ball only when the ball on the
#: pitch would be more than this many reach sigmas from the person (else a
#: ball at their feet, a little in front of or behind them, is on the
#: pitch) and the height is one a player reaches (m). Chosen, not measured:
#: on the saved incidents, balls at a passer's feet are 0.8-2.4 sigmas off,
#: the header 33.
CONTACT_GROUND_SIGMAS = 3.0
CONTACT_MAX_M = 3.2
#: A candidate this close (px) to the tracker's bridged point is the ball.
ON_PATH_PX = 6.0
#: Floor on a detection's position error (px) as the tracker gives it.
MIN_SIGMA_PX = 1.5
#: Off the pitch, by this much (m).
AIRBORNE_MIN_M = 0.15
AIRBORNE_SIGMAS = 2.0
#: The path is not trusted when this share of the detections is off it, or the
#: others are this far from it (px).
MOST_OUTLIERS = 0.4
MAX_RMS_PX = 8.0
#: The path's chance of a flight as the evidence ``BallTrajectory`` gives (twice
#: the log odds, as a difference of BIC), at most this.
MOST_EVIDENCE = 50.0
#: The apparent size's distance is ``SIZE_DEPTH_FACTOR f D / size``; the
#: spread of the log of its ratio to the true distance is
#: ``SIZE_LOG_SIGMA``. Measured on the 853 ball detections of the 8 saved
#: incidents with a ball and a camera track, against the distance the
#: pitch gives (most of those balls roll): median ratio 1.0175, robust
#: sigma 0.097 (``evaluation ball-height incidents``).
SIZE_DEPTH_FACTOR = 1 / 1.0175
SIZE_LOG_SIGMA = 0.1


# --- inputs -----------------------------------------------------------------


@dataclass(frozen=True)
class BallObservation:
    """The ball detected in one neighbouring frame."""

    frame_index: int
    #: Seconds from the incident frame.
    time_s: float
    #: Its centre in the frame (pixels, with the lens).
    image: tuple[float, float]
    #: That frame's camera.
    camera: Camera
    sigma_px: float = MIN_SIGMA_PX
    #: Apparent diameter (px), when the detector gave one.
    size_px: float | None = None
    #: The tracker's kick rule took this detection: the path may break here.
    kick: bool = False
    #: A candidate below the tracker's association score, on its bridged point.
    on_path: bool = False


@dataclass(frozen=True)
class BallContact:
    """The person the ball is on at the incident frame (``contact_from``)."""

    key: str
    #: Their ground projection, and its one-sigma error (m).
    pitch_m: tuple[float, float]
    sigma_m: float | None = None
    #: The part of them it is on (``ball_path.PARTS``), when their keypoints say.
    part: str | None = None

    @property
    def spread_m(self) -> float:
        """One sigma of where the ball is horizontally: their ground
        position's error and the part's reach."""
        reach = PARTS[self.part][1] if self.part in PARTS else CONTACT_REACH_M
        return math.hypot(self.sigma_m or 0.3, reach)


def contact_from(image, people) -> BallContact | None:
    """The person whose box the ball's pixel is on (grown by
    ``CONTACT_MARGIN``), nearest their box's centre in box units when
    several are; ``people`` are ``selection.models.ScenePerson``. ``None``:
    on nobody."""
    u, v = image
    best, best_d = None, math.inf
    for p in people:
        if p.box is None:
            continue
        b = p.box
        w, h = b.x_max - b.x_min, b.y_max - b.y_min
        if w <= 0 or h <= 0:
            continue
        mx, my = CONTACT_MARGIN * w, CONTACT_MARGIN * h
        if not (b.x_min - mx <= u <= b.x_max + mx and b.y_min - my <= v <= b.y_max + my):
            continue
        d = math.hypot((u - (b.x_min + b.x_max) / 2) / w, (v - (b.y_min + b.y_max) / 2) / h)
        if d < best_d:
            best, best_d = p, d
    if best is None:
        return None
    return BallContact(key=best.key, pitch_m=tuple(best.pitch_m), sigma_m=best.uncertainty_m)


@dataclass(frozen=True)
class BallInputs:
    """Everything the ball's 3D reading uses."""

    #: The ball's centre in the incident frame, and the frame's camera.
    image: tuple[float, float]
    camera: Camera
    #: Its apparent diameter in the incident frame (px), when known.
    size_px: float | None = None
    #: Detections in neighbouring frames (empty: none).
    observations: tuple[BallObservation, ...] = ()
    #: The user's height of the centre, or their click on the pitch point
    #: under the ball (pitch metres), when set.
    manual_height_m: float | None = None
    manual_under_pitch_m: tuple[float, float] | None = None
    #: Why there are no neighbouring frames, when there are none.
    notes: tuple[str, ...] = ()
    #: The person the ball is on at the incident frame, when it is on one.
    contact: BallContact | None = None
    #: The players' parts it is on in the neighbouring frames.
    meetings: tuple[Meeting, ...] = ()
    #: ``path_of`` these inputs, when it is known already: it takes a second or more,
    #: and nothing the user sets changes it.
    path: PathReading | str | None = None


def observations_from_track(track, camera_track, incident_frame: int) -> list[BallObservation]:
    """The ball's detections in a ball track (``ball.models.BallTrack``) with
    the camera of their frame (``camera_tracking.models.CameraTrack``): its
    detected points, and its flow and interpolated points where a candidate
    of the frame lies on them (see the module docstring). Frames outside the
    camera track (another shot) and frames the source repeats (no new
    instant) are left out."""
    from backend.vision.calibration.camera_tracking.models import camera_at

    if camera_track.status != "ok" or camera_track.position_m is None:
        return []
    repeated = set(camera_track.repeated_frames)
    fps = track.fps or camera_track.frame_rate or 25.0
    candidates = {f.frame_index: f.detections for f in getattr(track, "frames", [])}
    out = []
    for p in track.points:
        if p.source == "predicted" or p.frame_index in repeated:
            continue
        frame = camera_track.frame(p.frame_index)
        if frame is None:
            continue
        d, on_path = p.detection, False
        if p.source != "detected":
            near = [c for c in candidates.get(p.frame_index, []) if math.hypot(c.x - p.x, c.y - p.y) <= ON_PATH_PX]
            if not near:
                continue
            d, on_path = max(near, key=lambda c: c.confidence), True
        x, y = (d.x, d.y) if d is not None else (p.x, p.y)
        size = d.size if d is not None and d.width > 0 and d.height > 0 else None
        out.append(BallObservation(frame_index=p.frame_index, time_s=(p.frame_index - incident_frame) / fps,
                                   image=(float(x), float(y)), camera=camera_at(camera_track, frame),
                                   sigma_px=max(float(p.uncertainty_px), MIN_SIGMA_PX), size_px=size, kick=p.kick,
                                   on_path=on_path))
    return out


# --- the path ------------------------------------------------------------------


def _frame_dt(obs) -> float:
    steps = [(b.time_s - a.time_s) / (b.frame_index - a.frame_index) for a, b in zip(obs, obs[1:])
             if b.frame_index > a.frame_index]
    return float(np.median(steps)) if steps else 0.04


def path_of(inputs: BallInputs) -> PathReading | str:
    """The ball's path around the incident frame (``ball_path``), or why there is none."""
    obs = sorted(inputs.observations, key=lambda o: o.frame_index)
    seen = [Sighting(o.time_s, o.image, o.camera, o.size_px, o.kick) for o in obs]
    step = _frame_dt(obs)
    if obs and all(abs(o.time_s) > step / 2 for o in obs):
        # The tracker bridged the incident frame, but the ball is known there.
        seen.append(Sighting(0.0, inputs.image, inputs.camera, inputs.size_px))
    meetings = list(inputs.meetings)
    c = inputs.contact
    if c is not None and not any(abs(m.time_s) < step / 2 for m in meetings):
        over = image_to_world_over(inputs.camera, np.array([inputs.image], np.float64), np.array([c.pitch_m]))[0]
        if np.isfinite(over).all() and over[1] <= CONTACT_MAX_M:
            at = (float(over[0]), max(float(over[1]), BALL_RADIUS_M), float(over[2]))
            meetings.append(Meeting(0.0, c.key, c.part or BODY, at, c.spread_m))

    return read_path(seen, inputs.camera, lambda t: about(meetings, t, step), size_factor=SIZE_DEPTH_FACTOR)


# --- the reading --------------------------------------------------------------


def _v3(v) -> tuple[float, float, float]:
    return tuple(round(float(x), 4) for x in np.asarray(v, np.float64).reshape(3))  # type: ignore[return-value]


def _on_ray(camera: Camera, image, height: float) -> np.ndarray | None:
    p = image_to_world_at_height(camera, np.array([image], np.float64), height)[0]
    return p if np.isfinite(p).all() else None


def size_depth_m(camera: Camera, size_px: float, factor: float | None = None) -> float:
    """Distance along the optical axis that the ball's apparent diameter gives."""
    return (SIZE_DEPTH_FACTOR if factor is None else factor) * camera.focal_px * BALL_DIAMETER_M / size_px


def _at_depth(camera: Camera, image, depth: float) -> np.ndarray:
    ray = image_rays(camera, np.array([image], np.float64))[0]
    return camera.centre + ray * depth / float(ray @ camera.rotation[2])


def size_hypothesis(camera: Camera, image, size_px: float) -> BallHypothesis:
    """The height the apparent size gives in one frame, and its spread."""
    depth = size_depth_m(camera, size_px)
    p = _at_depth(camera, image, depth)
    lo, hi = (float(_at_depth(camera, image, depth * math.exp(k * SIZE_LOG_SIGMA))[1]) for k in (1, -1))
    ground = _on_ray(camera, image, BALL_RADIUS_M)
    tail = ""
    if ground is not None:
        tail = f"; on the pitch it would be {float(camera.rotation[2] @ (ground - camera.centre)):.0f} m"
    return BallHypothesis(kind="size", height_m=round(float(p[1]), 3), sigma_m=round(abs(hi - lo) / 2, 3),
                          position_m=_v3(p), detail=f"{size_px:.1f} px across: {depth:.0f} m from the camera{tail}.")


def contact_hypothesis(camera: Camera, image, contact: BallContact) -> BallHypothesis:
    """The ball where its ray passes over the person it is on, and how much
    their ground position's error and reach move that height."""
    pitch = np.asarray(contact.pitch_m, np.float64)
    toward = pitch - camera.centre[[0, 2]]
    toward /= max(float(np.linalg.norm(toward)), 1e-9)
    heights = []
    for k in (0.0, 1.0, -1.0):
        q = pitch + k * contact.spread_m * toward
        heights.append(float(image_to_world_over(camera, np.array([image], np.float64), q[None])[0][1]))
    h = max(heights[0], BALL_RADIUS_M)
    sigma = abs(heights[1] - heights[2]) / 2
    p = _on_ray(camera, image, h)
    return BallHypothesis(kind="contact", height_m=round(h, 3), sigma_m=round(sigma, 3),
                          position_m=_v3(p) if p is not None else None, key=contact.key,
                          detail=f"On {contact.key} at the incident frame: its ray passes over them {heights[0]:.2f} m up.")


def _off(height: float) -> bool:
    return height - BALL_RADIUS_M >= AIRBORNE_MIN_M


def _rms(chain: Chain) -> tuple[float, int]:
    """The detections' RMS distance from the path without its outliers (px), and how many those are."""
    limit = 6.0
    inside = chain.error_px[chain.error_px <= limit]
    return (float(np.sqrt(np.mean(inside ** 2))) if len(inside) else math.inf), int((chain.error_px > limit).sum())


def _path_hypothesis(chain: Chain, chance: float, camera: Camera, image) -> BallHypothesis:
    h, sigma = chain.height()
    p = _on_ray(camera, image, max(h, BALL_RADIUS_M))
    rms, outliers = _rms(chain)
    return BallHypothesis(
        kind="ballistic" if _off(h) else "rolling", height_m=round(h, 3), sigma_m=round(sigma, 3),
        position_m=_v3(p) if p is not None else None,
        detail=(f"{chain.label.capitalize()}, through {len(chain.error_px)} detections: {rms:.1f} px RMS"
                + (f", {outliers} outliers" if outliers else "") + f"; {'off' if _off(h) else 'on'} the pitch {chance:.0%}."))


def _trajectory(chain: Chain, reading: PathReading, observations) -> BallTrajectory:
    """The path at every frame from its first detection to its last, the
    incident frame included."""
    obs = sorted((o for o in observations if abs(o.time_s) <= WINDOW_S + 1e-9), key=lambda o: o.frame_index)
    dt = _frame_dt(obs)
    incident = obs[0].frame_index - round(obs[0].time_s / dt)
    error = {round(s.time_s / dt): float(e) for s, e in zip(reading.sightings, chain.error_px)}
    frames = range(min(obs[0].frame_index, incident), max(obs[-1].frame_index, incident) + 1)
    places = chain.positions([(f - incident) * dt for f in frames])
    points = [BallPathPoint(frame_index=f, time_s=round((f - incident) * dt, 4), position_m=_v3(p),
                            observed=(f - incident) in error,
                            error_px=round(error[f - incident], 2) if (f - incident) in error else None)
              for f, p in zip(frames, places)]
    now, soon = chain.positions([0.0, 0.02])
    velocity = (soon - now) / 0.02
    rms, outliers = _rms(chain)
    played = min((c.time_s for c in chain.changes), key=abs, default=None)
    odds = 2 * math.log(max(reading.off_pitch, 1e-12) / max(1 - reading.off_pitch, 1e-12))
    return BallTrajectory(
        model="ballistic" if FLY in chain.pieces else "rolling", pieces=list(chain.pieces),
        break_s=round(played, 4) if played is not None else None,
        changes=[BallChange(time_s=round(c.time_s, 4), kind=c.kind, key=c.meeting.key if c.meeting else None,
                            part=c.meeting.part if c.meeting else None) for c in chain.changes],
        frames=(points[0].frame_index, points[-1].frame_index), observations=len(chain.error_px), rms_px=round(rms, 2),
        outliers=outliers, flight_evidence=round(max(-MOST_EVIDENCE, min(MOST_EVIDENCE, odds)), 2),
        position_m=_v3(now), velocity_m_s=_v3(velocity), speed_m_s=round(float(np.linalg.norm(velocity)), 2), path=points)


def reconstruct_ball(inputs: BallInputs) -> BallReconstruction:
    """The ball's centre in 3D (see the module docstring)."""
    camera, image = inputs.camera, inputs.image
    notes = list(inputs.notes)
    hypotheses: list[BallHypothesis] = []
    ground = _on_ray(camera, image, BALL_RADIUS_M)
    hypotheses.append(BallHypothesis(
        kind="ground_plane", height_m=BALL_RADIUS_M, sigma_m=0.0, position_m=_v3(ground) if ground is not None else None,
        detail="On the pitch: its centre is the ball's radius up." if ground is not None
        else "Its ray never comes down to the pitch in front of the camera."))
    if inputs.size_px is not None and inputs.size_px > 0:
        hypotheses.append(size_hypothesis(camera, image, inputs.size_px))
    contact = None
    if inputs.contact is not None:
        contact = contact_hypothesis(camera, image, inputs.contact)
        hypotheses.append(contact)
    state: BallState = "unknown"
    height, sigma = BALL_RADIUS_M, None
    method: BallMethod = "ground_plane"
    trajectory = None
    path_decided = False
    alternatives: list[BallAlternative] = []
    off_pitch = None
    if inputs.observations:
        reading = inputs.path if inputs.path is not None else path_of(inputs)
        if isinstance(reading, str):
            notes.append(reading)
        else:
            flies = reading.off_pitch >= 0.5
            best = {side: next((c for c in reading.chains if _off(c.height()[0]) is side), None) for side in (False, True)}
            for side in (False, True):
                if best[side] is not None:
                    chance = reading.off_pitch if side else 1 - reading.off_pitch
                    hypotheses.append(_path_hypothesis(best[side], chance, camera, image))
            chosen = best[flies] or reading.best
            trajectory = _trajectory(chosen, reading, inputs.observations)
            if trajectory.rms_px > MAX_RMS_PX or trajectory.outliers > MOST_OUTLIERS * trajectory.observations:
                notes.append(f"No path fits the detections well ({trajectory.outliers} of {trajectory.observations} are "
                             "off the best one): a wrong detection, or a ball in someone's hands.")
            else:
                path_decided, off_pitch = True, reading.off_pitch
                alternatives = [BallAlternative(height_m=round(h, 3), sigma_m=round(sd, 3), probability=round(p, 3))
                                for h, sd, p in reading.alternatives]
                if flies:
                    state, height, sigma, method = "airborne", reading.height_m, reading.sigma_m, "trajectory"
                else:
                    state = "ground"
    if not path_decided and contact is not None and contact.height_m is not None:
        # No path to read: the player it is on says how high it is, unless
        # the ball on the pitch would be within their reach too.
        h, sh = contact.height_m, contact.sigma_m or 0.0
        gap = (math.inf if ground is None else
               float(np.hypot(*(ground[[0, 2]] - np.asarray(inputs.contact.pitch_m)))))
        above = inputs.contact.part in ("head", "chest", "thigh")
        if ((above or gap > CONTACT_GROUND_SIGMAS * inputs.contact.spread_m) and h <= CONTACT_MAX_M
                and h - BALL_RADIUS_M >= max(AIRBORNE_MIN_M, AIRBORNE_SIGMAS * sh)):
            state, height, sigma, method = "airborne", h, sh, "contact"
        else:
            state = "ground"
            if h > CONTACT_MAX_M:
                notes.append(f"Over {inputs.contact.key} its ray is {h:.1f} m up, higher than a player reaches: "
                             "it is not on them.")
    elif not path_decided:
        notes.append("Nothing measured its height: assumed on the pitch." if inputs.observations or notes
                     else "No neighbouring frames: the ball is assumed on the pitch.")
    if ground is None and state != "airborne":
        notes.append("Its ray never meets the pitch: set its height.")
    automatic = (state, height, sigma)
    if inputs.manual_under_pitch_m is not None:
        p = image_to_world_over(camera, np.array([image], np.float64), np.array([inputs.manual_under_pitch_m]))[0]
        if np.isfinite(p).all() and p[1] >= 0:
            method, height, sigma = "manual_point_under", float(p[1]), None
            state = "airborne" if height - BALL_RADIUS_M >= AIRBORNE_MIN_M else "ground"
        else:
            notes.append("The point clicked under the ball is not below its ray: ignored.")
    elif inputs.manual_height_m is not None:
        method, height, sigma = "manual", float(inputs.manual_height_m), None
        state = "airborne" if height - BALL_RADIUS_M >= AIRBORNE_MIN_M else "ground"
    return BallReconstruction(
        state=state, method=method, height_m=round(height, 3), sigma_m=None if sigma is None else round(sigma, 3),
        automatic_state=automatic[0], automatic_height_m=round(automatic[1], 3),
        automatic_sigma_m=None if automatic[2] is None else round(automatic[2], 3),
        off_pitch=None if off_pitch is None else round(off_pitch, 3), alternatives=alternatives, hypotheses=hypotheses,
        trajectory=trajectory, notes=notes)


__all__ = ["BallContact", "BallInputs", "BallObservation", "contact_from", "contact_hypothesis",
           "observations_from_track", "path_of", "reconstruct_ball", "size_depth_m", "size_hypothesis"]

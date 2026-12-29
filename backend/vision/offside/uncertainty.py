"""How far wrong the margin can be: every error source, one sigma at a time.

The margin is a difference of two positions along the attack, and most
errors move both. So errors are not added per person: each one is a
**perturbation**, a shift (m along the attack) of everyone and everything
it moves together, and the whole calculation is made again under it
(``propagate``): the opponents are ranked again, the ball and the
second-last opponent compared again. What the margin does is that error's
effect. A calibration error that slides the whole pitch cancels; two
defenders within their errors of each other can change places.

========================  ====================================================
``pitch_calibration``     The calibrated camera's own errors, on the ground:
                          its covariance, one independent direction at a time
``camera_model``          The same errors for points above the ground (a head
                          is not where a foot is under a wrong camera)
``player_localization``   Where each person stands
``pose_estimation``       Where the body part is, from where they stand
``ball_localization``     The ball's pixel and its height
``contact_time``          Everyone moving while the ball is being played
========================  ====================================================

The effects are combined as independent (the root of the summed squares),
which is right for errors of different origin; a source's own
perturbations are independent by construction. Each constant below says
whether it was measured (docs/experiments/offside-analysis.md) or assumed.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Literal

import numpy as np

from ..calibration.camera_model.camera import Camera
from ..calibration.camera_model.pose import perturbed
from ..calibration.camera_model.refine import CAMERA_PARAMETERS
from ..ground_positions.projection import GroundProjector
from ..selection.models import Point2, ScenePerson
from ..world.models import WorldCamera, WorldObject
from .models import BallPosition, EligiblePoint, ErrorSource, GeometrySource, Vector3

#: The step (sigmas) the camera's errors are measured over.
CAMERA_STEP = 0.05


def camera_variants(camera: Camera, parameters: Sequence[str], covariance: Sequence[Sequence[float]],
                    sigmas: float = 1.0) -> list[tuple[Camera, Camera]]:
    """The camera ``sigmas`` either way along each independent direction of
    its covariance (its eigenvectors). ``parameters`` names the rows
    (``camera_model.models.CameraUncertainty``)."""
    names = [n for n in (*CAMERA_PARAMETERS, "lens_k") if n in parameters]
    at = [list(parameters).index(n) for n in names]
    cov = np.asarray(covariance, np.float64)[np.ix_(at, at)]
    if not np.isfinite(cov).all():
        return []
    values, vectors = np.linalg.eigh((cov + cov.T) / 2)

    def moved(step: np.ndarray) -> Camera:
        by = dict(zip(names, step))
        x = np.array([by.get(n, 0.0) for n in CAMERA_PARAMETERS])
        c = perturbed(camera, x, camera.focal_px, camera.centre, camera.rotation)
        return Camera(c.focal_px, c.rotation, c.centre, c.width, c.height, camera.lens_k + by.get("lens_k", 0.0))

    return [(moved(sigmas * math.sqrt(w) * v), moved(-sigmas * math.sqrt(w) * v))
            for w, v in zip(values, vectors.T) if w > 0]


def camera_shift(camera: Camera, other: Camera, world: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """How far along world ``x`` points move when what ``camera`` sees is put
    on the pitch through ``other`` instead: the shift of the ground under
    each point, and what its height adds to that."""
    p = np.asarray(world, np.float64).reshape(-1, 3)
    ground = p * [1.0, 0.0, 1.0]
    on_ground = other.to_plane(camera.project(ground)[0], 0.0)[:, 0] - p[:, 0]
    at_height = other.to_plane(camera.project(p)[0], p[:, 1])[:, 0] - p[:, 0]
    return on_ground, at_height - on_ground


def camera_modes(camera: Camera, parameters: Sequence[str], covariance: Sequence[Sequence[float]],
                 world: np.ndarray) -> list[tuple[np.ndarray, np.ndarray]]:
    """:func:`camera_shift` at one sigma of each independent camera error.
    Measured over a small step and scaled up: a whole sigma of a badly known
    camera can put the pitch above its horizon."""
    out = []
    for plus, minus in camera_variants(camera, parameters, covariance, CAMERA_STEP):
        up, down = camera_shift(camera, plus, world), camera_shift(camera, minus, world)
        out.append(((up[0] - down[0]) / (2 * CAMERA_STEP), (up[1] - down[1]) / (2 * CAMERA_STEP)))
    return out


# --- the size of each error ---------------------------------------------------------

#: The covariance of an automatic calibration's camera is scaled by this
#: (in sigmas). Measured on 173 annotated frames, two people within 5 m of
#: each other across the pitch: ``evaluation offside-errors calibration``.
CALIBRATION_SCALE = 1.3
#: The same once the user has seen that its lines sit on the painted ones: the
#: 204 of 348 such frames where they are within 2 px (at 960 wide) of the
#: annotated ones. With it the 95% range holds 96 to 97% of them.
CONFIRMED_SCALE = 1.1
#: An automatic calibration's error where no usable covariance says more: a
#: turn of every line across the pitch (m along it per metre across), and
#: what a point's height adds (m per metre up). From the same measurement.
TYPICAL_TURN = 0.0045
TYPICAL_PER_HEIGHT = 0.027
#: Everyone's own error (m) when the camera's errors have no finite effect:
#: the one such frame of the benchmark was 8 m out for people side by side.
UNKNOWN_PLACE_M = 10.0

#: One sigma (m) for a person whose position came with none (a box bottom
#: or a click): that of a ground position whose feet are hidden.
DEFAULT_SIGMA_M = 0.5
#: One sigma (m) for a person with no body: a head, torso or leading foot
#: can be this far ahead of where they stand. Assumed.
REACH_SIGMA_M = 0.5
#: A body part's error across the view, as a share of the person's stature,
#: by the reconstruction's confidence in it: the median error of projected
#: landmarks against hand labels (30 people, body-confidence.md: 2.7%, 4.3%
#: and 5.9%), over 1.18, the median of a two-way Gaussian's distance.
POSE_SHARE = {"high": 0.023, "medium": 0.036, "low": 0.050}
#: The same along the view, which one camera hardly sees, against the error
#: across it. Assumed: nothing here measures depth.
POSE_DEPTH_FACTOR = 2.0
#: The confidence a point marked on the frame counts as, and the stature
#: (m) of someone marked without a body. Assumed.
MARKED_LEVEL = "medium"
MARKED_STATURE_M = 1.8
#: Landmarks are inside the body; its surface is about this much further (m).
SURFACE_SIGMA_M = 0.08

#: The ball's centre, each way, at 1080 lines: 1.9 px median distance on
#: held-out detections (ball-tracking.md), over 1.18.
BALL_SIGMA_PX = 1.6
#: The ball's height (m) when its reading has no error of its own: called on
#: the pitch, where nothing says more (``ball_height`` does), set by hand, or
#: not known at all. Assumed.
BALL_HEIGHT_SIGMA_M = {"ground": 0.15, "manual": 0.3, "unknown": 0.5}

#: The moment of contact, in frames. It falls anywhere between two frames
#: (a uniform error: 1 / sqrt(12)), and the frame chosen may be a
#: neighbour: assumed half a frame for a person's choice; 0.67 for the pass
#: detector's (20 of 31 exact, 10 one off, 1 two off: pass-detection.md).
BETWEEN_FRAMES = 1 / math.sqrt(12)
CHOSEN_FRAMES = 0.5
SUGGESTED_FRAMES = 0.67
#: How fast (m/s) a person moves along the pitch, relative to the others,
#: when no track says. Measured: 1.9 for 152 tracked people at 11 incidents.
PERSON_SPEED_M_S = 2.0
#: The same for a ball being played, before and after the contact. Assumed.
BALL_SPEED_M_S = 8.0
#: A ball path further than this from its detections (px RMS) says nothing
#: of its speed: good ones are within 1 to 3.
BALL_PATH_RMS_PX = 5.0

#: Half-width of the 95% range, in sigmas.
RANGE_SIGMAS = 1.96
BALL_KEY = "ball"
#: The boundary itself, where the user put it with nothing to compare it with.
LINE_KEY = "line"


@dataclass(frozen=True)
class ErrorInputs:
    """What is known about one incident's errors, beyond its scene."""

    #: The calibration (its full camera when it has one).
    projector: GroundProjector | None = None
    #: The camera's covariance and the names of its rows.
    camera_parameters: Sequence[str] = ()
    camera_covariance: Sequence[Sequence[float]] = ()
    #: An automatic calibration: the kind the covariance was checked on.
    calibrated_automatically: bool = True
    #: Seconds between the video's frames.
    frame_interval_s: float = 0.04
    #: The frame is the pass detector's suggestion, kept as it was.
    suggested_frame: bool = False
    #: How far (frames, one sigma) the ball may be played from the frame, where
    #: it seems to be touched at another one and the user has not said that
    #: theirs is right.
    other_frame: float = 0.0
    #: How well (px, one sigma each way) the ball track knows where the ball is,
    #: while nobody has said that it is there. ``None``: seen as usual.
    ball_px: float | None = None
    #: The user confirmed that the pitch's lines sit on the painted ones.
    pitch_confirmed: bool = False
    #: The pitch as its own lines put it, where the camera everyone is placed
    #: through does not follow them.
    own_lines: GroundProjector | None = None
    #: People's speed along world ``x`` at the moment analysed (m/s), by key,
    #: for those with a track (``motion``).
    speeds: Mapping[str, float] = field(default_factory=dict)
    #: What is known against the calibration, beyond its errors (``doubts``):
    #: marks placed by hand that nothing checks, or that disagree; or an
    #: automatic one with a low rating, or made from next to no markings.
    pitch: Literal["unchecked", "poor", "thin", "low", "apart"] | None = None


@dataclass(frozen=True)
class Perturbation:
    """One error at one sigma: how far (m along the attack) it moves each
    person's deciding point, and the ball. Those not named do not move."""

    source: ErrorSource
    shifts: Mapping[str, float]


def position_sigma(person: ScenePerson, placed: WorldObject) -> float:
    """One sigma (m), along the pitch, of where a person stands."""
    if person.covariance_m2 is not None:
        sigma = math.sqrt(max(person.covariance_m2[0][0], 0.0))
    elif placed.uncertainty_m is not None:
        sigma = placed.uncertainty_m
    else:
        sigma = DEFAULT_SIGMA_M
    if placed.body is None:
        return sigma
    # The body's place and the feet the frame shows are two readings of one thing.
    return max(sigma, _offset_along(placed))


def _offset_along(person: WorldObject) -> float:
    """How far along the pitch a body stands from the feet the frame shows."""
    used = [(f.contact_pitch_m[0], f.position_m[0]) for f in person.feet if f.used and f.contact_pitch_m is not None]
    if used:
        return abs(float(np.mean([seen - placed for seen, placed in used])))
    target = person.alignment.target_pitch_m
    return abs(target[0] - person.position_m[0]) if target is not None else 0.0


def pose_sigma(placed: WorldObject, geometry: GeometrySource, point: EligiblePoint, camera: WorldCamera | None) -> float:
    """One sigma (m), along the pitch, of a body part's place from where the
    person stands. The error across the view was measured; along the view it
    is larger, so it counts more the more the camera looks along the pitch."""
    marked = point.origin == "marked"
    if not marked and (geometry == "ground" or placed.body is None):
        return REACH_SIGMA_M
    level = MARKED_LEVEL if marked else point.confidence or "medium"
    across = POSE_SHARE[level] * (placed.body.stature_m if placed.body is not None else MARKED_STATURE_M)
    along_view = 1.0
    if camera is not None:
        dx, dz = point.world_m[0] - camera.position_m[0], point.world_m[2] - camera.position_m[2]
        along_view = abs(dx) / max(math.hypot(dx, dz), 1e-9)
    sigma = across * math.sqrt(1 - along_view ** 2 + (POSE_DEPTH_FACTOR * along_view) ** 2)
    return math.hypot(sigma, SURFACE_SIGMA_M) if geometry == "joints" and not marked else sigma


def contact_sigma_frames(suggested: bool, other: float = 0.0) -> float:
    return math.hypot(BETWEEN_FRAMES, SUGGESTED_FRAMES if suggested else CHOSEN_FRAMES, other)


def ball_sigma_px(height: int, tracked: float | None = None) -> float:
    """The ball's pixel error, in a frame this high; ``tracked``: the ball
    track's own (``ErrorInputs.ball_px``)."""
    return max(BALL_SIGMA_PX * height / 1080, tracked or 0.0)


# --- the perturbations --------------------------------------------------------------


def calibration_errors(points: Mapping[str, Vector3], errors: ErrorInputs, sign: int) -> list[Perturbation]:
    """The calibration's errors, each moving every point at once."""
    keys = list(points)
    world = np.array([points[k] for k in keys], np.float64).reshape(-1, 3)
    camera = errors.projector.camera if errors.projector is not None else None
    out: list[Perturbation] = []

    def add(source: ErrorSource, shift: np.ndarray) -> None:
        out.append(Perturbation(source, dict(zip(keys, (sign * shift).tolist()))))

    modes = []
    if camera is not None and len(errors.camera_covariance):
        modes = camera_modes(camera, errors.camera_parameters, errors.camera_covariance, world)
    usable = [m for m in modes if np.isfinite(m).all()]
    # Measured on automatic calibrations only.
    scale = CONFIRMED_SCALE if errors.pitch_confirmed and errors.calibrated_automatically else CALIBRATION_SCALE
    for ground, height in usable:
        add("pitch_calibration", scale * ground)
        add("camera_model", scale * height)
    if camera is not None and errors.own_lines is not None and keys:
        # One of the two is wrong, by as much as they differ. The drawn lines are
        # the pitch's own, so confirming them does not make this any smaller.
        ground = world * [1.0, 0.0, 1.0]
        shift = errors.own_lines.to_pitch(camera.project(ground)[0])[:, 0] - ground[:, 0]
        add("pitch_calibration", np.where(np.isfinite(shift), shift, UNKNOWN_PLACE_M))
    if len(usable) < len(modes):
        # A camera whose own errors cannot be followed onto the pitch: a
        # calibration that failed, not one of the usual kind. Nobody's place is known.
        out += [Perturbation("pitch_calibration", {k: UNKNOWN_PLACE_M}) for k in keys]
    if not usable or not errors.calibrated_automatically:
        # Hand-placed points: their covariance counts the clicks' noise only.
        add("pitch_calibration", TYPICAL_TURN * world[:, 2])
        add("camera_model", TYPICAL_PER_HEIGHT * world[:, 1])
    return out


def ball_errors(ball: BallPosition, image: Point2 | None, errors: ErrorInputs) -> list[Perturbation]:
    """The ball's own: its height, which slides it along the camera's ray,
    and its pixel."""
    out = []
    projector = errors.projector
    if ball.sigma_m is not None:
        out.append(ball.sigma_m)
    elif projector is not None and projector.camera is not None:
        cx, cy, _ = projector.camera.centre
        x, y, _ = ball.world_m
        kind = "manual" if ball.method in ("manual", "manual_point_under") else ball.state or "unknown"
        sigma = BALL_HEIGHT_SIGMA_M.get(kind, BALL_HEIGHT_SIGMA_M["unknown"])
        if ball.height_doubt_m is not None:
            sigma = ball.height_doubt_m
        if cy - y > 1e-6:
            out.append(abs((x - cx) / (cy - y)) * sigma)
    if projector is not None and image is not None:
        step = ball_sigma_px(projector.height, errors.ball_px)
        for d in ([step, 0.0], [0.0, step]):
            ends = projector.to_pitch(np.array([np.add(image, d), np.subtract(image, d)]), ball.height_m)
            out.append(abs(float(ends[0, 0] - ends[1, 0])) / 2)
    return [Perturbation("ball_localization", {BALL_KEY: s}) for s in out if math.isfinite(s)]


def contact_errors(keys: Sequence[str], ball_speed: float | None, errors: ErrorInputs, sign: int) -> list[Perturbation]:
    """The contact earlier or later: everyone whose motion is known moves
    together, the others each on their own at a usual speed."""
    dt = contact_sigma_frames(errors.suggested_frame, errors.other_frame) * errors.frame_interval_s
    known = {k: sign * errors.speeds[k] * dt for k in keys if k in errors.speeds}
    if ball_speed is not None:
        known[BALL_KEY] = sign * ball_speed * dt
    out = [Perturbation("contact_time", known)] if known else []
    out += [Perturbation("contact_time", {k: PERSON_SPEED_M_S * dt}) for k in keys if k not in errors.speeds]
    if ball_speed is None:
        out.append(Perturbation("contact_time", {BALL_KEY: BALL_SPEED_M_S * dt}))
    return out


def propagate(margin: Callable[[Mapping[str, float]], float],
              perturbations: Sequence[Perturbation]) -> dict[ErrorSource, float]:
    """One sigma of the margin from each source: the calculation made again
    with every perturbation, one way and the other. ``margin`` gives the
    margin when people and the ball are moved by the shifts it is given."""
    at = margin({})
    variance: dict[ErrorSource, float] = {}
    for p in perturbations:
        up = margin(p.shifts) - at
        down = margin({k: -v for k, v in p.shifts.items()}) - at
        variance[p.source] = variance.get(p.source, 0.0) + (up ** 2 + down ** 2) / 2
    return {source: math.sqrt(v) for source, v in variance.items()}

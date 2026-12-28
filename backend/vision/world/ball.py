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
  through its own frame's camera (the camera track). The incident frame is
  the moment the ball is played, so the path may break there (within
  ``BREAK_FRAMES``; or at a kick the tracker found): before and after,
  each side is either **rolling** on the pitch or in **ballistic** free
  flight (gravity and air drag, plus a constant horizontal acceleration
  for friction and the rest), and the ball's position is continuous across the break.
  Every combination is fitted to the detections' pixels and sizes and the
  best is chosen by BIC; flight must beat rolling by ``FLIGHT_BIC``.
  Gravity is what makes the height measurable: a path of known downward
  acceleration has one scale along the rays, which a path in straight
  lines would leave free.
- **contact**: the incident frame is the moment the ball is played, so
  the ball touches a player then. When its pixel is on a person
  (``contact_from``: inside their box), it is where its ray passes over
  that person's ground projection, give or take their body's reach
  (``CONTACT_REACH_M``). A header puts it at head height, a pass at the
  feet on the pitch. The path's position at the incident frame is tied to
  that point too, which fixes the depth along the rays that a far camera
  and a small ball leave loose. Without a path, the contact reading alone
  is used.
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
from dataclasses import dataclass, field
from itertools import product

import numpy as np
from scipy.optimize import least_squares

from backend.vision.calibration.camera_model.camera import Camera
from backend.vision.calibration.hybrid_calibration.lens import undistort

from .frames import image_rays, image_to_world_at_height, image_to_world_over
from .models import (
    BALL_DIAMETER_M,
    BALL_RADIUS_M,
    BallHypothesis,
    BallMethod,
    BallPathPoint,
    BallReconstruction,
    BallState,
    BallTrajectory,
)

GRAVITY_M_S2 = 9.81
#: Detections this far (s) either side of the incident frame are fitted:
#: long enough for gravity to bend a path by metres, short enough that
#: drag is near constant and a bounce is less likely.
WINDOW_S = 0.8
#: The path may break (the pass) this many frames either side of the
#: incident frame.
BREAK_FRAMES = 2
#: A side of the break needs this many detections to be fitted; the path
#: as a whole needs ``MIN_OBSERVATIONS`` over ``MIN_SPAN_S``.
MIN_SIDE = 4
MIN_OBSERVATIONS = 6
MIN_SPAN_S = 0.2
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
#: The tracker's figure for a detected point (about 3.5 px on the saved
#: incidents) is its error against the truth, the camera track's included;
#: the detections scatter about a smooth path far less (1.1 px on the saved
#: incidents' best paths). So the paths are compared at the noise the best
#: of them leaves (``noise_scale``), never below this (px).
MIN_NOISE_PX = 0.75
#: Air drag, ``a = -k |v| v``: ``k = rho Cd A / 2m`` with air at 1.2 kg/m³, a
#: size 5 ball's 0.038 m² and 0.43 kg, and ``Cd`` 0.25-0.45 (fast to slow):
#: 0.013-0.024 1/m. Physics, not measured here. It is worked out from each
#: piece's velocity at the break and held over the piece.
DRAG_PER_M = 0.015
#: One-sigma prior on the horizontal acceleration beyond that (m/s²):
#: rolling friction, drag's spread, spin.
ACCEL_SIGMA_M_S2 = 4.0
#: Faster than this (m/s) is penalised as one sigma per ``SPEED_SIGMA``:
#: the hardest shots are about 35 m/s.
MAX_SPEED_M_S = 40.0
SPEED_SIGMA_M_S = 2.0
#: A ballistic path under the pitch is penalised as one sigma per this (m).
UNDERGROUND_SIGMA_M = 0.02
#: A detection this many sigmas off the fit is an outlier.
OUTLIER_SIGMAS = 4.0
#: Choices, not measurements (docs/experiments/world-objects.md): flight
#: needs a BIC this much better than rolling (``strong`` on Kass and
#: Raftery's scale) and a height this far above the radius (m, and sigmas).
FLIGHT_BIC = 10.0
AIRBORNE_MIN_M = 0.15
AIRBORNE_SIGMAS = 2.0
#: A path's height sigma (from its fit's covariance) times this: the fit
#: leaves out how drag and spin vary, so its own figure is too small (77%
#: of synthetic flights within two of them; 95% with this factor, chosen on
#: seed 0 of ``evaluation ball-height synthetic`` and checked on seed 1).
SIGMA_INFLATION = 1.25
#: The chosen path is not trusted when its RMS is above this (px).
MAX_RMS_PX = 8.0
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

    @property
    def spread_m(self) -> float:
        """One sigma of where the ball is horizontally: their ground
        position's error and their reach."""
        return math.hypot(self.sigma_m or 0.3, CONTACT_REACH_M)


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


# --- paths --------------------------------------------------------------------

ROLLING, BALLISTIC = "rolling", "ballistic"


@dataclass(frozen=True)
class _Path:
    """One or two pieces of path, joined at ``t_break`` (s): before it the
    first, from it on the second. Parameters: the position at the break
    (``x, z``, and ``y`` when every piece flies; else ``y`` is the radius),
    then per piece its velocity at the break (``vx, vz``, or ``vx, vy, vz``
    in flight) and its horizontal acceleration (``ax, az``)."""

    kinds: tuple[str, ...]
    t_break: float = 0.0

    @property
    def free_height(self) -> bool:
        return all(k == BALLISTIC for k in self.kinds)

    @property
    def flies(self) -> bool:
        return BALLISTIC in self.kinds

    @property
    def offsets(self) -> list[int]:
        o = 3 if self.free_height else 2
        out = []
        for k in self.kinds:
            out.append(o)
            o += 5 if k == BALLISTIC else 4
        return out

    @property
    def size(self) -> int:
        return self.offsets[-1] + (5 if self.kinds[-1] == BALLISTIC else 4)

    @property
    def label(self) -> str:
        return " then ".join(self.kinds)

    def piece(self, t: np.ndarray) -> np.ndarray:
        t = np.asarray(t, np.float64)
        if len(self.kinds) == 1:
            return np.zeros(len(t), int)
        return (t >= self.t_break - 1e-9).astype(int)

    def design(self, t) -> tuple[np.ndarray, np.ndarray]:
        """``p(t) = A(t) theta + b(t)``: ``A`` is ``(N, 3, k)``, ``b`` ``(N, 3)``."""
        t = np.atleast_1d(np.asarray(t, np.float64))
        n = len(t)
        a = np.zeros((n, 3, self.size))
        b = np.zeros((n, 3))
        a[:, 0, 0] = 1.0
        if self.free_height:
            a[:, 1, 1] = 1.0
            a[:, 2, 2] = 1.0
        else:
            a[:, 2, 1] = 1.0
            b[:, 1] = BALL_RADIUS_M
        tau = t - self.t_break
        half = 0.5 * tau**2
        pieces = self.piece(t)
        for j, (kind, o) in enumerate(zip(self.kinds, self.offsets)):
            i = pieces == j
            if kind == BALLISTIC:
                a[i, 0, o], a[i, 1, o + 1], a[i, 2, o + 2] = tau[i], tau[i], tau[i]
                a[i, 0, o + 3], a[i, 2, o + 4] = half[i], half[i]
                b[i, 1] -= GRAVITY_M_S2 * half[i]
            else:
                a[i, 0, o], a[i, 2, o + 1] = tau[i], tau[i]
                a[i, 0, o + 2], a[i, 2, o + 3] = half[i], half[i]
        return a, b

    def break_velocities(self, theta: np.ndarray) -> np.ndarray:
        """Each piece's velocity at the break, ``(pieces, 3)``."""
        out = np.zeros((len(self.kinds), 3))
        for j, (kind, o) in enumerate(zip(self.kinds, self.offsets)):
            out[j] = theta[o:o + 3] if kind == BALLISTIC else (theta[o], 0.0, theta[o + 1])
        return out

    def drag(self, theta: np.ndarray) -> np.ndarray:
        """Each piece's drag (m/s²), from its velocity at the break."""
        v = self.break_velocities(theta)
        return -DRAG_PER_M * np.linalg.norm(v, axis=1, keepdims=True) * v

    def positions(self, theta: np.ndarray, t) -> np.ndarray:
        t = np.atleast_1d(np.asarray(t, np.float64))
        a, b = self.design(t)
        tau = t - self.t_break
        return a @ theta + b + 0.5 * tau[:, None] ** 2 * self.drag(theta)[self.piece(t)]

    def velocity(self, theta: np.ndarray, t: float) -> np.ndarray:
        j = int(self.piece(np.array([t]))[0])
        o, tau = self.offsets[j], t - self.t_break
        if self.kinds[j] == BALLISTIC:
            v = np.array([theta[o] + theta[o + 3] * tau, theta[o + 1] - GRAVITY_M_S2 * tau,
                          theta[o + 2] + theta[o + 4] * tau])
        else:
            v = np.array([theta[o] + theta[o + 2] * tau, 0.0, theta[o + 1] + theta[o + 3] * tau])
        return v + self.drag(theta)[j] * tau

    def accel_index(self) -> list[int]:
        out = []
        for kind, o in zip(self.kinds, self.offsets):
            out += [o + 3, o + 4] if kind == BALLISTIC else [o + 2, o + 3]
        return out

    def height_gradient(self, theta: np.ndarray, t: float, eps: float = 1e-5) -> np.ndarray:
        """``d y(t) / d theta``."""
        g = np.zeros(self.size)
        for i in range(self.size):
            d = np.zeros(self.size)
            d[i] = eps
            g[i] = (self.positions(theta + d, t)[0, 1] - self.positions(theta - d, t)[0, 1]) / (2 * eps)
        return g


@dataclass
class _Stack:
    """The observations as arrays: undistorted pixels, pinhole cameras, sizes."""

    t: np.ndarray
    pixels: np.ndarray  # (N, 2) undistorted
    rotation: np.ndarray  # (N, 3, 3)
    centre: np.ndarray  # (N, 3)
    focal: np.ndarray  # (N,)
    principal: np.ndarray  # (N, 2)
    sigma: np.ndarray  # (N,)
    rays: np.ndarray  # (N, 3) world
    #: Distance along the optical axis from the apparent size (NaN: none).
    size_depth: np.ndarray  # (N,)
    #: The contact's pitch point and spread (m), when the ball is on a person.
    contact: np.ndarray | None = None
    contact_sigma: float = 1.0

    @classmethod
    def of(cls, obs: list[BallObservation], contact: BallContact | None = None) -> _Stack:
        pix = np.array([undistort(np.array([o.image]), o.camera.lens_k, o.camera.width, o.camera.height)[0]
                        for o in obs])
        return cls(t=np.array([o.time_s for o in obs]), pixels=pix,
                   rotation=np.array([o.camera.rotation for o in obs]),
                   centre=np.array([o.camera.centre for o in obs], np.float64),
                   focal=np.array([o.camera.focal_px for o in obs], np.float64),
                   principal=np.array([o.camera.principal_point for o in obs], np.float64),
                   sigma=np.array([max(o.sigma_px, MIN_SIGMA_PX) for o in obs]),
                   rays=np.array([image_rays(o.camera, np.array([o.image]))[0] for o in obs]),
                   size_depth=np.array([size_depth_m(o.camera, o.size_px) if o.size_px else np.nan for o in obs]),
                   contact=None if contact is None else np.array(contact.pitch_m, np.float64),
                   contact_sigma=contact.spread_m if contact is not None else 1.0)

    def contact_norm(self, path: _Path, theta: np.ndarray) -> np.ndarray:
        """The path's horizontal miss of the contact at the incident frame, in sigmas."""
        if self.contact is None:
            return np.zeros(0)
        p0 = path.positions(theta, 0.0)[0]
        return (p0[[0, 2]] - self.contact) / self.contact_sigma

    def project(self, world: np.ndarray) -> np.ndarray:
        cam = np.einsum("nij,nj->ni", self.rotation, world - self.centre)
        with np.errstate(divide="ignore", invalid="ignore"):
            return self.focal[:, None] * cam[:, :2] / cam[:, 2:3] + self.principal

    def depth(self, world: np.ndarray) -> np.ndarray:
        return np.einsum("nj,nj->n", self.rotation[:, 2], world - self.centre)

    @property
    def sized(self) -> np.ndarray:
        return np.isfinite(self.size_depth)


@dataclass
class _Fit:
    path: _Path
    theta: np.ndarray
    #: The residuals' Jacobian (pixels first, ``2N`` rows) and sigmas.
    jac: np.ndarray
    sigma: np.ndarray
    #: Per detection: reprojection error (px); per sized detection, the
    #: size's misfit in sigmas.
    error_px: np.ndarray
    size_norm: np.ndarray
    #: The miss of the contact at the incident frame, in sigmas (empty: none).
    contact_norm: np.ndarray = field(default_factory=lambda: np.zeros(0))
    #: Set by ``rescore``: the detections' errors in sigmas, the truncated
    #: chi-square, BIC and the parameters' covariance.
    norm: np.ndarray = field(default_factory=lambda: np.zeros(0))
    chi2: float = math.inf
    bic: float = math.inf
    cov: np.ndarray = field(default_factory=lambda: np.zeros((0, 0)))

    def rescore(self, scale: float = 1.0) -> _Fit:
        """Score the fit with every detection's sigma times ``scale``."""
        sigma = np.maximum(self.sigma * scale, MIN_NOISE_PX)
        self.norm = self.error_px / sigma
        n = len(self.error_px)
        # Truncated chi-square: an outlier costs as much as a 4-sigma miss.
        self.chi2 = float(np.minimum(self.norm**2, OUTLIER_SIGMAS**2).sum()
                          + np.minimum(self.size_norm**2, OUTLIER_SIGMAS**2).sum()
                          + (self.contact_norm**2).sum())
        data = 2 * n + len(self.size_norm) + len(self.contact_norm)
        self.bic = self.chi2 + self.path.size * math.log(data)
        jac = self.jac.copy()
        jac[: 2 * n] *= np.repeat(self.sigma / sigma, 2)[:, None]
        try:
            self.cov = np.linalg.inv(jac.T @ jac) * max(1.0, self.chi2 / max(data - self.path.size, 1))
        except np.linalg.LinAlgError:
            self.cov = np.full((self.path.size, self.path.size), np.inf)
        return self

    @property
    def inliers(self) -> np.ndarray:
        return self.norm <= OUTLIER_SIGMAS

    @property
    def rms_px(self) -> float:
        e = self.error_px[self.inliers]
        return float(np.sqrt(np.mean(e**2))) if len(e) else float("inf")

    def height(self, t: float = 0.0) -> float:
        return float(self.path.positions(self.theta, t)[0, 1])

    def height_sigma(self, t: float = 0.0) -> float:
        g = self.path.height_gradient(self.theta, t)
        if not np.abs(g).max() > 1e-9:
            return 0.0
        v = float(g @ self.cov @ g)
        return SIGMA_INFLATION * math.sqrt(v) if np.isfinite(v) and v >= 0 else float("inf")


def _algebraic(path: _Path, s: _Stack, iterations: int = 4) -> np.ndarray:
    """The path nearest the rays, a linear least-squares problem: each ray
    gives two equations (the point's offsets across it, weighted to pixels
    by focal / (depth sigma), the depth from the previous solution) and
    each size one (the depth along the optical axis)."""
    a, b = path.design(s.t)
    up = np.array([0.0, 1.0, 0.0])
    e1 = np.cross(s.rays, up)
    e1 /= np.linalg.norm(e1, axis=1, keepdims=True)
    e2 = np.cross(s.rays, e1)
    with np.errstate(divide="ignore", invalid="ignore"):
        ground = s.centre + s.rays * ((BALL_RADIUS_M - s.centre[:, 1]) / s.rays[:, 1])[:, None]
    depth = np.where(s.rays[:, 1] < 0, s.depth(ground), np.nan)
    depth = np.where(np.isfinite(depth) & (depth > 1), depth, 50.0)
    prior = np.zeros((len(path.accel_index()), path.size))
    for r, i in enumerate(path.accel_index()):
        prior[r, i] = 1.0 / ACCEL_SIGMA_M_S2
    sized = s.sized
    axis = s.rotation[:, 2]
    theta = np.zeros(path.size)
    for _ in range(iterations):
        w = s.focal / (depth * s.sigma)
        rows, rhs = [], []
        for e in (e1, e2):
            rows.append(w[:, None] * np.einsum("nj,njk->nk", e, a))
            rhs.append(-w * np.einsum("nj,nj->n", e, b - s.centre))
        if sized.any():
            ws = 1.0 / (SIZE_LOG_SIGMA * s.size_depth[sized])
            rows.append(ws[:, None] * np.einsum("nj,njk->nk", axis[sized], a[sized]))
            rhs.append(ws * (s.size_depth[sized] - np.einsum("nj,nj->n", axis[sized], b[sized] - s.centre[sized])))
        if s.contact is not None:
            a0, b0 = path.design(np.array([0.0]))
            rows.append(a0[0][[0, 2]] / s.contact_sigma)
            rhs.append((s.contact - b0[0][[0, 2]]) / s.contact_sigma)
        m = np.vstack([*rows, prior])
        y = np.concatenate([*rhs, np.zeros(len(prior))])
        theta = np.linalg.lstsq(m, y, rcond=None)[0]
        d = s.depth(a @ theta + b)
        depth = np.where(np.isfinite(d) & (d > 1), d, depth)
    return theta


def _residuals(path: _Path, s: _Stack, theta: np.ndarray) -> np.ndarray:
    p = path.positions(theta, s.t)
    r = ((s.project(p) - s.pixels) / s.sigma[:, None]).ravel()
    parts = [np.where(np.isfinite(r), r, 1e3)]
    sized = s.sized
    if sized.any():
        d = s.depth(p)[sized]
        with np.errstate(divide="ignore", invalid="ignore"):
            rs = np.log(np.maximum(d, 1e-3) / s.size_depth[sized]) / SIZE_LOG_SIGMA
        parts.append(np.where(np.isfinite(rs), rs, 1e3))
    parts.append(theta[path.accel_index()] / ACCEL_SIGMA_M_S2)
    for j in range(len(path.kinds)):
        v = path.velocity(theta, path.t_break + (1e-6 if j else -1e-6))
        parts.append(np.array([max(float(np.linalg.norm(v)) - MAX_SPEED_M_S, 0.0) / SPEED_SIGMA_M_S]))
    if path.flies:
        # Never under the pitch, over the window and at the incident frame.
        y = path.positions(theta, np.append(s.t, 0.0))[:, 1]
        parts.append(np.maximum(BALL_RADIUS_M - y, 0.0) / UNDERGROUND_SIGMA_M)
    parts.append(s.contact_norm(path, theta))
    return np.concatenate(parts)


def _fit(path: _Path, s: _Stack) -> _Fit:
    x0 = _algebraic(path, s)
    res = least_squares(lambda th: _residuals(path, s, th), x0, loss="soft_l1", f_scale=2.0, max_nfev=200 * path.size)
    theta = res.x
    p = path.positions(theta, s.t)
    err = np.linalg.norm(s.project(p) - s.pixels, axis=1)
    err = np.where(np.isfinite(err), err, 1e3)
    sized = s.sized
    size_norm = np.abs(np.log(np.maximum(s.depth(p)[sized], 1e-3) / s.size_depth[sized])) / SIZE_LOG_SIGMA
    return _Fit(path=path, theta=theta, jac=res.jac, sigma=s.sigma, error_px=err, size_norm=size_norm,
                contact_norm=s.contact_norm(path, theta)).rescore()


def noise_scale(fit: _Fit) -> float:
    """How much smaller (or larger) than the given sigmas the detections'
    scatter about a fit is: the RMS of its inlying errors over the given
    sigmas, corrected for the parameters it fitted."""
    inl = fit.inliers
    dof = 2 * int(inl.sum()) - fit.path.size
    if dof <= 0:
        return 1.0
    return float(np.sqrt((((fit.error_px / fit.sigma)[inl]) ** 2).sum() / dof))


# --- choosing the detections and the paths -------------------------------------


@dataclass
class TrajectoryResult:
    #: Every path fitted, best first; the best all-rolling one, the best
    #: with a flight, and the chosen one.
    fits: list[_Fit]
    rolling: _Fit
    flight: _Fit
    observations: list[BallObservation]
    stack: _Stack
    #: The detections' scatter about the best path, over the tracker's sigmas.
    scale: float = 1.0

    @property
    def evidence(self) -> float:
        """BIC of rolling minus the best flight: positive favours flight."""
        return self.rolling.bic - self.flight.bic

    @property
    def flies(self) -> bool:
        return self.evidence >= FLIGHT_BIC

    @property
    def chosen(self) -> _Fit:
        return self.flight if self.flies else self.rolling


def _frame_dt(obs: list[BallObservation]) -> float:
    steps = [(b.time_s - a.time_s) / (b.frame_index - a.frame_index) for a, b in zip(obs, obs[1:])
             if b.frame_index > a.frame_index]
    return float(np.median(steps)) if steps else 0.04


def window_around(observations, window_s: float = WINDOW_S) -> tuple[list[BallObservation], list[float]]:
    """The detections around the incident frame that one path (with one
    break near it) can cover: within ``window_s``, after the last kick the
    tracker found before the break zone and before the first after it.
    Returns them and the break times to try (the kicks in the zone, else
    every frame of it).

    When the tracker found a kick in the zone and one side of it has fewer
    than ``MIN_SIDE`` detections, only the other side is kept: one piece
    across a kick (a header, a pass) would be wrong, and the short side
    cannot be fitted."""
    obs = sorted((o for o in observations if abs(o.time_s) <= window_s + 1e-9), key=lambda o: o.frame_index)
    if not obs:
        return [], []
    dt = _frame_dt(obs)
    zone = BREAK_FRAMES * dt + 1e-9
    before = [o.time_s for o in obs if o.kick and o.time_s < -zone]
    after = [o.time_s for o in obs if o.kick and o.time_s > zone]
    lo = max(before) if before else -math.inf
    hi = min(after) if after else math.inf
    kept = [o for o in obs if lo <= o.time_s < hi]
    kicks = [o.time_s for o in kept if o.kick and abs(o.time_s) <= zone]
    if kicks:
        k = min(kicks, key=abs)
        before_k = [o for o in kept if o.time_s < k - 1e-9]
        after_k = [o for o in kept if o.time_s >= k - 1e-9]
        if len(before_k) < MIN_SIDE or len(after_k) < MIN_SIDE:
            return max(before_k, after_k, key=len), []
        return kept, [k]
    return kept, [i * dt for i in range(-BREAK_FRAMES, BREAK_FRAMES + 1)]


def fit_trajectory(observations, window_s: float = WINDOW_S,
                   contact: BallContact | None = None) -> TrajectoryResult | str:
    """Every path through the detections around the incident frame (see
    the module docstring), tied to the contact when there is one, or why
    none can be fitted."""
    obs, breaks = window_around(list(observations), window_s)
    if len(obs) < MIN_OBSERVATIONS:
        return (f"{len(obs)} detections of the ball around the incident frame in this shot "
                f"(at least {MIN_OBSERVATIONS} are needed).")
    if obs[-1].time_s - obs[0].time_s < MIN_SPAN_S:
        return f"The detections span {obs[-1].time_s - obs[0].time_s:.2f} s (at least {MIN_SPAN_S} s is needed)."
    s = _Stack.of(obs, contact)
    fits = [_fit(_Path((k,)), s) for k in (ROLLING, BALLISTIC)]
    # The break: where two rolling pieces fit best (cheap, and a flight's
    # height barely depends on it), when both sides have enough detections.
    usable = [b for b in breaks if (s.t < b - 1e-9).sum() >= MIN_SIDE and (s.t >= b - 1e-9).sum() >= MIN_SIDE]
    if usable:
        two = [_fit(_Path((ROLLING, ROLLING), b), s) for b in usable]
        best = min(two, key=lambda f: f.bic)
        fits.append(best)
        fits += [_fit(_Path(kinds, best.path.t_break), s)
                 for kinds in product((ROLLING, BALLISTIC), repeat=2) if kinds != (ROLLING, ROLLING)]
    # Compare at the scatter the best path leaves.
    scale = noise_scale(min(fits, key=lambda f: f.bic))
    for f in fits:
        f.rescore(scale)
    fits.sort(key=lambda f: f.bic)
    rolling = min((f for f in fits if not f.path.flies), key=lambda f: f.bic)
    flight = min((f for f in fits if f.path.flies), key=lambda f: f.bic)
    return TrajectoryResult(fits=fits, rolling=rolling, flight=flight, observations=obs, stack=s, scale=scale)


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


def _path_hypothesis(fit: _Fit, camera: Camera, image, n: int) -> BallHypothesis:
    h, sh = fit.height(), fit.height_sigma()
    p = _on_ray(camera, image, h)
    outliers = int((~fit.inliers).sum())
    return BallHypothesis(
        kind=BALLISTIC if fit.path.flies else ROLLING, height_m=round(h, 3),
        sigma_m=round(sh, 3) if math.isfinite(sh) else None, position_m=_v3(p) if p is not None else None,
        detail=(f"{fit.path.label.capitalize()} through {n} detections: {fit.rms_px:.1f} px RMS"
                + (f", {outliers} outliers" if outliers else "") + "."))


def _trajectory(fit: _Fit, s: _Stack, obs: list[BallObservation], evidence: float) -> BallTrajectory:
    """The fitted path at every frame from its first detection to its last,
    the incident frame included."""
    path, theta = fit.path, fit.theta
    frames = [o.frame_index for o in obs]
    dt = _frame_dt(obs)
    incident = frames[0] - round(float(s.t[0]) / dt)
    seen = {o.frame_index: i for i, o in enumerate(obs)}
    points = []
    for f in range(min(frames[0], incident), max(frames[-1], incident) + 1):
        i = seen.get(f)
        t = float(s.t[i]) if i is not None else (f - incident) * dt
        points.append(BallPathPoint(frame_index=f, time_s=round(t, 4), position_m=_v3(path.positions(theta, t)[0]),
                                    observed=i is not None,
                                    error_px=round(float(fit.error_px[i]), 2) if i is not None else None))
    v = path.velocity(theta, 0.0)
    return BallTrajectory(
        model=BALLISTIC if path.flies else ROLLING, pieces=list(path.kinds),
        break_s=round(path.t_break, 4) if len(path.kinds) > 1 else None,
        frames=(points[0].frame_index, points[-1].frame_index), observations=len(obs), rms_px=round(fit.rms_px, 2),
        outliers=int((~fit.inliers).sum()), flight_evidence=round(evidence, 2),
        position_m=_v3(path.positions(theta, 0.0)[0]), velocity_m_s=_v3(v),
        speed_m_s=round(float(np.linalg.norm(v)), 2), path=points)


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
    if inputs.observations:
        result = fit_trajectory(inputs.observations, contact=inputs.contact)
        if isinstance(result, str):
            notes.append(result)
        else:
            n = len(result.observations)
            hypotheses += [_path_hypothesis(result.rolling, camera, image, n),
                           _path_hypothesis(result.flight, camera, image, n)]
            chosen = result.chosen
            trajectory = _trajectory(chosen, result.stack, result.observations, result.evidence)
            h, sh = chosen.height(), chosen.height_sigma()
            if chosen.rms_px > MAX_RMS_PX:
                notes.append(f"No path fits the detections well ({chosen.rms_px:.1f} px RMS): a bounce, a "
                             "deflection or a wrong detection.")
            else:
                path_decided = True
                if result.flies and math.isfinite(sh) and h - BALL_RADIUS_M >= max(AIRBORNE_MIN_M, AIRBORNE_SIGMAS * sh):
                    state, height, sigma, method = "airborne", h, sh, "trajectory"
                else:
                    state = "ground"
                    if result.flies:
                        notes.append(f"The ball flies, but at the incident frame it is {h:.2f} ± {sh:.2f} m up: at "
                                     "the pitch.")
    if not path_decided and contact is not None and contact.height_m is not None:
        # No path to read: the player it is on says how high it is, unless
        # the ball on the pitch would be within their reach too.
        h, sh = contact.height_m, contact.sigma_m or 0.0
        gap = (math.inf if ground is None else
               float(np.hypot(*(ground[[0, 2]] - np.asarray(inputs.contact.pitch_m)))))
        if (gap > CONTACT_GROUND_SIGMAS * inputs.contact.spread_m and h <= CONTACT_MAX_M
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
        automatic_sigma_m=None if automatic[2] is None else round(automatic[2], 3), hypotheses=hypotheses,
        trajectory=trajectory, notes=notes)


__all__ = ["BallContact", "BallInputs", "BallObservation", "contact_from", "contact_hypothesis", "GRAVITY_M_S2", "TrajectoryResult", "fit_trajectory",
           "observations_from_track", "reconstruct_ball", "size_depth_m", "size_hypothesis", "window_around"]

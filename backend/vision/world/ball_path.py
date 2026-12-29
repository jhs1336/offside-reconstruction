"""The ball's path through several touches and bounces, with the players it meets.

One camera sees only the ray the ball is on. What fixes its height is what a ball
can do between the frames: **roll** on the pitch, or **fly** under gravity, and
change only where something changes it: a **bounce**, on the pitch, or a **touch**,
at a player. A path is a chain of such pieces. Within a second and a half of play
there are often three or four, so one break at the pass is not enough: forced
through a bounce or a second touch, a flight comes out as a ball rolling elsewhere.

**Where it may change** (``kinks``): the frames where the ball's movement across
the view bends sharply, the incident frame (it is played there), and the kicks the
tracker found.

**Every chain is weighed.** For a chain the path is linear in its unknowns (where
it starts, each piece's speed, a little sideways acceleration), and so is every
piece of evidence:

- each detection: the ball is on this ray (its error across it, in pixels);
- each detection's size: roughly how far away it is (10%);
- a bounce: the ball is on the pitch then, and leaves with about 0.6 of its speed
  downwards turned upwards and 0.75 of the rest;
- a touch: the ball is at that player's foot, knee, chest or head, whichever the
  picture has it on (``Meeting``), give or take how well that part is known. Nobody
  there: a touch is very unlikely;
- before any of that: how fast balls go.

With Gaussian errors, how well a chain explains it all has a closed form
(``_solve``), a longer chain paying for its extra unknowns by itself. The chains
are built kink by kink, keeping the best ``BEAM``.

**What comes out** (``PathReading``) is not the best chain's height alone but all of
them, each with its chance: how likely the ball is off the pitch, its height, and an
error that includes the other chains'. Two readings that are far apart and both
likely stay two (``alternatives``).

Coordinates: world metres (``frames``); times in seconds from the incident frame.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field, replace

import numpy as np

from backend.vision.calibration.camera_model.camera import Camera

from .frames import image_rays
from .models import BALL_DIAMETER_M, BALL_RADIUS_M

GRAVITY = 9.81
ROLL, FLY = "rolling", "ballistic"
BOUNCE, TOUCH = "bounce", "touch"


@dataclass(frozen=True)
class PathSettings:
    #: Detections this far (s) either side of the incident frame are used.
    window_s: float = 1.2
    #: A detection's error across its ray (px): its scatter and the camera's.
    pixel_sigma: float = 1.5
    #: Beyond this many sigmas a detection is taken to be of something else.
    outlier_sigmas: float = 4.0
    #: One sigma of the log of the size's distance over the true one.
    size_sigma: float = 0.1
    #: Before anything is seen: a ball's speed along each axis (m/s), and upwards
    #: as a flight begins.
    speed_sigma: float = 14.0
    up_sigma: float = 6.0
    #: Sideways acceleration left over (m/s^2): spin, wind, friction's spread.
    fly_accel: float = 2.0
    roll_accel: float = 2.0
    #: Lift or dip from spin, in a flight (m/s^2).
    lift_accel: float = 1.0
    #: Air drag is ``k |v| v`` with ``k = drag * Cd(v)`` (1/m): air at 1.2 kg/m^3,
    #: a size 5 ball's 0.038 m^2 and 0.43 kg. ``drag_coefficient`` has ``Cd``.
    drag: float = 0.053
    #: A bounce keeps this much of the speed along the pitch and turns this much
    #: of the speed down into speed up; and their spread (m/s).
    keep_along: float = 0.75
    keep_up: float = 0.6
    along_sigma: float = 2.5
    bounce_up_sigma: float = 1.2
    #: How near the pitch a bounce is (m), at the moment tried for it: the ball falls
    #: 0.2 m from one frame to the next. A ball that rolls is on it.
    ground_sigma: float = 0.08
    roll_sigma: float = 0.02
    #: Log chances: of a touch at a player, with nobody there, and at the incident
    #: frame, where the ball is played by whoever chose it; of a bounce, and of one
    #: that happens to be right behind somebody's head, chest or thigh (at their legs
    #: it is no coincidence: a half-volley is struck as it bounces); of a piece being a
    #: flight.
    touch_cost: float = 2.0
    nobody_cost: float = 8.0
    played_gain: float = 3.0
    bounce_cost: float = 0.7
    behind_cost: float = 3.0
    fly_cost: float = 0.7
    #: How far under the pitch a flight may dip before it is ruled out (m).
    under_sigma: float = 0.06
    #: Kinks: frames either side they are judged on, the bend that makes one (log
    #: likelihood), and how many are kept.
    kink_half: int = 6
    kink_reach_s: float = 0.4
    kink_gain: float = 6.0
    most_kinks: int = 6


DEFAULT_PATH = PathSettings()
#: Chains kept at each kink.
BEAM = 40
#: Chains weighed at the end, with their depths and drag worked out again.
FINAL = 14
#: Of those, the best ones, whose changes are also timed between the frames.
TIMED = 6
#: One sigma of a height is its chain's own times ``SURER``, and a share of the
#: height itself: the camera, spin and the ball's own drag are not in it. With them
#: 91-98% of ISSIA's true heights are within two (docs/experiments/airborne.md).
SURER, SHARE_OF_HEIGHT = 1.5, 0.1
#: Higher than this above the ball's radius counts as off the pitch (m).
OFF_M = 0.15
#: Detections needed, and over how long (s).
MIN_SEEN, MIN_SPAN_S = 6, 0.2
#: And on each side of a change: on fewer, a wrong detection makes one up.
MIN_SIDE = 3


@dataclass(frozen=True)
class Sighting:
    """The ball in one frame."""

    time_s: float
    image: tuple[float, float]
    camera: Camera
    size_px: float | None = None
    #: The tracker found a kick here.
    kick: bool = False


@dataclass(frozen=True)
class Meeting:
    """A player's body part that the ball is on in the picture, at a moment."""

    time_s: float
    key: str
    part: str
    #: Where the ball's centre is when it touches it (world metres), and one sigma.
    position_m: tuple[float, float, float]
    sigma_m: float


@dataclass(frozen=True)
class Change:
    """Where a chain changes: a bounce or a touch."""

    time_s: float
    kind: str
    meeting: Meeting | None = None
    #: A bounce, though in the picture the ball is on someone's body above the legs.
    behind: bool = False


@dataclass
class Chain:
    pieces: tuple[str, ...]
    changes: tuple[Change, ...]
    #: Log chance, up to a constant common to all chains of one reading.
    weight: float = -math.inf
    theta: np.ndarray = field(default_factory=lambda: np.zeros(0))
    cov: np.ndarray = field(default_factory=lambda: np.zeros((0, 0)))
    #: Per detection: its distance from the path (px).
    error_px: np.ndarray = field(default_factory=lambda: np.zeros(0))
    #: What the air takes, per piece (``_Drag``; empty: not worked out).
    drag: tuple = ()
    probability: float = 0.0
    start_s: float = 0.0

    @property
    def label(self) -> str:
        words = [self.pieces[0]]
        for change, piece in zip(self.changes, self.pieces[1:]):
            words.append(f"{change.kind}{f' ({change.meeting.part})' if change.meeting else ''}, {piece}")
        return "; ".join(words)

    def _maps(self, times: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        return _positions(self, times, self.drag)

    def positions(self, times) -> np.ndarray:
        a, b = self._maps(np.atleast_1d(np.asarray(times, np.float64)))
        return a @ self.theta + b

    def height(self, time_s: float = 0.0) -> tuple[float, float]:
        """The height of the ball's centre at a time and its one-sigma error in this chain."""
        a, b = self._maps(np.array([time_s]))
        row = a[0, 1]
        h = float(row @ self.theta + b[0, 1])
        own = SURER * math.sqrt(max(float(row @ self.cov @ row), 0.0))
        return h, math.hypot(own, SHARE_OF_HEIGHT * max(h - BALL_RADIUS_M, 0.0))


@dataclass
class PathReading:
    chains: list[Chain]
    #: The chance that the ball is off the pitch at the incident frame.
    off_pitch: float
    #: Its height then (the more likely of on and off the pitch), and an error with
    #: the other chains' readings in it.
    height_m: float
    sigma_m: float
    #: Heights that stay likely apart from that one: ``(height, sigma, chance)``.
    alternatives: list[tuple[float, float, float]]
    sightings: list[Sighting]

    @property
    def best(self) -> Chain:
        return self.chains[0]


# --- the linear model ---------------------------------------------------------


def drag_coefficient(speed: np.ndarray) -> np.ndarray:
    """A football's drag coefficient at a speed (m/s): 0.5 when slow, falling to a
    third of that above 15 m/s, as the air around it turns turbulent (measured by
    Goff and Carre, Am. J. Phys. 77, 2009)."""
    return 0.155 + 0.346 / (1.0 + np.exp(np.clip((speed - 12.19) / 1.309, -50.0, 50.0)))


#: Unknowns of a piece: its speed (3) and what is left of its acceleration (3).
EACH = 6


def _layout(pieces: tuple[str, ...]) -> tuple[list[int], int]:
    """Where each piece's unknowns start, after the first place (3)."""
    return [3 + EACH * k for k in range(len(pieces))], 3 + EACH * len(pieces)


@dataclass(frozen=True)
class _Drag:
    """What air drag does along one piece, from the speed it had in the last round:
    the change of speed and of place at each moment from its start."""

    tau: np.ndarray
    speed: np.ndarray  # (m, 3)
    place: np.ndarray  # (m, 3)

    @classmethod
    def along(cls, start: np.ndarray, accel: np.ndarray, piece: str, length: float, k: float) -> _Drag:
        tau = np.linspace(0.0, max(length, 1e-3), max(4, int(length / 0.04) + 2))
        step = tau[1]
        v = start + tau[:, None] * (accel + (np.array([0.0, -GRAVITY, 0.0]) if piece == FLY else 0.0))
        speed = np.zeros_like(v)
        for _ in range(2):  # the drag slows the ball it is worked out from
            now = v + speed
            fast = np.linalg.norm(now, axis=1, keepdims=True)
            a = -k * drag_coefficient(fast) * fast * now
            speed = np.vstack([np.zeros(3), np.cumsum((a[1:] + a[:-1]) / 2 * step, axis=0)])
        if piece == ROLL:
            speed[:, 1] = 0.0
        return cls(tau, speed, np.vstack([np.zeros(3), np.cumsum((speed[1:] + speed[:-1]) / 2 * step, axis=0)]))

    def at(self, tau: np.ndarray, of: np.ndarray) -> np.ndarray:
        return np.column_stack([np.interp(tau, self.tau, of[:, i]) for i in range(3)])


def _along(chain: Chain, k: int, tau: np.ndarray, drag, size: int) -> tuple[np.ndarray, np.ndarray]:
    """How far piece ``k`` has gone ``tau`` seconds after its start."""
    o = 3 + EACH * k
    m, c = np.zeros((len(tau), 3, size)), np.zeros((len(tau), 3))
    axes = np.arange(3)
    m[:, axes, o + axes] = tau[:, None]
    m[:, axes, o + 3 + axes] = tau[:, None] ** 2 / 2
    if chain.pieces[k] == FLY:
        c[:, 1] = -GRAVITY * tau ** 2 / 2
    if drag:
        c += drag[k].at(tau, drag[k].place)
    return m, c


def _positions(chain: Chain, times: np.ndarray, drag) -> tuple[np.ndarray, np.ndarray]:
    """``p(t) = A(t) theta + b(t)``, ``A`` ``(n, 3, k)``: pieces are joined where
    they change, so each starts where the last one ended."""
    _, size = _layout(chain.pieces)
    knots = np.array([chain.start_s, *(c.time_s for c in chain.changes)])
    a, b = np.zeros((len(times), 3, size)), np.zeros((len(times), 3))
    at_a, at_b = np.zeros((3, size)), np.zeros(3)
    at_a[:, :3] = np.eye(3)
    which = np.searchsorted(knots[1:], times + 1e-9, side="right")
    for k in range(len(chain.pieces)):
        i = np.flatnonzero(which == k)
        if i.size:
            m, c = _along(chain, k, times[i] - knots[k], drag, size)
            a[i], b[i] = at_a[None] + m, at_b[None] + c
        if k + 1 < len(chain.pieces):
            m, c = _along(chain, k, knots[k + 1:k + 2] - knots[k], drag, size)
            at_a, at_b = at_a + m[0], at_b + c[0]
    return a, b


def _speed_at_end(chain: Chain, k: int, drag, size: int) -> tuple[np.ndarray, np.ndarray]:
    """Piece ``k``'s speed as it ends, linear in the unknowns."""
    o = 3 + EACH * k
    knots = [chain.start_s, *(c.time_s for c in chain.changes)]
    tau = knots[k + 1] - knots[k]
    m, c = np.zeros((3, size)), np.zeros(3)
    m[:, o:o + 3], m[:, o + 3:o + 6] = np.eye(3), tau * np.eye(3)
    if chain.pieces[k] == FLY:
        c[1] = -GRAVITY * tau
    if drag:
        c += drag[k].at(np.array([tau]), drag[k].speed)[0]
    return m, c


@dataclass
class _Rays:
    """The detections, ready for the linear model."""

    t: np.ndarray
    centre: np.ndarray
    e1: np.ndarray
    e2: np.ndarray
    axis: np.ndarray
    focal: np.ndarray
    depth: np.ndarray
    size_depth: np.ndarray

    @classmethod
    def of(cls, seen: list[Sighting], size_factor: float) -> _Rays:
        rays = np.array([image_rays(s.camera, np.array([s.image]))[0] for s in seen])
        centre = np.array([s.camera.centre for s in seen], np.float64)
        axis = np.array([s.camera.rotation[2] for s in seen], np.float64)
        focal = np.array([s.camera.focal_px for s in seen], np.float64)
        e1 = np.cross(rays, [0.0, 1.0, 0.0])
        e1 /= np.linalg.norm(e1, axis=1, keepdims=True)
        e2 = np.cross(rays, e1)
        with np.errstate(divide="ignore", invalid="ignore"):
            down = np.where(rays[:, 1] < -1e-3, (BALL_RADIUS_M - centre[:, 1]) / rays[:, 1], np.nan)
        depth = down * np.einsum("ij,ij->i", rays, axis)
        depth = np.where(np.isfinite(depth) & (depth > 1), depth, np.nanmedian(depth) if np.isfinite(depth).any() else 60.0)
        size = np.array([size_factor * f * BALL_DIAMETER_M / s.size_px if s.size_px else np.nan for s, f in zip(seen, focal)])
        return cls(np.array([s.time_s for s in seen]), centre, e1, e2, axis, focal, depth, size)

    def cut(self, keep: np.ndarray) -> _Rays:
        return _Rays(*(getattr(self, n)[keep] for n in ("t", "centre", "e1", "e2", "axis", "focal", "depth", "size_depth")))


def _solve(chain: Chain, rays: _Rays, s: PathSettings, rounds: int = 2, final: bool = False) -> Chain:
    """The chain's most likely path, its error and its weight."""
    _, size = _layout(chain.pieces)
    n = len(rays.t)
    drag, depth, use = (), rays.depth.copy(), np.ones(n, bool)
    ends = [chain.start_s, *(c.time_s for c in chain.changes), max(float(rays.t[-1]), 0.0)]
    met = [c.meeting for c in chain.changes if c.meeting is not None]
    # Where the path is wanted: at the detections, the changes, and the players met.
    moments = np.concatenate([rays.t, [c.time_s for c in chain.changes], [m.time_s for m in met]])
    changed = n + len(chain.changes)
    theta = off = None
    for turn in range(rounds):
        all_a, all_b = _positions(chain, moments, drag)
        a, b = all_a[:n], all_b[:n]
        rows, rhs, logs = [], [], 0.0
        # The detections, across their rays.
        w = rays.focal / (depth * s.pixel_sigma)
        for e in (rays.e1, rays.e2):
            rows.append((w * use)[:, None] * np.einsum("nj,njk->nk", e, a))
            rhs.append((w * use) * np.einsum("nj,nj->n", e, rays.centre - b))
        sized = np.isfinite(rays.size_depth) & use
        if sized.any():
            ws = 1.0 / (s.size_sigma * rays.size_depth[sized])
            rows.append(ws[:, None] * np.einsum("nj,njk->nk", rays.axis[sized], a[sized]))
            rhs.append(ws * (rays.size_depth[sized] - np.einsum("nj,nj->n", rays.axis[sized], b[sized] - rays.centre[sized])))
        # What is known before: these have a density, whose width is what an unknown costs.
        prior, about = [], []

        def know(row, value, sigma):
            nonlocal logs
            prior.append(row / sigma)
            about.append(value / sigma)
            logs -= math.log(sigma)

        def unit(i):
            e = np.zeros(size)
            e[i] = 1.0
            return e

        ground = rays.centre[0] + 60.0 * np.cross(rays.e2[0], rays.e1[0])
        know(unit(0), ground[0], 60.0)
        know(unit(2), ground[2], 60.0)
        know(unit(1), BALL_RADIUS_M if chain.pieces[0] == ROLL else 1.5, 0.02 if chain.pieces[0] == ROLL else 2.5)
        if chain.pieces[0] == ROLL:  # not an unknown at all
            logs += math.log(0.02)
        for k, piece in enumerate(chain.pieces):
            o = 3 + EACH * k
            after = chain.changes[k - 1] if k else None
            spread = s.fly_accel if piece == FLY else s.roll_accel
            know(unit(o + 3), 0.0, spread)
            know(unit(o + 5), 0.0, spread)
            know(unit(o + 4), 0.0, s.lift_accel if piece == FLY else 1e-3)
            if after is not None and after.kind == BOUNCE:
                m, c = _speed_at_end(chain, k - 1, drag, size)
                for axis in (0, 2):
                    know(unit(o + axis) - s.keep_along * m[axis], s.keep_along * c[axis], s.along_sigma)
                if piece == FLY:
                    know(unit(o + 1) + s.keep_up * m[1], -s.keep_up * c[1], s.bounce_up_sigma)
            else:
                for axis in (0, 2):
                    know(unit(o + axis), 0.0, s.speed_sigma)
                if piece == FLY:
                    know(unit(o + 1), 0.0, s.up_sigma)
            if piece == ROLL:
                know(unit(o + 1), 0.0, 1e-3)
                logs += 2 * math.log(1e-3)
        # What must hold where it changes: a condition, not a density.
        held, value = [], []
        for k, change in enumerate(chain.changes):
            rolls = ROLL in chain.pieces[k:k + 2]
            if change.kind == BOUNCE or rolls:
                near = s.roll_sigma if rolls else s.ground_sigma
                held.append(all_a[n + k, 1] / near)
                value.append((BALL_RADIUS_M - all_b[n + k, 1]) / near)
        # At the player when it is seen on them, a frame off the change perhaps.
        for m, at_a, at_b in zip(met, all_a[changed:], all_b[changed:]):
            held += list(at_a / m.sigma_m)
            value += list((np.array(m.position_m) - at_b) / m.sigma_m)
        m = np.vstack([*rows, np.array(prior), *([np.array(held)] if held else [])])
        y = np.concatenate([*rhs, np.array(about), *([np.array(value)] if held else [])])
        normal = m.T @ m
        try:
            chol = np.linalg.cholesky(normal)
        except np.linalg.LinAlgError:
            return replace(chain, weight=-math.inf)
        theta = np.linalg.solve(chol.T, np.linalg.solve(chol, m.T @ y))
        place = a @ theta + b
        # Farther off than it could be: something else was seen. It costs the same
        # however far, and does not pull.
        d = np.einsum("nj,nj->n", rays.axis, place - rays.centre)
        depth_now = np.where(d > 1, d, depth)
        off = np.hypot(np.einsum("nj,nj->n", rays.e1, place - rays.centre),
                       np.einsum("nj,nj->n", rays.e2, place - rays.centre)) * rays.focal / depth_now
        # (Not yet a good path in the first rounds: only the ones farther off than most.)
        again = off <= max(s.outlier_sigmas * s.pixel_sigma, 0.0 if turn else 3.0 * float(np.median(off)))
        if turn == rounds - 1:
            residual = m @ theta - y
            chi2 = float(residual @ residual) + s.outlier_sigmas ** 2 * int((~use).sum())
            weight = -chi2 / 2 + logs - float(np.log(np.diag(chol)).sum())
            break
        use = again if again.sum() >= max(3, n // 2) else use
        depth = depth_now
        drag = tuple(_Drag.along(theta[o:o + 3], theta[o + 3:o + 6], piece, end - start, s.drag)
                     for o, piece, start, end in zip(_layout(chain.pieces)[0], chain.pieces, ends, ends[1:]))
    # Never under the pitch.
    lowest = place[:, 1]
    under = np.maximum(BALL_RADIUS_M - lowest, 0.0).max() if n else 0.0
    weight -= (under / s.under_sigma) ** 2 / 2
    for k, change in enumerate(chain.changes):
        if change.kind == BOUNCE:
            weight -= s.bounce_cost + (s.behind_cost if change.behind else 0.0)
        else:
            weight -= s.touch_cost if change.meeting is not None else s.nobody_cost
            weight += s.played_gain if abs(change.time_s) <= 0.1 else 0.0
    weight -= s.fly_cost * sum(p == FLY for p in chain.pieces)
    if final:
        inverse = np.linalg.solve(chol, np.eye(size))
        cov = inverse.T @ inverse
    else:
        cov = np.zeros((0, 0))
    return replace(chain, weight=weight, theta=theta, cov=cov, error_px=off, drag=drag)


# --- where it may change ------------------------------------------------------


def _in_one_view(seen: list[Sighting], camera: Camera) -> np.ndarray:
    """The detections in the incident frame's view: a turning camera's own movement
    taken out (it stands still, so a ray is the same ray)."""
    out = []
    for s in seen:
        r = camera.rotation @ image_rays(s.camera, np.array([s.image]))[0]
        out.append(camera.focal_px * r[:2] / r[2])
    return np.array(out)


def kinks(seen: list[Sighting], camera: Camera, s: PathSettings = DEFAULT_PATH) -> list[float]:
    """The moments the ball's movement across the view bends sharply: at a frame, or
    in a stretch where it was not seen (it often is not, at a player's feet)."""
    t, p = np.array([x.time_s for x in seen]), _in_one_view(seen, camera)
    step = float(np.median(np.diff(t)))
    scale = s.pixel_sigma * camera.focal_px / np.median([x.camera.focal_px for x in seen])
    at = np.unique(np.concatenate([a + step * np.arange(max(1, round((b - a) / step))) for a, b in zip(t, t[1:])]).round(6))
    gains = np.zeros(len(at))
    for i, b in enumerate(at):
        before = np.flatnonzero((t < b + 1e-6) & (t >= b - s.kink_reach_s))[-s.kink_half - 1:]
        after = np.flatnonzero((t > b + 1e-6) & (t <= b + s.kink_reach_s))[:s.kink_half]
        near = np.concatenate([before, after])
        if len(before) < MIN_SIDE or len(after) < MIN_SIDE:
            continue
        tau = t[near] - b
        one = np.column_stack([np.ones(len(tau)), tau, tau ** 2])
        costs = []
        for m in (one, np.column_stack([one, np.maximum(tau, 0.0)])):
            off = p[near] - m @ np.linalg.lstsq(m, p[near], rcond=None)[0]
            costs.append(float(np.minimum((off / scale) ** 2, 25.0).sum()))
        gains[i] = (costs[0] - costs[1]) / 2
    picked: list[int] = []
    for i in np.argsort(-gains):
        if gains[i] < s.kink_gain or len(picked) >= s.most_kinks:
            break
        if all(abs(at[i] - at[j]) > 2.5 * step for j in picked):
            picked.append(int(i))
    return sorted(float(at[i]) for i in picked)


# --- weighing the chains ------------------------------------------------------


def _options(chain: Chain, at: float, meetings: list[Meeting]) -> list[Chain]:
    """The chain with nothing, a bounce or a touch at ``at``."""
    last, out = chain.pieces[-1], [chain]
    if last == FLY:
        bounce = Change(at, BOUNCE, behind=any(m.part in ("head", "chest", "thigh") for m in meetings))
        out += [replace(chain, pieces=(*chain.pieces, k), changes=(*chain.changes, bounce)) for k in (FLY, ROLL)]
    for m in meetings or [None]:
        out += [replace(chain, pieces=(*chain.pieces, k), changes=(*chain.changes, Change(at, TOUCH, m))) for k in (ROLL, FLY)]
    return out


def _timed(chain: Chain, rays: _Rays, s: PathSettings, step: float) -> Chain:
    """The chain with its changes where they fit best, to a quarter of a frame: a
    ball bounces between two frames, and is centimetres off its path by the next."""
    for shift in (0.5, 0.25):
        for k in range(len(chain.changes)):
            knots = [chain.start_s, *(c.time_s for c in chain.changes), float(rays.t[-1])]
            for sign in (1, -1):
                for _ in range(2):
                    to = chain.changes[k].time_s + sign * shift * step
                    if not knots[k] + step < to < knots[k + 2] - step:
                        break
                    moved = _solve(replace(chain, changes=tuple(replace(c, time_s=to) if i == k else c
                                                                for i, c in enumerate(chain.changes))), rays, s)
                    if moved.weight <= chain.weight:
                        break
                    chain = moved
    return chain


def about(meetings: list[Meeting], time_s: float, step: float) -> list[Meeting]:
    """The meetings a change at a moment may be: of each person, the one nearest it,
    within a frame and a half."""
    best: dict[str, Meeting] = {}
    for m in meetings:
        off = abs(m.time_s - time_s)
        if off <= 1.5 * step + 1e-6 and (m.key not in best or off < abs(best[m.key].time_s - time_s)):
            best[m.key] = m
    return list(best.values())


def read_path(seen: list[Sighting], camera: Camera, meetings=lambda time_s: [], settings: PathSettings = DEFAULT_PATH,
              size_factor: float = 1.0) -> PathReading | str:
    """The ball around the incident frame (time 0, seen by ``camera``), or why it
    cannot be read. ``meetings(time_s)`` are the players' body parts the ball is on
    in the picture about then."""
    s = settings
    seen = sorted((x for x in seen if abs(x.time_s) <= s.window_s + 1e-9), key=lambda x: x.time_s)
    if len(seen) < MIN_SEEN:
        return (f"{len(seen)} detections of the ball around the incident frame in this shot "
                f"(at least {MIN_SEEN} are needed).")
    if seen[-1].time_s - seen[0].time_s < MIN_SPAN_S:
        return f"The detections span {seen[-1].time_s - seen[0].time_s:.2f} s (at least {MIN_SPAN_S} s is needed)."
    rays = _Rays.of(seen, size_factor)
    step = float(np.median(np.diff(rays.t)))
    bends = kinks(seen, camera, s)
    times = sorted({*bends, *(x.time_s for x in seen if x.kick)})
    if seen[0].time_s < -1.5 * step and seen[-1].time_s > 1.5 * step and not any(abs(b) <= 2.5 * step for b in times):
        times = sorted([*times, 0.0])
    times = [b for b in times if (rays.t < b - 1e-9).sum() >= MIN_SIDE and (rays.t > b + 1e-9).sum() >= MIN_SIDE]
    beam = [Chain((k,), (), start_s=float(rays.t[0])) for k in (ROLL, FLY)]
    met = {b: meetings(b) for b in times}
    for b, following in zip(times, [*times[1:], math.inf]):
        so_far = rays.cut(rays.t <= following + 1e-9)
        tried = [_solve(o, so_far, s) for c in beam for o in _options(c, b, met[b])]
        beam = sorted(tried, key=lambda c: -c.weight)[:BEAM]
    if not times:
        beam = [_solve(c, rays, s) for c in beam]
    beam = [_timed(c, rays, s, step) if i < TIMED else c for i, c in enumerate(sorted(beam, key=lambda c: -c.weight)[:FINAL])]
    final = [_solve(c, rays, s, rounds=4, final=True) for c in beam]
    final = [c for c in final if np.isfinite(c.weight)]
    if not final:
        return "No path fits the detections."
    final.sort(key=lambda c: -c.weight)
    w = np.exp([c.weight - final[0].weight for c in final])
    for c, share in zip(final, w / w.sum()):
        c.probability = float(share)
    return _reading(final, seen)


def _reading(chains: list[Chain], seen: list[Sighting]) -> PathReading:
    rows = np.array([(*c.height(0.0), c.probability) for c in chains])
    off_share = np.array([p * _above(h, sd) for h, sd, p in rows])
    off = float(off_share.sum())
    groups = [(off_share if off >= 0.5 else rows[:, 2] - off_share), (rows[:, 2] - off_share if off >= 0.5 else off_share)]

    def merge(share):
        total = share.sum()
        h = float(share @ rows[:, 0] / total)
        return h, math.sqrt(max(float(share @ (rows[:, 1] ** 2 + (rows[:, 0] - h) ** 2) / total), 0.0)), float(total)

    height, sigma, _ = merge(groups[0])
    others = [merge(groups[1])] if groups[1].sum() >= 0.05 else []
    # That it may be the other after all is an error too.
    sigma = math.hypot(sigma, *(math.sqrt(chance) * (h - height) for h, _, chance in others))
    return PathReading(chains, off, max(height, BALL_RADIUS_M), sigma, others, seen)


def _above(height: float, sigma: float) -> float:
    """The chance that a height is off the pitch."""
    gap = height - BALL_RADIUS_M - OFF_M
    if sigma < 1e-6:
        return float(gap > 0)
    return 0.5 * math.erfc(-gap / (sigma * math.sqrt(2)))


# --- who the ball is on -------------------------------------------------------

#: The parts a ball is played with, by the keypoints that show them, and how far
#: the ball's centre is from the person's own place then, along the view (m, one
#: sigma): a kicking foot reaches out, a head is over the body.
PARTS: dict[str, tuple[tuple[str, ...], float]] = {
    "head": (("Nose", "L_Eye", "R_Eye", "L_Ear", "R_Ear"), 0.2),
    "chest": (("L_Shoulder", "R_Shoulder"), 0.25),
    "thigh": (("L_Hip", "R_Hip", "L_Knee", "R_Knee"), 0.3),
    "foot": (("L_Ankle", "R_Ankle", "l_calc", "r_calc", "l_big_toe", "r_big_toe", "l_5meta", "r_5meta"), 0.4),
}
#: The ball is on a part within this share of the person's height in the picture
#: (its own radius is 0.06).
TOUCHING = 0.17
#: On them but at no such part (their box, a little wider): anywhere on the body.
BODY, BODY_REACH_M, BOX_MARGIN = "body", 0.35, 0.05
#: Higher than this nobody plays it, but a goalkeeper's hands (m).
REACHES_M = 3.2


def meeting(time_s: float, camera: Camera, image: tuple[float, float], key: str, box, points: np.ndarray,
            pitch_m, sigma_m: float, seen: float = 0.3) -> Meeting | None:
    """The part of a person that the ball's pixel is on (``None``: not on them), and
    where the ball is if it touches it: on its ray, as far away as they stand. ``points`` are their
    keypoints (``skeleton.KEYPOINTS``), ``pitch_m`` and ``sigma_m`` where they stand
    (under the body, for someone in the air)."""
    from backend.vision.ground_positions.skeleton import INDEX

    from .frames import image_to_world_over

    tall = max(float(box[3] - box[1]), 1.0)
    best, nearest = None, TOUCHING
    for part, (names, reach) in PARTS.items():
        p = points[[INDEX[n] for n in names]]
        p = p[p[:, 2] >= seen]
        if len(p):
            d = float(np.min(np.hypot(p[:, 0] - image[0], p[:, 1] - image[1]))) / tall
            if d < nearest:
                best, nearest = (part, reach), d
    if best is None:
        margin = BOX_MARGIN * tall
        if not (box[0] - margin <= image[0] <= box[2] + margin and box[1] - margin <= image[1] <= box[3] + margin):
            return None
        best = (BODY, BODY_REACH_M)
    at = image_to_world_over(camera, np.array([image]), np.array([pitch_m]))[0]
    if not np.isfinite(at).all() or not -0.5 <= at[1] <= REACHES_M:
        return None
    return Meeting(time_s, key, best[0], (float(at[0]), max(float(at[1]), BALL_RADIUS_M), float(at[2])),
                   math.hypot(sigma_m, best[1]))

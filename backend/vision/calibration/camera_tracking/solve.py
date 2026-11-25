"""The camera through one shot: keyframes and optical flow, fitted jointly.

**Model.** A broadcast camera sits on a fixed mount and turns (pan, tilt,
occasionally roll) and zooms. Over a shot it has one centre ``C`` and, at
each frame ``t``, a rotation ``R_t`` and a focal length ``f_t``; the lens
coefficient ``k_t`` follows the zoom. With square pixels and the principal
point at the frame centre (``camera_model``), a world point ``P`` is seen
at ``distort(K_t R_t (P - C))``.

**Measurements.**

- *Keyframes* (``keyframes``): where each calibrated frame puts the
  visible pitch (its ground homography, in its own undistorted pixels).
  The camera at that frame must reproduce it.
- *Optical flow* (``flow``): between consecutive frames the camera only
  turns and zooms, so a feature at ``a`` in frame ``t`` appears at
  ``K_{t+1} R_{t+1} R_t^T K_t^-1 a`` in frame ``t + 1`` (after the lens is
  undone). The centre does not enter: flow measures rotation and zoom
  alone, and, over a pan, the focal length itself (a rotating camera
  calibrates itself).
- *Smoothness*: a weak penalty on the camera's angular acceleration and on
  the zoom's, which carries the camera smoothly across frames whose
  features were lost.
- *Priors*: the centre near the keyframes' own estimates, loosely.

Keyframe and flow residuals go through a Cauchy loss, so a misnamed
keyframe or a bad pair cannot drag the track. The fit is a sparse
nonlinear least squares over ``3 + 4n`` parameters for ``n`` frames.

**Start.** The centre is the keyframes' weighted median; each keyframe is
refitted with that centre (:func:`pin`); the flow is followed forwards and
backwards from the keyframes, and between two keyframes the two are
blended (``interpolate.blend``), so the start already removes the flow's
drift at the keyframes.

**Checking keyframes.** After the fit, a keyframe whose pitch the track
places far from where it put it (90th percentile over its visible pitch)
disagrees with the rest of the shot: it is rejected and the shot refitted.
A saved calibration (checked by the user) is never rejected.

Pixel settings are at the working width (``source.WORKING_WIDTH``).
"""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field

import numpy as np
from scipy import sparse
from scipy.sparse import linalg as sparse_linalg
from scipy.linalg import cho_factor, cho_solve
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation

from ..camera_model.camera import Camera
from ..camera_model.intrinsics import FocalPrior, focal_candidates
from ..camera_model.solve import initial_camera
from ..hybrid_calibration.lens import distort, undistort
from .flow import PairMotion
from .interpolate import blend, interpolate_poses
from .keyframes import KeyframeCalibration
from .source import WORKING_WIDTH

_BEHIND = 1e3


@dataclass(frozen=True)
class SolveSettings:
    #: Noise of one tracked feature (px), and how many independent
    #: measurements a pair's features count as together (their errors are
    #: correlated: blur, compression). Chosen on the sample broadcast (see the
    #: experiment write-up): a stiffer flow drifts over long stretches without
    #: markings and then outvotes the keyframes beyond them.
    flow_sigma_px: float = 0.5
    flow_effective: float = 4.0
    #: How many independent measurements a keyframe's visible pitch counts
    #: as (its points share one calibration's error).
    keyframe_effective: float = 4.0
    keyframe_points: int = 60
    #: Smoothness: one-sigma angular acceleration (degrees per frame
    #: squared) and zoom acceleration (log focal length per frame squared).
    rotation_acceleration_deg: float = 0.1
    zoom_acceleration: float = 0.003
    #: Cauchy scale, in sigmas.
    robust_scale: float = 2.0
    #: Floor of the centre prior's sigma (m).
    centre_prior_floor_m: float = 2.0
    #: Weak prior holding each frame near its start (radians, log focal),
    #: so a frame nothing else pins stays defined.
    hold_rotation: float = 0.3
    hold_log_focal: float = 1.0
    #: A keyframe the track misses by more than this (90th percentile over
    #: its visible pitch, px) is rejected; at most ``max_rejections`` rounds.
    #: It is for gross errors (misnamed lines, the wrong end): smaller
    #: disagreements are left to the robust loss.
    reject_px: float = 30.0
    max_rejections: int = 4
    max_iterations: int = 30
    #: Feature pairs per tracked pair used in the fit.
    flow_points: int = 24
    #: Factor on the reported uncertainties (see the experiment write-up).
    uncertainty_inflation: float = 1.0


@dataclass(frozen=True)
class Anchor:
    """A keyframe in the solve: frame position ``t`` and its calibration."""

    t: int
    key: int
    calibration: KeyframeCalibration


@dataclass
class ShotSolution:
    centre: np.ndarray
    centre_sigma: np.ndarray
    rotations: np.ndarray
    focals: np.ndarray
    lens: np.ndarray
    #: One-sigma rotation (camera axes, radians) and log focal length.
    rotation_sigma: np.ndarray
    log_focal_sigma: np.ndarray
    #: Keyframe ``key`` -> how far the track misses it (p90, px at the
    #: working width), for every keyframe considered; and those rejected.
    disagreement: dict[int, float]
    rejected: set[int]
    #: Pairs ``t -> t + 1`` whose flow was used.
    linked: np.ndarray
    #: Frame positions of the keyframes used.
    anchors: list[int] = field(default_factory=list)
    #: One-sigma uncertainty of where the visible pitch lands (p90, px).
    image_sigma: np.ndarray = field(default_factory=lambda: np.zeros(0))

    def camera(self, t: int, width: int, height: int) -> Camera:
        return Camera(float(self.focals[t]), self.rotations[t], self.centre, width, height, float(self.lens[t]))


# --- lens ------------------------------------------------------------------


def lens_curve(focals: Sequence[float], ks: Sequence[float]) -> Callable[[np.ndarray], np.ndarray]:
    """Lens coefficient as a function of the focal length, from keyframes:
    a line in ``log f`` when they span a real zoom (a zoom lens bends lines
    more at its wide end), clamped to the values seen; otherwise their
    median."""
    f = np.asarray(focals, dtype=np.float64)
    k = np.asarray(ks, dtype=np.float64)
    if not len(k):
        return lambda x: np.zeros(np.shape(x))
    lo, hi = float(k.min()), float(k.max())
    if len(k) >= 3 and np.ptp(np.log(f)) >= 0.2:
        slope, intercept = np.polyfit(np.log(f), k, 1)
        return lambda x: np.clip(intercept + slope * np.log(np.asarray(x, dtype=np.float64)), lo, hi)
    med = float(np.median(k))
    return lambda x: np.full(np.shape(x), med)


# --- starting values ---------------------------------------------------------


def _grid(cal: KeyframeCalibration, points: int) -> tuple[np.ndarray, np.ndarray]:
    pitch = cal.visible_pitch(limit=points)
    return pitch, cal.to_image_undistorted(pitch)


def _project(rot: np.ndarray, focal: float, centre: np.ndarray, world: np.ndarray, width: int, height: int
             ) -> np.ndarray:
    cam = (world - centre) @ rot.T
    with np.errstate(divide="ignore", invalid="ignore"):
        uv = focal * cam[:, :2] / cam[:, 2:3] + np.array([width / 2, height / 2])
    return np.where(cam[:, 2:3] > 1e-6, uv, np.nan)


def keyframe_camera(cal: KeyframeCalibration) -> Camera | None:
    """The keyframe's own camera, or one decomposed from its homography."""
    if cal.camera is not None:
        return cal.camera
    cands = focal_candidates(cal.homography, cal.width, cal.height)
    start = initial_camera(cal.homography, cal.lens_k, cal.width, cal.height, cal.dimensions, cands, FocalPrior())
    return None if start is None else start[0]


def pin(cal: KeyframeCalibration, centre: np.ndarray, start: Camera, points: int = 60
        ) -> tuple[np.ndarray, float, float]:
    """Rotation and focal length of the camera at ``centre`` that best
    reproduces the keyframe's view of the pitch, and its p90 miss (px)."""
    pitch, target = _grid(cal, points)
    if len(pitch) < 4:
        return start.rotation, start.focal_px, float("inf")
    world = np.column_stack([pitch[:, 0], np.zeros(len(pitch)), pitch[:, 1]])
    # Aim the start at the same pitch point from the new centre.
    rot0 = start.rotation
    look = np.median(world, axis=0)
    old = look - start.centre
    new = look - centre
    turn = Rotation.align_vectors([new / np.linalg.norm(new)], [old / np.linalg.norm(old)])[0].as_matrix()
    rot0 = rot0 @ turn.T
    f0 = start.focal_px * np.linalg.norm(new) / max(np.linalg.norm(old), 1e-6)

    def res(x: np.ndarray) -> np.ndarray:
        r = Rotation.from_rotvec(x[:3]).as_matrix() @ rot0
        uv = _project(r, f0 * math.exp(x[3]), centre, world, cal.width, cal.height)
        return np.where(np.isfinite(uv), uv - target, _BEHIND).ravel()

    sol = least_squares(res, np.zeros(4), method="lm", x_scale="jac", max_nfev=200)
    r = Rotation.from_rotvec(sol.x[:3]).as_matrix() @ rot0
    f = f0 * math.exp(sol.x[3])
    miss = np.hypot(*(_project(r, f, centre, world, cal.width, cal.height) - target).T)
    return r, f, float(np.nanpercentile(miss, 90)) if np.isfinite(miss).any() else float("inf")


def relative_motion(a: np.ndarray, b: np.ndarray, focal: float, width: int, height: int
                    ) -> tuple[np.ndarray, float] | None:
    """Rotation ``R_{t+1} R_t^T`` and focal ratio ``f_{t+1} / f_t`` from
    undistorted feature pairs, given ``f_t``: the four parameters of a
    turning, zooming camera fitted to the pairs directly. (A free
    homography has four more, and with a long lens its perspective terms
    are mostly noise, which read as rotation would drift the chain.)"""
    if len(a) < 8:
        return None
    c = np.array([width / 2, height / 2])
    ray = np.column_stack([(a - c) / focal, np.ones(len(a))])
    target = b - c

    def res(x: np.ndarray) -> np.ndarray:
        q = ray @ Rotation.from_rotvec(x[:3]).as_matrix().T
        with np.errstate(divide="ignore", invalid="ignore"):
            uv = focal * math.exp(x[3]) * q[:, :2] / q[:, 2:3]
        return np.where(q[:, 2:3] > 1e-6, uv - target, _BEHIND).ravel()

    sol = least_squares(res, np.zeros(4), method="lm", max_nfev=100)
    if not np.all(np.isfinite(sol.x)):
        return None
    return Rotation.from_rotvec(sol.x[:3]).as_matrix(), float(math.exp(sol.x[3]))


@dataclass
class _Links:
    t: np.ndarray
    a: np.ndarray
    b: np.ndarray
    #: Number of points per link, for weighting.
    count: np.ndarray


def _links(motions: Sequence[PairMotion | None], lens: np.ndarray, width: int, height: int) -> tuple[
        dict[int, tuple[np.ndarray, np.ndarray]], np.ndarray]:
    """Undistorted feature pairs of each tracked pair ``t -> t + 1``
    (``motions[t + 1]``), and which pairs are linked."""
    n = len(lens)
    out = {}
    linked = np.zeros(max(n - 1, 0), dtype=bool)
    for t in range(n - 1):
        m = motions[t + 1]
        if m is None or not m.ok or len(m.a) < 8:
            continue
        a = undistort(m.a, float(lens[t]), width, height)
        b = undistort(m.b, float(lens[t + 1]), width, height)
        out[t] = (a, b)
        linked[t] = True
    return out, linked


def start_track(n: int, pinned: dict[int, tuple[np.ndarray, float]], pairs: dict[int, tuple[np.ndarray, np.ndarray]],
                width: int, height: int, times: Sequence[float]) -> tuple[np.ndarray, np.ndarray]:
    """First estimate of every frame's rotation and focal length: the flow
    followed from the keyframes, blended between two keyframes; frames the
    flow does not reach from any keyframe are interpolated."""
    anchors = sorted(pinned)
    fwd: dict[int, tuple[np.ndarray, float, int]] = {}
    bwd: dict[int, tuple[np.ndarray, float, int]] = {}
    for a in anchors:
        r, f = pinned[a]
        fwd[a] = bwd[a] = (r, f, a)
        t = a
        while t + 1 < n and t in pairs and (t + 1) not in pinned:
            rel = relative_motion(*pairs[t], f, width, height)
            if rel is None:
                break
            r, f = rel[0] @ r, f * rel[1]
            fwd[t + 1] = (r, f, a)
            t += 1
        r, f = pinned[a]
        t = a
        while t - 1 >= 0 and (t - 1) in pairs and (t - 1) not in pinned:
            # The pair maps t - 1 -> t; read backwards, it maps t -> t - 1.
            a_pts, b_pts = pairs[t - 1]
            rel = relative_motion(b_pts, a_pts, f, width, height)
            if rel is None:
                break
            r, f = rel[0] @ r, f * rel[1]
            bwd[t - 1] = (r, f, a)
            t -= 1
    rot = np.zeros((n, 3, 3))
    foc = np.zeros(n)
    known_t = list(anchors)
    for t in range(n):
        left, right = fwd.get(t), bwd.get(t)
        if left is not None and right is not None and left[2] != right[2]:
            w = (t - left[2]) / max(right[2] - left[2], 1)
            rot[t], foc[t] = blend(left[0], left[1], right[0], right[1], w)
        elif left is not None or right is not None:
            r, f, _ = left if left is not None else right
            rot[t], foc[t] = r, f
        else:
            r, f, _ = interpolate_poses([times[a] for a in known_t], np.stack([pinned[a][0] for a in known_t]),
                                        [pinned[a][1] for a in known_t], [0.0] * len(known_t), [times[t]])
            rot[t], foc[t] = r[0], f[0]
    return rot, foc


# --- the joint fit -------------------------------------------------------------


def distort_each(points: np.ndarray, k: np.ndarray, width: int, height: int) -> np.ndarray:
    """``lens.distort`` with one coefficient per point."""
    c = np.array([width / 2, height / 2])
    s = float(np.hypot(width, height)) / 2
    d = (np.asarray(points, dtype=np.float64) - c) / s
    ru = np.hypot(d[:, 0], d[:, 1])
    disc = np.sqrt(np.maximum(1 - 4 * k * ru**2, 0.0))
    rd = 2 * ru / (1 + disc)
    with np.errstate(invalid="ignore", divide="ignore"):
        ratio = np.where(ru > 0, rd / ru, 1.0)
    return c + s * d * ratio[:, None]


def _skew(v: np.ndarray) -> np.ndarray:
    """``[v]_x`` for each row of ``v`` (``(m, 3)`` -> ``(m, 3, 3)``)."""
    out = np.zeros(v.shape[:-1] + (3, 3))
    out[..., 0, 1], out[..., 0, 2] = -v[..., 2], v[..., 1]
    out[..., 1, 0], out[..., 1, 2] = v[..., 2], -v[..., 0]
    out[..., 2, 0], out[..., 2, 1] = -v[..., 1], v[..., 0]
    return out


def _left_jacobian_inverse(theta: np.ndarray) -> np.ndarray:
    """``J_l^-1`` of SO(3) for each rotation vector (``(m, 3)`` -> ``(m, 3,
    3)``): ``log(exp(d) exp(theta)) = theta + J_l^-1(theta) d`` to first
    order in ``d``."""
    angle = np.linalg.norm(theta, axis=1)
    k = _skew(theta)
    k2 = np.einsum("mij,mjk->mik", k, k)
    with np.errstate(divide="ignore", invalid="ignore"):
        c = np.where(angle > 1e-4, 1 / angle**2 - (1 + np.cos(angle)) / (2 * angle * np.sin(angle)), 1 / 12)
    return np.eye(3) - 0.5 * k + c[:, None, None] * k2


def _projection_jacobian(p: np.ndarray, focal: np.ndarray) -> np.ndarray:
    """``d(f p_xy / p_z) / dp``, ``(m, 2, 3)``."""
    z = p[:, 2]
    out = np.zeros((len(p), 2, 3))
    out[:, 0, 0] = out[:, 1, 1] = focal / z
    out[:, 0, 2] = -focal * p[:, 0] / z**2
    out[:, 1, 2] = -focal * p[:, 1] / z**2
    return out


@dataclass
class _State:
    centre: np.ndarray
    rotations: np.ndarray
    focals: np.ndarray

    def moved(self, step: np.ndarray) -> _State:
        d = step[3:].reshape(-1, 4)
        rot = np.einsum("nij,njk->nik", Rotation.from_rotvec(d[:, :3]).as_matrix(), self.rotations)
        return _State(self.centre + step[:3], rot, self.focals * np.exp(d[:, 3]))


@dataclass
class _Block:
    """Residuals (in sigmas) and their Jacobian as sparse triplets (``None``
    when not asked for)."""

    r: np.ndarray
    rows: np.ndarray | None = None
    cols: np.ndarray | None = None
    vals: np.ndarray | None = None


def _empty() -> _Block:
    z = np.zeros(0, dtype=np.int64)
    return _Block(np.zeros(0), z, z, np.zeros(0))


def _triplets(blocks: np.ndarray, cols: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Rows, columns and values of ``(m, 2, k)`` Jacobian blocks whose
    point ``i`` has residual rows ``2i, 2i + 1`` and columns ``cols[i]``."""
    m, _, k = blocks.shape
    rows = np.repeat(np.arange(2 * m).reshape(m, 2)[:, :, None], k, axis=2)
    return rows.ravel(), np.repeat(cols[:, None, :], 2, axis=1).ravel(), blocks.ravel()


class _Problem:
    """The joint fit as sparse least squares, linearised about the current
    state: each frame's parameters are a rotation vector applied on the
    camera side and a change of log focal length, so their Jacobians are
    simple, and the state is updated by composing (``_State.moved``). The
    parameter vector is the centre, then each frame's rotation and log
    focal length.

    Keyframe residuals compare positions as seen (each side with its own
    lens), so a manual calibration, fitted without one, compares fairly;
    flow residuals compare undistorted positions, with the lens fixed at
    each frame's start value."""

    def __init__(self, n: int, width: int, height: int, r0: np.ndarray, f0: np.ndarray, anchors: Sequence[Anchor],
                 pairs: dict[int, tuple[np.ndarray, np.ndarray]], lens: np.ndarray, centre0: np.ndarray,
                 centre_sigma: float, s: SolveSettings) -> None:
        self.n, self.width, self.height = n, width, height
        self.c = np.array([width / 2, height / 2])
        self.r0, self.f0, self.s = r0, f0, s
        unit = width / WORKING_WIDTH
        kt, kw, ktg, kwt = [], [], [], []
        for a in anchors:
            pitch, target = _grid(a.calibration, s.keyframe_points)
            if len(pitch) < 4:
                continue
            weight = math.sqrt(min(1.0, s.keyframe_effective / len(pitch))) / (a.calibration.sigma_px * unit)
            kt.append(np.full(len(pitch), a.t))
            kw.append(np.column_stack([pitch[:, 0], np.zeros(len(pitch)), pitch[:, 1]]))
            ktg.append(distort(target, a.calibration.lens_k, width, height))
            kwt.append(np.full(len(pitch), weight))
        self.kt = np.concatenate(kt).astype(np.int64) if kt else np.zeros(0, dtype=np.int64)
        self.kworld = np.vstack(kw) if kw else np.zeros((0, 3))
        self.ktarget = np.vstack(ktg) if ktg else np.zeros((0, 2))
        self.kweight = np.concatenate(kwt) if kwt else np.zeros(0)
        self.klens = np.asarray(lens, dtype=np.float64)[self.kt]
        lt, la, lb, lw = [], [], [], []
        for t, (a, b) in sorted(pairs.items()):
            if len(a) > s.flow_points:
                pick = np.linspace(0, len(a) - 1, s.flow_points).round().astype(int)
                a, b = a[pick], b[pick]
            weight = math.sqrt(min(1.0, s.flow_effective / len(a))) / (s.flow_sigma_px * unit)
            lt.append(np.full(len(a), t))
            la.append(a)
            lb.append(b)
            lw.append(np.full(len(a), weight))
        self.lt = np.concatenate(lt).astype(np.int64) if lt else np.zeros(0, dtype=np.int64)
        self.la = np.vstack(la) if la else np.zeros((0, 2))
        self.lb = np.vstack(lb) if lb else np.zeros((0, 2))
        self.lweight = np.concatenate(lw) if lw else np.zeros(0)
        self.centre0 = centre0
        self.centre_sigma = centre_sigma
        self.acc_rot = math.radians(s.rotation_acceleration_deg)

    @property
    def size(self) -> int:
        return 3 + 4 * self.n

    @staticmethod
    def column(t: np.ndarray, k: int) -> np.ndarray:
        """Column of parameter ``k`` (0-2 rotation, 3 log focal) of frames ``t``."""
        return 3 + 4 * np.asarray(t) + k

    # -- robust residuals -------------------------------------------------------

    def keyframes(self, st: _State, jac: bool) -> _Block:
        m = len(self.kt)
        if not m:
            return _empty()
        rot, foc = st.rotations[self.kt], st.focals[self.kt]
        p = np.einsum("mij,mj->mi", rot, self.kworld - st.centre)
        front = p[:, 2] > 1e-6
        with np.errstate(divide="ignore", invalid="ignore"):
            uv = foc[:, None] * p[:, :2] / p[:, 2:3] + self.c
            seen = distort_each(uv, self.klens, self.width, self.height)
        ok = front & np.all(np.isfinite(seen), axis=1)
        r = np.where(ok[:, None], (seen - self.ktarget) * self.kweight[:, None], _BEHIND).ravel()
        if not jac:
            return _Block(r)
        eps = 1e-3
        with np.errstate(divide="ignore", invalid="ignore"):
            d = np.stack([(distort_each(uv + [eps, 0.0], self.klens, self.width, self.height) - seen) / eps,
                          (distort_each(uv + [0.0, eps], self.klens, self.width, self.height) - seen) / eps],
                         axis=2)
            dp = np.einsum("mij,mjk->mik", d, _projection_jacobian(p, foc))
            j_focal = np.einsum("mij,mj->mi", d, foc[:, None] * p[:, :2] / p[:, 2:3])
        j_rot = -np.einsum("mij,mjk->mik", dp, _skew(p))
        j_centre = -np.einsum("mij,mjk->mik", dp, rot)
        blocks = np.concatenate([j_centre, j_rot, j_focal[:, :, None]], axis=2)
        blocks = np.where(ok[:, None, None], blocks, 0.0) * self.kweight[:, None, None]
        cols = np.column_stack([np.zeros(m, dtype=np.int64), np.ones(m, dtype=np.int64), np.full(m, 2)]
                               + [self.column(self.kt, k) for k in range(4)])
        return _Block(r, *_triplets(blocks, cols))

    def flow(self, st: _State, jac: bool) -> _Block:
        m = len(self.lt)
        if not m:
            return _empty()
        t = self.lt
        f0, f1 = st.focals[t], st.focals[t + 1]
        rel = np.einsum("mij,mkj->mik", st.rotations[t + 1], st.rotations[t])  # R_{t+1} R_t^T
        d = np.column_stack([(self.la - self.c) / f0[:, None], np.ones(m)])
        q = np.einsum("mij,mj->mi", rel, d)
        front = q[:, 2] > 1e-6
        with np.errstate(divide="ignore", invalid="ignore"):
            pred = f1[:, None] * q[:, :2] / q[:, 2:3] + self.c
        r = np.where(front[:, None], (pred - self.lb) * self.lweight[:, None], _BEHIND).ravel()
        if not jac:
            return _Block(r)
        with np.errstate(divide="ignore", invalid="ignore"):
            dq = _projection_jacobian(q, f1)
            j_f1 = f1[:, None] * q[:, :2] / q[:, 2:3]
        # q = exp(phi_{t+1}) Q exp(-phi_t) d, and d depends on f_t.
        j_next = -np.einsum("mij,mjk->mik", dq, _skew(q))
        j_this = np.einsum("mij,mjk->mik", dq, np.einsum("mij,mjk->mik", rel, _skew(d)))
        dd = np.column_stack([-d[:, 0], -d[:, 1], np.zeros(m)])
        j_f0 = np.einsum("mij,mj->mi", dq, np.einsum("mij,mj->mi", rel, dd))
        blocks = np.concatenate([j_this, j_f0[:, :, None], j_next, j_f1[:, :, None]], axis=2)
        blocks = np.where(front[:, None, None], blocks, 0.0) * self.lweight[:, None, None]
        cols = np.column_stack([self.column(t, k) for k in range(4)] + [self.column(t + 1, k) for k in range(4)])
        return _Block(r, *_triplets(blocks, cols))

    # -- plain residuals ----------------------------------------------------------

    def plain(self, st: _State, jac: bool) -> _Block:
        s, n = self.s, self.n
        parts: list[np.ndarray] = []
        rows: list[np.ndarray] = []
        cols: list[np.ndarray] = []
        vals: list[np.ndarray] = []
        offset = 0

        def add(r_block: np.ndarray, entries: list[tuple[np.ndarray, np.ndarray, np.ndarray]]) -> None:
            nonlocal offset
            parts.append(r_block)
            for rr, cc, vv in entries:
                rows.append(np.asarray(rr) + offset)
                cols.append(np.asarray(cc))
                vals.append(np.asarray(vv, dtype=np.float64))
            offset += len(r_block)

        idx = np.arange(n)
        if n >= 3:
            q = np.einsum("nij,nkj->nik", st.rotations[1:], st.rotations[:-1])  # Q_t = R_{t+1} R_t^T
            rel = Rotation.from_matrix(q).as_rotvec()
            acc = ((rel[1:] - rel[:-1]) / self.acc_rot).ravel()
            mid = idx[1:-1]
            base = 3 * np.arange(len(mid))
            entries = []
            if jac:
                # With J = J_l^-1(rel_t): d rel_t = J d phi_{t+1} - J Q_t d phi_t,
                # and acc_t = rel_t - rel_{t-1}.
                jl = _left_jacobian_inverse(rel)
                after, before = jl[1:], jl[:-1]
                this = -np.einsum("mij,mjk->mik", after, q[1:]) - before
                prev = np.einsum("mij,mjk->mik", before, q[:-1])
                for frames, mats in ((mid + 1, after), (mid, this), (mid - 1, prev)):
                    for i in range(3):
                        for k in range(3):
                            entries.append((base + i, self.column(frames, k), mats[:, i, k] / self.acc_rot))
            add(acc, entries)
            lf = np.log(st.focals)
            z = s.zoom_acceleration
            line = np.arange(len(mid))
            add((lf[2:] - 2 * lf[1:-1] + lf[:-2]) / z,
                [(line, self.column(mid + 1, 3), np.full(len(mid), 1 / z)),
                 (line, self.column(mid, 3), np.full(len(mid), -2 / z)),
                 (line, self.column(mid - 1, 3), np.full(len(mid), 1 / z))])
        add((st.centre - self.centre0) / self.centre_sigma,
            [(np.arange(3), np.arange(3), np.full(3, 1 / self.centre_sigma))])
        held = Rotation.from_matrix(np.einsum("nij,nkj->nik", st.rotations, self.r0)).as_rotvec()
        hold = np.column_stack([held / s.hold_rotation, np.log(st.focals / self.f0) / s.hold_log_focal]).ravel()
        entries = [(4 * idx + 3, self.column(idx, 3), np.full(n, 1 / s.hold_log_focal))]
        if jac:
            jh = _left_jacobian_inverse(held) / s.hold_rotation
            entries += [(4 * idx + i, self.column(idx, k), jh[:, i, k]) for i in range(3) for k in range(3)]
        add(hold, entries)
        r = np.concatenate(parts)
        if not jac:
            return _Block(r)
        return _Block(r, np.concatenate(rows), np.concatenate(cols), np.concatenate(vals))

    # -- solving ------------------------------------------------------------------------

    def evaluate(self, st: _State, jac: bool = True) -> tuple[_Block, _Block]:
        k, f = self.keyframes(st, jac), self.flow(st, jac)
        r = np.concatenate([k.r, f.r])
        robust = _Block(r) if not jac else _Block(r, np.concatenate([k.rows, f.rows + len(k.r)]),
                                                  np.concatenate([k.cols, f.cols]),
                                                  np.concatenate([k.vals, f.vals]))
        return robust, self.plain(st, jac)

    def cost(self, robust: np.ndarray, plain: np.ndarray) -> float:
        """The Cauchy loss of the robust residuals plus the plain squares."""
        a = self.s.robust_scale
        return float(np.sum(a * a * np.log1p((robust / a) ** 2)) + np.sum(plain**2))

    def normal(self, robust: _Block, plain: _Block) -> tuple[sparse.csc_matrix, np.ndarray]:
        """``J^T W J`` and ``J^T W r``, with the Cauchy loss's weights
        (iteratively reweighted least squares)."""
        a = self.s.robust_scale
        w = 1.0 / (1.0 + (robust.r / a) ** 2)
        jr = sparse.csr_matrix((robust.vals, (robust.rows, robust.cols)), shape=(len(robust.r), self.size))
        jp = sparse.csr_matrix((plain.vals, (plain.rows, plain.cols)), shape=(len(plain.r), self.size))
        jw = sparse.diags(w) @ jr
        info = (jr.T @ jw + jp.T @ jp).tocsc()
        return info, jw.T @ robust.r + jp.T @ plain.r

    def solve(self, st: _State, iterations: int) -> tuple[_State, sparse.csc_matrix, np.ndarray]:
        """Levenberg-Marquardt on the reweighted normal equations. Returns the
        state, the information matrix there and the robust residuals."""
        robust, plain = self.evaluate(st)
        cost = self.cost(robust.r, plain.r)
        mu = 1e-4
        for _ in range(iterations):
            info, g = self.normal(robust, plain)
            diag = np.maximum(info.diagonal(), 1e-12)
            accepted = None
            for _ in range(10):
                try:
                    step = -sparse_linalg.spsolve((info + sparse.diags(mu * diag)).tocsc(), g)
                except RuntimeError:
                    step = None
                if step is not None and np.all(np.isfinite(step)):
                    trial = st.moved(step)
                    r_new, p_new = self.evaluate(trial, jac=False)
                    new_cost = self.cost(r_new.r, p_new.r)
                    if new_cost < cost:
                        accepted = (trial, new_cost, step)
                        break
                mu *= 10
            if accepted is None:
                break
            trial, new_cost, step = accepted
            gain = cost - new_cost
            st, cost = trial, new_cost
            mu = max(mu / 10, 1e-10)
            robust, plain = self.evaluate(st)
            if gain < 1e-8 * max(cost, 1.0) or float(np.max(np.abs(step))) < 1e-10:
                break
        info, _ = self.normal(robust, plain)
        return st, info, robust.r


def _covariance(information: sparse.spmatrix, scale: float) -> np.ndarray:
    """Inverse of the information matrix (dense), scaled by the residuals'
    spread."""
    info = information.toarray()
    info = (info + info.T) / 2
    ridge = 1e-12 * max(float(np.trace(info)) / len(info), 1e-12)
    try:
        factor = cho_factor(info + ridge * np.eye(len(info)))
        cov = cho_solve(factor, np.eye(len(info)))
    except np.linalg.LinAlgError:
        cov = np.linalg.pinv(info)
    return cov * scale**2


def disagreement(cal: KeyframeCalibration, cam: Camera, points: int = 60) -> float:
    """How far ``cam`` puts the keyframe's visible pitch from where the
    keyframe does: 90th percentile over it, px at the working width."""
    pitch, target = _grid(cal, points)
    if len(pitch) < 4:
        return float("inf")
    world = np.column_stack([pitch[:, 0], np.zeros(len(pitch)), pitch[:, 1]])
    seen = distort(target, cal.lens_k, cal.width, cal.height)
    mine, _ = cam.project(world)
    d = np.hypot(*(mine - seen).T)
    d = np.where(np.isfinite(d), d, _BEHIND)
    return float(np.percentile(d, 90)) * WORKING_WIDTH / cal.width


def initial_centre(anchors: Sequence[Anchor], floor_m: float) -> tuple[np.ndarray, float] | None:
    """Weighted median of the keyframes' own camera centres, and a prior
    sigma covering their spread."""
    pts, weights = [], []
    for a in anchors:
        cam = keyframe_camera(a.calibration)
        if cam is None or cam.centre[1] <= 0:
            continue
        sig = a.calibration.position_sigma_m
        spread = float(np.linalg.norm(sig)) if sig is not None and np.all(np.isfinite(sig)) else 5.0
        pts.append(cam.centre)
        weights.append(1.0 / max(spread, 0.5) ** 2 * (4.0 if a.calibration.source == "saved" else 1.0))
    if not pts:
        return None
    p, w = np.array(pts), np.array(weights)
    centre = np.empty(3)
    for i in range(3):
        order = np.argsort(p[:, i])
        cum = np.cumsum(w[order])
        centre[i] = p[order][np.searchsorted(cum, cum[-1] / 2), i]
    spread = float(1.4826 * np.median(np.linalg.norm(p - centre, axis=1))) if len(p) > 1 else 0.0
    return centre, max(floor_m, spread)


def keyframes_only(n: int, width: int, height: int, times: Sequence[float], anchors: Sequence[Anchor],
                   settings: SolveSettings = SolveSettings()) -> list[Camera] | None:
    """The camera of every frame from the keyframes alone, without flow:
    each keyframe refitted at the shared centre, then interpolated between
    them (``interpolate``) and held beyond the first and last. The
    evaluation's baseline for what the flow adds."""
    start = initial_centre(anchors, settings.centre_prior_floor_m)
    if start is None:
        return None
    centre = start[0]
    known: dict[int, tuple[np.ndarray, float, float]] = {}
    for a in sorted(anchors, key=lambda a: a.calibration.source != "saved"):
        cam = keyframe_camera(a.calibration)
        if cam is not None and a.t not in known:
            r, f, _ = pin(a.calibration, centre, cam, settings.keyframe_points)
            known[a.t] = (r, f, a.calibration.lens_k)
    if not known:
        return None
    order = sorted(known)
    rot, foc, lens = interpolate_poses([times[t] for t in order], np.stack([known[t][0] for t in order]),
                                       [known[t][1] for t in order], [known[t][2] for t in order], times[:n])
    return [Camera(float(foc[t]), rot[t], centre, width, height, float(lens[t])) for t in range(n)]


def solve_shot(n: int, width: int, height: int, times: Sequence[float], anchors: Sequence[Anchor],
               motions: Sequence[PairMotion | None], settings: SolveSettings = SolveSettings(),
               keep: set[int] | None = None) -> ShotSolution | None:
    """Fit the shot's camera. ``motions[t]`` is the pair ``t - 1 -> t`` (shot
    positions). ``keep``: keyframe keys never rejected (saved ones).
    ``None`` when no keyframe can anchor the track."""
    s = settings
    keep = keep or set()
    active = list(anchors)
    rejected: set[int] = set()
    miss: dict[int, float] = {}
    for _ in range(s.max_rejections + 1):
        result = _solve_once(n, width, height, times, active, motions, s)
        if result is None:
            return None
        sol, cams = result
        miss = {a.key: disagreement(a.calibration, cams[a.t]) for a in anchors}
        bad = [a for a in active if a.key not in keep and miss[a.key] > s.reject_px]
        if not bad or len(active) - len(bad) < 1:
            break
        worst = max(bad, key=lambda a: miss[a.key])
        drop = {a.key for a in bad if miss[a.key] > 2 * s.reject_px} | {worst.key}
        active = [a for a in active if a.key not in drop]
        rejected |= drop
    sol.disagreement = miss
    sol.rejected = rejected
    sol.anchors = sorted({a.t for a in active})
    return sol


def _solve_once(n: int, width: int, height: int, times: Sequence[float], anchors: Sequence[Anchor],
                motions: Sequence[PairMotion | None], s: SolveSettings
                ) -> tuple[ShotSolution, list[Camera]] | None:
    start = initial_centre(anchors, s.centre_prior_floor_m)
    if start is None:
        return None
    centre0, centre_sigma = start
    pinned: dict[int, tuple[np.ndarray, float]] = {}
    automatic_f, automatic_k = [], []
    for a in sorted(anchors, key=lambda a: a.calibration.source != "saved"):
        cam = keyframe_camera(a.calibration)
        if cam is None or a.t in pinned:
            continue
        r, f, _ = pin(a.calibration, centre0, cam, s.keyframe_points)
        pinned[a.t] = (r, f)
        if a.calibration.lens_measured:
            automatic_f.append(f)
            automatic_k.append(a.calibration.lens_k)
    if not pinned:
        return None
    curve = lens_curve(automatic_f, automatic_k)
    # Lens per frame from a first pass of the flow (it needs focal lengths).
    f_guess = np.full(n, float(np.median([f for _, f in pinned.values()])))
    lens = curve(f_guess)
    pairs, linked = _links(motions, lens, width, height)
    r0, f0 = start_track(n, pinned, pairs, width, height, times)
    lens = curve(f0)
    pairs, linked = _links(motions, lens, width, height)
    r0, f0 = start_track(n, pinned, pairs, width, height, times)

    problem = _Problem(n, width, height, r0, f0, anchors, pairs, lens, centre0, centre_sigma, s)
    state, information, robust = problem.solve(_State(centre0.copy(), r0.copy(), f0.copy()), s.max_iterations)
    centre, rot, foc = state.centre, state.rotations, state.focals
    lens = curve(foc)
    scale = max(1.0, float(np.median(np.abs(robust))) / 0.6745) if len(robust) else 1.0
    cov = _covariance(information, scale * s.uncertainty_inflation)
    var = np.maximum(np.diag(cov), 0.0)
    blocks = var[3:].reshape(n, 4)
    solution = ShotSolution(
        centre=centre, centre_sigma=np.sqrt(var[:3]), rotations=rot, focals=foc, lens=lens,
        rotation_sigma=np.sqrt(blocks[:, :3]), log_focal_sigma=np.sqrt(blocks[:, 3]), disagreement={},
        rejected=set(), linked=linked)
    cams = [solution.camera(t, width, height) for t in range(n)]
    solution.image_sigma = np.array([image_sigma(cams[t], cov, t) for t in range(n)])
    return solution, cams


def image_sigma(cam: Camera, cov: np.ndarray, t: int, grid: tuple[int, int] = (5, 3)) -> float:
    """One-sigma uncertainty of where the visible ground lands in frame
    ``t`` (90th percentile over it, px): the covariance of the centre and
    of the frame's rotation and focal length, cross terms included (a long
    lens trades focal length against distance, which moves the camera but
    hardly the pitch), propagated through the projection."""
    w, h = cam.width, cam.height
    us, vs = np.meshgrid(np.linspace(0.1, 0.9, grid[0]) * w, np.linspace(0.3, 0.95, grid[1]) * h)
    world = cam.to_plane(np.column_stack([us.ravel(), vs.ravel()]))
    world = world[np.all(np.isfinite(world), axis=1) & (np.linalg.norm(world - cam.centre, axis=1) < 400)]
    if not len(world):
        return float("nan")
    base, _ = cam.project(world)
    idx = [0, 1, 2, *range(3 + 4 * t, 7 + 4 * t)]
    sub = cov[np.ix_(idx, idx)]
    steps = [0.01] * 3 + [1e-5] * 4
    jac = np.zeros((2 * len(world), 7))
    for j, eps in enumerate(steps):
        centre, rot, focal = cam.centre.copy(), cam.rotation, cam.focal_px
        if j < 3:
            centre[j] += eps
        elif j < 6:
            omega = np.zeros(3)
            omega[j - 3] = eps
            rot = Rotation.from_rotvec(omega).as_matrix() @ rot
        else:
            focal = focal * math.exp(eps)
        moved, _ = Camera(focal, rot, centre, w, h, cam.lens_k).project(world)
        jac[:, j] = ((moved - base) / eps).ravel()
    var = np.einsum("ij,jk,ik->i", jac, sub, jac).reshape(-1, 2).sum(axis=1)
    return float(np.percentile(np.sqrt(np.maximum(var, 0.0)), 90))

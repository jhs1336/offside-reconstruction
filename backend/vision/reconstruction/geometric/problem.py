"""The energy approach B minimises, as weighted least squares.

    E = w_r E_reprojection + w_b E_bone + w_g E_ground + w_p E_pose + w_t E_temporal

Each term is a sum of squared residuals, each residual already divided by
its spread (``sigma``), so a term is a negative log-likelihood up to a
constant and the weights say how far each one is trusted. Residuals that
can be outliers (a 2D landmark on the wrong person, a kick's foot) are
made robust: quadratic up to ``c`` spreads, then linear (pseudo-Huber,
written as a residual so ``scipy.optimize.least_squares`` sees plain
squares).

**Unknowns** (``Layout``): every joint's world position in every frame of
the window, the person's stature (its log) and one length factor per bone
group (``skeleton.GROUPS``), shared by all frames. Joint positions are
offsets from the first skeleton, which keeps the numbers small.

**Terms:**

- ``reprojection``: each joint projected through its frame's camera (the
  lens removed beforehand) against the 2D landmark, in pixels over the
  landmark's spread: ``pixel_sigma`` of the box height over the square
  root of its confidence;
- ``bone``: each bone's length in each frame against the person's length
  for its group (``BONE_SIGMA_M``); the group factors and the stature
  against their priors (counted once per frame, ``PRIOR_PER_FRAME``);
  neck and pelvis near the middle of the shoulders and of the hips;
- ``ground``: no joint below its lowest height (soles on the pitch, ankles
  above it); the lower foot's sole (the mean height of its heel and toes)
  on the pitch, or at the airborne height ground positions found; a foot
  known to be planted on it; the
  feet's horizontal centre at the person's ground position, within its
  covariance;
- ``pose``: joint limits (a knee bends backwards, an elbow and a knee do
  not fold past 150-160 degrees, a hip does not swing far behind or
  across, shoulders twist at most 60 degrees from the hips, the trunk
  leans at most 70 degrees, the nose is in front of the neck, the ankle
  stays within its range and the small toe outside the big one), each
  zero inside its range; a soft pull of the trunk towards upright
  (``lean_sigma``); and a weak pull of
  every limb's direction, in the body's own axes, towards the standing
  template (``neutral_sigma_m``), which only decides what the image and
  the other terms leave open;
- ``temporal``: each joint's acceleration between neighbouring frames
  against a typical largest one (``skeleton.ACCELERATION``), robust so a
  kick is not smoothed away; and the pelvis no faster than
  ``max_speed_m_s``.

Ground contact fixes the depth of the feet (their rays meet the pitch);
bone lengths carry it up the body, each bone up to a two-way choice
(towards or away from the camera). Those choices are what the pose terms,
the neighbouring frames and the hypotheses (``solve``) are for.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field

import numpy as np
from scipy import sparse

from backend.vision.calibration.camera_model.camera import Camera
from backend.vision.calibration.hybrid_calibration.lens import undistort
from backend.vision.pose.landmarks import INDEX, LANDMARKS

from .skeleton import (
    ACCELERATION,
    BONES,
    DEFAULT_STATURE,
    FOOT_POINTS,
    GROUP_INDEX,
    GROUPS,
    J,
    LOG_SIGMA,
    MIDPOINTS,
    MIN_HEIGHT,
    MIN_HEIGHT_OTHER,
    STATURE_PRIOR,
    SUPPORT,
    TEMPLATE,
    TREE,
)

TERMS: tuple[str, ...] = ("reprojection", "bone", "ground", "pose", "temporal")
_EPS = 1e-5
#: How far a bone's length in one frame may be from the person's: the 2D
#: landmarks' noise and where a keypoint sits on its joint. Tighter (1.5
#: cm was tried) made the window's shared lengths as long as the longest
#: noisy projection, and the body too big and too near the camera.
BONE_SIGMA_M = 0.05
PENETRATION_SIGMA_M = 0.01
RIDGE_SIGMA_M = 100.0
#: The stature and length priors count once per frame of the window, so
#: that many frames of noisy 2D (whose projected bones are longer than the
#: true ones on average) do not outweigh them: without it, the fitted
#: stature grew with the window (synthetic sequences, 1.5 px noise).
PRIOR_PER_FRAME = True
GROUPS_PER_FRAME = False
#: Bones left out of the neutral pull: the torso defines the body's axes.
_FRAME_GROUPS = {"torso", "hip_half"}


@dataclass(frozen=True)
class Weights:
    reprojection: float = 1.0
    bone: float = 1.0
    ground: float = 1.0
    pose: float = 1.0
    temporal: float = 1.0

    def of(self, term: str) -> float:
        return float(getattr(self, term))


@dataclass(frozen=True)
class GeometricSettings:
    weights: Weights = field(default_factory=Weights)
    #: 2D landmarks below this confidence are not used.
    min_confidence: float = 0.3
    #: A landmark's spread: this share of the box height, over the square
    #: root of its confidence, and at least ``min_pixel_sigma``.
    pixel_sigma: float = 0.02
    min_pixel_sigma: float = 1.0
    #: Landmarks given as a nearby marker (SynthPose's heel and small toe),
    #: and the derived neck and pelvis, get this many times the spread.
    loose_factor: float = 1.5
    #: Robust scales, in spreads.
    reprojection_robust: float = 3.0
    temporal_robust: float = 2.0
    ground_robust: float = 3.0
    neutral_sigma_m: float = 0.3
    #: Spread of the trunk's lean from the vertical, as the sine of the
    #: angle (0.17: about 10 degrees). The image shows a lean across its
    #: view and overrides this; a lean along the camera's ray it cannot
    #: see, and there small forces set it. At 25 degrees every player of a
    #: real incident (camera 10 degrees above them) leaned towards the
    #: camera, median 10.6 degrees, most of them backwards against their
    #: running direction; at 10 degrees, median 3.0, with the same
    #: reprojection. A sprinter's or a falling player's lean along the ray
    #: comes out too small.
    lean_sigma: float = 0.17
    #: A body's centre does not move faster than this (m/s): beyond it,
    #: the temporal term's pelvis speed is penalised (1 m/s spread). The
    #: acceleration alone leaves a steady drift along the camera's ray free.
    max_speed_m_s: float = 10.0
    #: The lower sole against the pitch (or the airborne height). Tight:
    #: ground contact is what fixes the body's depth (5 cm let noisy 2D
    #: pull the body 5-20 cm towards the camera in synthetic tests). A
    #: runner's flight phase (both feet a few cm up) is pulled down; the
    #: robust scale (``ground_robust``) limits how hard.
    contact_sigma_m: float = 0.02
    airborne_sigma_m: float = 0.1
    planted_sigma_m: float = 0.02
    #: Added (in quadrature) to the ground position's own spread: the
    #: feet's centre is defined a little differently there.
    ground_extra_m: float = 0.1
    #: Spread of a ground position the user placed by hand.
    clicked_sigma_m: float = 0.15
    #: Look for other 3D solutions (depth flips, left/right swaps).
    hypotheses: bool = True
    #: Each bone group's length as a share of the stature
    #: (``skeleton.GROUPS``); groups not given, or ``None``, take the
    #: template's (``skeleton.TEMPLATE``). ``proportions`` holds ones
    #: measured for a 2D model's keypoint definitions.
    proportions: dict[str, float] | None = None
    #: Multiplies every group's prior spread (``skeleton.LOG_SIGMA``): large
    #: to let the frames, not the proportions, decide the lengths.
    proportion_prior_scale: float = 1.0
    #: Alternatives within this much energy of the best are kept as
    #: plausible (about a likelihood ratio of 1/20).
    plausible_delta: float = 6.0
    #: Another solution replaces the first fit only when its energy is
    #: lower by more than this; nearer ones are kept as alternatives.
    switch_delta: float = 6.0
    max_nfev: int = 100


@dataclass(frozen=True)
class GroundEvidence:
    """Where the pipeline puts the person in one frame (``ground_positions``)."""

    pitch_m: tuple[float, float]
    #: One-sigma covariance (m^2) of ``pitch_m``.
    covariance_m2: tuple[tuple[float, float], tuple[float, float]]
    method: str | None = None
    #: The lower foot's height while known to be airborne; ``None``: not
    #: known to be off the ground.
    airborne_height_m: float | None = None
    #: Each foot (left, right) known to be on the pitch (``True``), off it
    #: (``False``), or not known (``None``).
    planted: tuple[bool | None, bool | None] = (None, None)


@dataclass(frozen=True)
class FrameObservation:
    """One frame of a person's window."""

    frame_index: int
    time_s: float
    camera: Camera
    #: Canonical landmarks ``(J, 3)``: frame pixels (lens included) and
    #: confidence; NaN where missing. ``None``: no 2D in this frame.
    landmarks: np.ndarray | None
    box: tuple[float, float, float, float]
    ground: GroundEvidence | None = None
    #: Landmark indices given as nearby markers or derived (looser).
    loose: frozenset[int] = frozenset()


@dataclass(frozen=True)
class PersonWindow:
    key: str
    class_name: str
    #: In time order.
    frames: tuple[FrameObservation, ...]
    #: Index in ``frames`` of the incident frame.
    centre: int


@dataclass(frozen=True)
class Layout:
    frames: int

    @property
    def joints(self) -> int:
        return self.frames * J

    @property
    def size(self) -> int:
        return self.joints * 3 + 1 + len(GROUPS)

    @property
    def stature_index(self) -> int:
        return self.joints * 3

    def joint(self, t: int, j: int) -> int:
        return t * J + j


def robust(r: np.ndarray, c: float | None) -> np.ndarray:
    """Pseudo-Huber as a residual: ``r`` for small values, growing as
    ``sqrt(2 c |r|)`` for large ones (``None``: plain)."""
    if c is None:
        return r
    # c * sqrt(2 (q - 1)) with q = sqrt(1 + (r/c)^2), written without the
    # cancellation of q - 1 for small r.
    q = np.sqrt(1.0 + (r / c) ** 2)
    return r * np.sqrt(2.0 / (1.0 + q))


@dataclass
class Block:
    term: str
    #: ``(M, k)`` joint indices (``Layout.joint``) each row reads.
    idx: np.ndarray
    #: ``fn(P (M, k, 3), g (1 + G,)) -> (M, r)``, whitened, before weighting.
    fn: Callable[[np.ndarray, np.ndarray], np.ndarray]
    uses_globals: bool = False
    #: Optional analytic Jacobian ``(P, g) -> (dP (M, r, k, 3), dg (M, r, 1 + G) or None)``.
    jac: Callable | None = None
    label: str = ""

    def residuals(self, X: np.ndarray, g: np.ndarray) -> np.ndarray:
        return self.fn(X[self.idx], g)


class Problem:
    """One person's window as residual blocks over ``Layout``."""

    def __init__(self, person: PersonWindow, X0: np.ndarray, settings: GeometricSettings,
                 swap: tuple[tuple[int, int], ...] = ()) -> None:
        self.person = person
        self.settings = settings
        self.layout = Layout(len(person.frames))
        self.X0 = np.asarray(X0, np.float64).reshape(self.layout.frames, J, 3)
        mu, sigma = STATURE_PRIOR.get(person.class_name, DEFAULT_STATURE)
        self.stature_prior = (mu, sigma)
        self.h0 = float(np.log(mu))
        self.swap = swap
        #: How many frames' worth the stature and length priors count for.
        self._prior_frames = float(self.layout.frames) if PRIOR_PER_FRAME else 1.0
        self._group_scale = np.sqrt(float(self.layout.frames)) if GROUPS_PER_FRAME else 1.0
        #: Each group's share of the stature, and its prior's spread.
        self.ratio = group_ratios(settings.proportions)
        self._group_sigma = _GROUP_SIGMA * settings.proportion_prior_scale
        self.targets = [_pinhole_targets(f, settings, swap) for f in person.frames]
        self.blocks: list[Block] = []
        self._reprojection()
        self._bones()
        self._ground()
        self._pose()
        self._temporal()
        self._structure()

    # ---------------------------------------------------------------- state

    def unpack(self, v: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Joint positions ``(T * J, 3)`` and globals ``(1 + G,)`` (log
        stature offset from the prior mean, group factors)."""
        n = self.layout.joints * 3
        return self.X0.reshape(-1, 3) + v[:n].reshape(-1, 3), v[n:]

    def stature(self, g: np.ndarray) -> float:
        return float(np.exp(self.h0 + g[0]))

    def lengths(self, g: np.ndarray) -> np.ndarray:
        """Each group's length (m)."""
        return np.array([self.stature(g) * self.ratio[i] * np.exp(g[1 + i]) for i in range(len(GROUPS))])

    # -------------------------------------------------------------- residual

    def residuals(self, v: np.ndarray) -> np.ndarray:
        X, g = self.unpack(v)
        parts = [np.sqrt(self.settings.weights.of(b.term)) * b.residuals(X, g).ravel() for b in self.blocks]
        parts.append(self._prior(g))
        parts.append(self._ridge(v))
        return np.concatenate(parts)

    def _prior(self, g: np.ndarray) -> np.ndarray:
        wb = np.sqrt(self.settings.weights.bone)
        ws = np.sqrt(self.settings.weights.bone * self._prior_frames)
        mu, sigma = self.stature_prior
        return np.concatenate([[ws * (self.stature(g) - mu) / sigma], wb * g[1:] / self._group_sigma * self._group_scale])

    def _ridge(self, v: np.ndarray) -> np.ndarray:
        """A negligible pull of every joint towards the first skeleton
        (``RIDGE_SIGMA_M``), so that a term weighted to zero cannot leave
        the problem without a unique solution. Not counted in any term."""
        return v[:self.layout.joints * 3] / RIDGE_SIGMA_M

    def energies(self, v: np.ndarray) -> dict[str, float]:
        """Each term's weighted sum of squares (the stature and length
        priors count as ``bone``)."""
        X, g = self.unpack(v)
        out = {t: 0.0 for t in TERMS}
        for b in self.blocks:
            out[b.term] += self.settings.weights.of(b.term) * float((b.residuals(X, g) ** 2).sum())
        out["bone"] += float((self._prior(g) ** 2).sum())
        return out

    def _structure(self) -> None:
        """The Jacobian's fixed sparsity: every block's rows and columns,
        whatever the values (entries a row reads twice are summed)."""
        rows, cols = [], []
        offset = 0
        G = 1 + len(GROUPS)
        size = self.layout.size
        X, g = self.unpack(np.zeros(size))
        self._shapes: list[tuple[int, int]] = []
        for b in self.blocks:
            M, k = b.idx.shape
            r = b.fn(X[b.idx], g).shape[-1]
            row = offset + np.arange(M)[:, None, None, None] * r + np.arange(r)[None, :, None, None]
            col = b.idx[:, None, :, None] * 3 + np.arange(3)[None, None, None, :]
            row, col = np.broadcast_arrays(row, col)
            rows.append(row.ravel())
            cols.append(col.ravel())
            if b.uses_globals:
                rows.append(np.repeat(offset + np.arange(M * r), G))
                cols.append(np.tile(self.layout.stature_index + np.arange(G), M * r))
            self._shapes.append((M, r))
            offset += M * r
        n = len(GROUPS)
        rows.append(offset + np.arange(1 + n))
        cols.append(self.layout.stature_index + np.arange(1 + n))
        offset += 1 + n
        m = self.layout.joints * 3
        rows.append(offset + np.arange(m))
        cols.append(np.arange(m))
        offset += m
        self.rows = offset
        lin = np.concatenate(rows) * size + np.concatenate(cols)
        unique, self._inverse = np.unique(lin, return_inverse=True)
        self._indices = (unique % size).astype(np.int32)
        self._indptr = np.searchsorted(unique // size, np.arange(offset + 1)).astype(np.int32)
        self._nnz = len(unique)

    def jacobian(self, v: np.ndarray) -> sparse.csr_matrix:
        X, g = self.unpack(v)
        vals = []
        for b, (M, r) in zip(self.blocks, self._shapes):
            P = X[b.idx]
            if b.jac is not None:
                dP, dg = b.jac(P, g)
            else:
                dP, dg = _numeric(b.fn, P, g, b.uses_globals)
            w = np.sqrt(self.settings.weights.of(b.term))
            vals.append(w * np.broadcast_to(dP, (M, r) + dP.shape[2:]).ravel())
            if b.uses_globals:
                vals.append(w * dg.reshape(M * r, -1).ravel())
        wb = np.sqrt(self.settings.weights.bone)
        _, sigma = self.stature_prior
        ws = np.sqrt(self.settings.weights.bone * self._prior_frames)
        vals.append(np.concatenate([[ws * self.stature(g) / sigma], wb / self._group_sigma * self._group_scale]))
        vals.append(np.full(self.layout.joints * 3, 1.0 / RIDGE_SIGMA_M))
        data = np.bincount(self._inverse, weights=np.concatenate(vals), minlength=self._nnz)
        return sparse.csr_matrix((data, self._indices, self._indptr), shape=(self.rows, self.layout.size))

    # ---------------------------------------------------------------- blocks

    def _add(self, term: str, idx, fn, uses_globals: bool = False, jac=None, label: str = "") -> None:
        idx = np.asarray(idx, np.int64)
        if idx.size == 0:
            return
        self.blocks.append(Block(term, idx.reshape(len(idx), -1), fn, uses_globals, jac, label))

    def _reprojection(self) -> None:
        L = self.layout
        idx, uv, sig, Rs, Cs, fs, cs = [], [], [], [], [], [], []
        for t, (f, tg) in enumerate(zip(self.person.frames, self.targets)):
            if tg is None:
                continue
            pts, sigma = tg
            cam = f.camera
            for j in range(J):
                if np.isfinite(pts[j, 0]):
                    idx.append([L.joint(t, j)])
                    uv.append(pts[j])
                    sig.append(sigma[j])
                    Rs.append(cam.rotation)
                    Cs.append(cam.centre)
                    fs.append(cam.focal_px)
                    cs.append(cam.principal_point)
        if not idx:
            return
        uv, sig = np.array(uv), np.array(sig)
        Rs, Cs, fs, cs = np.array(Rs), np.array(Cs), np.array(fs), np.array(cs)
        c = self.settings.reprojection_robust

        def project(P):
            q = np.einsum("mij,mj->mi", Rs, P[:, 0] - Cs)
            z = np.maximum(q[:, 2], 0.1)
            return q, z, fs[:, None] * q[:, :2] / z[:, None] + cs

        def fn(P, g):
            _, _, p = project(P)
            return robust((p - uv) / sig[:, None], c)

        def jac(P, g):
            q, z, p = project(P)
            e = (p - uv) / sig[:, None]
            # d pixel / d camera point, then through R.
            d = np.zeros((len(P), 2, 3))
            d[:, 0, 0] = fs / z
            d[:, 1, 1] = fs / z
            d[:, :, 2] = -fs[:, None] * q[:, :2] / z[:, None] ** 2
            dpix = np.einsum("mac,mcj->maj", d, Rs) / sig[:, None, None]
            scale = _robust_slope(e, c)
            return (scale[:, :, None] * dpix)[:, :, None, :], None

        self._add("reprojection", idx, fn, jac=jac, label="landmarks")

    def _bones(self) -> None:
        L = self.layout
        T = L.frames
        pairs = np.array([b.ij for b in BONES])
        groups = np.array([GROUP_INDEX[b.group] for b in BONES])
        idx = np.array([[L.joint(t, i), L.joint(t, j)] for t in range(T) for i, j in pairs])
        grp = np.tile(groups, T)
        ratio = self.ratio[grp]
        h0 = self.h0

        def length(g):
            return np.exp(h0 + g[0]) * ratio * np.exp(g[1:][grp])

        def fn(P, g):
            d = np.linalg.norm(P[:, 1] - P[:, 0], axis=1)
            return ((d - length(g)) / BONE_SIGMA_M)[:, None]

        def jac(P, g):
            diff = P[:, 1] - P[:, 0]
            d = np.maximum(np.linalg.norm(diff, axis=1), 1e-9)
            u = diff / d[:, None] / BONE_SIGMA_M
            dP = np.stack([-u, u], axis=1)[:, None]
            Lg = length(g) / BONE_SIGMA_M
            dg = np.zeros((len(P), 1, len(g)))
            dg[:, 0, 0] = -Lg
            dg[np.arange(len(P)), 0, 1 + grp] = -Lg
            return dP, dg

        self._add("bone", idx, fn, uses_globals=True, jac=jac, label="lengths")
        mid = np.array([[INDEX[j], INDEX[a], INDEX[b], INDEX[o]] for j, a, b, o, _, _ in MIDPOINTS])
        across = np.tile(np.array([m[4] for m in MIDPOINTS]), T)
        along = np.tile(np.array([m[5] for m in MIDPOINTS]), T)
        idx = np.array([[L.joint(t, k) for k in row] for t in range(T) for row in mid])

        def fn_mid(P, g):
            centre = (P[..., 1, :] + P[..., 2, :]) / 2
            axis = _unit(centre - P[..., 3, :])
            d = P[..., 0, :] - centre
            a = _dot(d, axis)
            return np.concatenate([(d - a[..., None] * axis) / across[:, None], (a / along)[..., None]], axis=-1)

        jac_mid = None
        self._add("bone", idx, fn_mid, jac=jac_mid, label="midpoints")

    def _ground(self) -> None:
        L = self.layout
        T = L.frames
        s = self.settings
        floor = np.array([MIN_HEIGHT.get(n, MIN_HEIGHT_OTHER) for n in LANDMARKS])
        idx = np.array([[L.joint(t, j)] for t in range(T) for j in range(J)])
        lo = np.tile(floor, T)

        def fn_pen(P, g):
            return (np.maximum(0.0, lo - P[:, 0, 1]) / PENETRATION_SIGMA_M)[:, None]

        def jac_pen(P, g):
            dP = np.zeros((len(P), 1, 1, 3))
            dP[:, 0, 0, 1] = np.where(lo - P[:, 0, 1] > 0, -1.0 / PENETRATION_SIGMA_M, 0.0)
            return dP, None

        self._add("ground", idx, fn_pen, jac=jac_pen, label="penetration")

        feet = FOOT_POINTS["left"] + FOOT_POINTS["right"]
        c_idx, c_target, c_sigma = [], [], []
        p_idx = []
        s_idx, s_target, s_white = [], [], []
        for t, f in enumerate(self.person.frames):
            ge = f.ground
            airborne = ge is not None and ge.airborne_height_m is not None
            c_idx.append([L.joint(t, j) for j in feet])
            c_target.append(ge.airborne_height_m if airborne else 0.0)
            c_sigma.append(s.airborne_sigma_m if airborne else s.contact_sigma_m)
            if ge is None:
                continue
            for side, planted in zip(("left", "right"), ge.planted):
                if planted:
                    p_idx.append([L.joint(t, j) for j in FOOT_POINTS[side]])
            cov = np.asarray(ge.covariance_m2, np.float64)
            if ge.method == "clicked":
                cov = np.eye(2) * s.clicked_sigma_m ** 2
            cov = cov + np.eye(2) * s.ground_extra_m ** 2
            s_idx.append([L.joint(t, j) for j in SUPPORT])
            s_target.append(ge.pitch_m)
            s_white.append(np.linalg.inv(np.linalg.cholesky(cov)))
        c_target, c_sigma = np.array(c_target), np.array(c_sigma)

        def fn_contact(P, g):
            # Each foot's sole height (its three points' mean: the minimum of
            # noisy points would be biased low, towards the camera), the lower
            # of the two feet on the pitch.
            soles = np.stack([P[..., :3, 1].mean(-1), P[..., 3:, 1].mean(-1)], axis=-1)
            return robust(((_softmin(soles) - c_target) / c_sigma)[..., None], s.ground_robust)

        self._add("ground", c_idx, fn_contact, label="contact")

        def fn_soles(P, g):
            soles = np.stack([P[..., :3, 1].mean(-1), P[..., 3:, 1].mean(-1)], axis=-1)
            return np.maximum(0.0, -soles) / PENETRATION_SIGMA_M

        self._add("ground", c_idx, fn_soles, label="soles")

        def fn_planted(P, g):
            return (P[..., 1].mean(-1) / s.planted_sigma_m)[..., None]

        self._add("ground", p_idx, fn_planted, label="planted")
        if s_idx:
            target, white = np.array(s_target), np.array(s_white)
            n = len(SUPPORT)

            def fn_support(P, g):
                e = P[:, :, [0, 2]].mean(axis=1) - target
                return robust(np.einsum("mij,mj->mi", white, e), s.ground_robust)

            def jac_support(P, g):
                e = np.einsum("mij,mj->mi", white, P[:, :, [0, 2]].mean(axis=1) - target)
                slope = _robust_slope(e, s.ground_robust)
                dP = np.zeros((len(P), 2, n, 3))
                dP[:, :, :, 0] = (slope[:, :, None] * white[:, :, 0][:, :, None]) / n
                dP[:, :, :, 2] = (slope[:, :, None] * white[:, :, 1][:, :, None]) / n
                return dP, None

            self._add("ground", s_idx, fn_support, jac=jac_support, label="ground position")

    def _pose(self) -> None:
        L = self.layout
        T = L.frames
        s = self.settings
        base = [INDEX[n] for n in ("pelvis", "left_hip", "right_hip", "neck")]

        def rows(extra: list[list[str]]) -> np.ndarray:
            return np.array([[L.joint(t, j) for j in base + [INDEX[n] for n in e]] for t in range(T) for e in extra])

        def axes(P):
            """Body axes (left, up, forward) from the first four points."""
            up = _unit(P[..., 3, :] - P[..., 0, :])
            left = P[..., 1, :] - P[..., 2, :]
            left = _unit(left - _dot(left, up)[..., None] * up)
            return left, up, np.cross(left, up)

        hinge = np.maximum
        sides = ("left", "right")
        sign = np.tile(np.array([1.0, -1.0]), T)

        # Knees bend backwards and not past 160 degrees; hips do not swing
        # far behind or across.
        legs = rows([[f"{sd}_hip", f"{sd}_knee", f"{sd}_ankle"] for sd in sides])

        def fn_legs(P, g):
            left, _, fwd = axes(P)
            a, b = _unit(P[..., 5, :] - P[..., 4, :]), _unit(P[..., 6, :] - P[..., 5, :])
            al = _dot(a, left) * sign
            return np.stack([
                hinge(0, -_dot(np.cross(a, b), left) - 0.1) / 0.1,
                hinge(0, -0.94 - _dot(a, b)) / 0.1,
                hinge(0, -0.7 - _dot(a, fwd)) / 0.1,
                hinge(0, -0.5 - al) / 0.1,
                hinge(0, al - 0.87) / 0.1,
            ], axis=-1)

        self._add("pose", legs, fn_legs, label="knees and hips")

        arms = rows([[f"{sd}_shoulder", f"{sd}_elbow", f"{sd}_wrist"] for sd in sides])

        def fn_arms(P, g):
            a, b = _unit(P[..., 5, :] - P[..., 4, :]), _unit(P[..., 6, :] - P[..., 5, :])
            return (hinge(0, -0.87 - _dot(a, b)) / 0.1)[..., None]

        self._add("pose", arms, fn_arms, label="elbows")

        trunk = rows([["left_shoulder", "right_shoulder", "nose", "left_ear", "right_ear"]])

        def fn_trunk(P, g):
            left, up, fwd = axes(P)
            sh = _unit(P[..., 4, :] - P[..., 5, :])
            return np.stack([
                hinge(0, 0.5 - _dot(sh, left)) / 0.1,
                hinge(0, 0.34 - up[..., 1]) / 0.2,
                # Upright, softly: the trunk's tilt in depth is invisible
                # in the image and would otherwise drift.
                up[..., 0] / s.lean_sigma,
                up[..., 2] / s.lean_sigma,
                hinge(0, -0.02 - _dot(P[..., 6, :] - P[..., 3, :], fwd)) / 0.02,
                hinge(0, -_dot(P[..., 7, :] - P[..., 8, :], left)) / 0.02,
            ], axis=-1)

        self._add("pose", trunk, fn_trunk, label="trunk and head")

        feet = rows([[f"{sd}_knee", f"{sd}_ankle", f"{sd}_heel", f"{sd}_big_toe", f"{sd}_small_toe"]
                     for sd in sides])
        Y = np.array([0.0, 1.0, 0.0])

        def fn_feet(P, g):
            _, _, fwd = axes(P)
            d = _unit(P[..., 5, :] - P[..., 4, :])
            foot = _unit(P[..., 7, :] - P[..., 6, :])
            c = _dot(d, foot)
            lat = _unit(np.cross(Y, foot))
            # Shank down against heel-to-toe: 0 standing; toes pointed
            # (plantarflexion) raise it, about 0.77 at 50 degrees; pulled up
            # (dorsiflexion) lowers it, about -0.34 at 20 degrees.
            return np.stack([
                hinge(0, -0.45 - c) / 0.1,
                hinge(0, c - 0.85) / 0.1,
                hinge(0, -0.5 - _dot(foot, fwd)) / 0.2,
                hinge(0, -0.01 - sign * _dot(P[..., 8, :] - P[..., 7, :], lat)) / 0.01,
            ], axis=-1)

        self._add("pose", feet, fn_feet, label="ankles and feet")

        # The neutral pull: every limb's direction, in the body's axes,
        # towards the template's.
        limbs = [b for b in TREE if b.group not in _FRAME_GROUPS]
        ref = np.array([TEMPLATE[INDEX[b.child]] - TEMPLATE[INDEX[b.parent]] for b in limbs])
        ref = np.tile(_unit(ref), (T, 1))
        neutral = rows([[b.parent, b.child] for b in limbs])

        def fn_neutral(P, g):
            left, up, fwd = axes(P)
            d = P[..., 5, :] - P[..., 4, :]
            local = np.stack([_dot(d, left), _dot(d, up), _dot(d, fwd)], axis=-1)
            return (local - np.linalg.norm(d, axis=-1, keepdims=True) * ref) / s.neutral_sigma_m

        self._add("pose", neutral, fn_neutral, label="neutral")

    def _temporal(self) -> None:
        L = self.layout
        T = L.frames
        if T < 2:
            return
        times = np.array([f.time_s for f in self.person.frames])
        idx, k0, k1, sig = [], [], [], []
        acc = np.array([ACCELERATION[n] for n in LANDMARKS], np.float64)
        for t in range(1, T - 1):
            d0, d1 = times[t] - times[t - 1], times[t + 1] - times[t]
            if d0 <= 1e-6 or d1 <= 1e-6:
                continue
            for j in range(J):
                idx.append([L.joint(t - 1, j), L.joint(t, j), L.joint(t + 1, j)])
                k0.append(d0)
                k1.append(d1)
                sig.append(acc[j])
        pelvis = INDEX["pelvis"]
        pairs, gaps = [], []
        for t in range(T - 1):
            dt = times[t + 1] - times[t]
            if dt > 1e-6:
                pairs.append([L.joint(t, pelvis), L.joint(t + 1, pelvis)])
                gaps.append(dt)
        gaps = np.array(gaps)
        vmax = self.settings.max_speed_m_s

        def fn_speed(P, g):
            speed = np.linalg.norm(P[..., 1, :] - P[..., 0, :], axis=-1) / gaps
            return np.maximum(0.0, speed - vmax)[..., None]

        self._add("temporal", pairs, fn_speed, label="speed")
        if not idx:
            return
        d0, d1, sig = np.array(k0), np.array(k1), np.array(sig)
        # Acceleration = c0 X[t-1] + c1 X[t] + c2 X[t+1].
        c0 = 2 / (d0 * (d0 + d1))
        c2 = 2 / (d1 * (d0 + d1))
        c1 = -(c0 + c2)
        coef = np.stack([c0, c1, c2], axis=1) / sig[:, None]
        c = self.settings.temporal_robust

        def fn(P, g):
            return robust(np.einsum("mk,mkd->md", coef, P), c)

        def jac(P, g):
            e = np.einsum("mk,mkd->md", coef, P)
            slope = _robust_slope(e, c)
            dP = slope[:, :, None, None] * coef[:, None, :, None] * np.eye(3)[None, :, None, :]
            return dP, None

        self._add("temporal", idx, fn, jac=jac, label="acceleration")


_GROUP_RATIO: dict[str, float] = {}
for _b in BONES:
    _GROUP_RATIO.setdefault(_b.group, _b.ratio)
_GROUP_RATIO_ARRAY = np.array([_GROUP_RATIO[g] for g in GROUPS])


def group_ratios(proportions: dict[str, float] | None) -> np.ndarray:
    """Each group's share of the stature (``GROUPS`` order): the given
    proportions where they name the group, else the template's."""
    if not proportions:
        return _GROUP_RATIO_ARRAY.copy()
    return np.array([float(proportions.get(g, _GROUP_RATIO[g])) for g in GROUPS])
_GROUP_SIGMA = np.array([LOG_SIGMA[g] for g in GROUPS])


def _robust_slope(e: np.ndarray, c: float | None) -> np.ndarray:
    """d robust(e) / d e."""
    if c is None:
        return np.ones_like(e)
    q = np.sqrt(1.0 + (e / c) ** 2)
    return np.sqrt((q + 1.0) / 2.0) / q


def _softmin(y: np.ndarray, tau: float = 0.01) -> np.ndarray:
    """A smooth minimum over the last axis, within ``tau * log(n)`` of the
    true one (below it)."""
    m = y.min(axis=-1, keepdims=True)
    return m[..., 0] - tau * np.log(np.exp(-(y - m) / tau).sum(axis=-1))


def _numeric(fn, P: np.ndarray, g: np.ndarray, uses_globals: bool):
    """Central differences of a block, all perturbations in one call (the
    block's functions take leading batch axes)."""
    M, k, _ = P.shape
    n = 3 * k
    E = (np.eye(n) * _EPS).reshape(n, k, 3)
    batch = np.concatenate([P[None] + E[:, None], P[None] - E[:, None]])
    out = fn(batch, g)
    r = out.shape[-1]
    d = (out[:n] - out[n:]) / (2 * _EPS)
    dP = d.transpose(1, 2, 0).reshape(M, r, k, 3)
    dg = None
    if uses_globals:
        dg = np.zeros((M, r, len(g)))
        for i in range(len(g)):
            gp, gm = g.copy(), g.copy()
            gp[i] += _EPS
            gm[i] -= _EPS
            dg[:, :, i] = (fn(P, gp) - fn(P, gm)) / (2 * _EPS)
    return dP, dg


def _unit(v: np.ndarray) -> np.ndarray:
    return v / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1e-9)


def _dot(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    return (a * b).sum(-1)


def _pinhole_targets(frame: FrameObservation, settings: GeometricSettings,
                     swap: tuple[tuple[int, int], ...] = ()) -> tuple[np.ndarray, np.ndarray] | None:
    """The frame's usable landmarks in its camera's pinhole image (NaN
    where not used), and each one's spread in pixels; ``swap`` exchanges
    the given left/right pairs first (a hypothesis that the 2D model
    swapped them)."""
    if frame.landmarks is None:
        return None
    lm = np.asarray(frame.landmarks, np.float64).copy()
    for a, b in swap:
        lm[[a, b]] = lm[[b, a]]
    ok = np.isfinite(lm[:, 0]) & np.isfinite(lm[:, 2]) & (lm[:, 2] >= settings.min_confidence)
    if not ok.any():
        return None
    cam = frame.camera
    pts = np.full((J, 2), np.nan)
    pts[ok] = undistort(lm[ok, :2], cam.lens_k, cam.width, cam.height)
    height = max(frame.box[3] - frame.box[1], 1.0)
    sigma = np.maximum(settings.pixel_sigma * height / np.sqrt(np.clip(lm[:, 2], 1e-3, 1.0)), settings.min_pixel_sigma)
    loose = np.array([j in frame.loose for j in range(J)])
    sigma = np.where(loose, sigma * settings.loose_factor, sigma)
    return pts, sigma

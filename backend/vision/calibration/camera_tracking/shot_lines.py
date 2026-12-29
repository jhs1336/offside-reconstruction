"""One camera for a shot, fitted to the line pixels of many of its frames.

The track (``solve``) rests on keyframes: frames whose own calibration was
rated high or medium. It uses the finished ground mapping of each, so a frame
that shows too little of the pitch to be calibrated alone adds nothing, and an
error in a keyframe's own fit stays in the track.

Here the evidence is the painted lines themselves. Every frame given brings
its line pixels, named by the network, however few they are, and all of them
are fitted at once by the track's model: **one camera centre, one lens curve
and one pitch size for the shot**, and a rotation and a focal length per
frame, tied to their neighbours by the optical flow. A frame with only the
18-yard line and the arc then needs to settle just its own rotation and zoom,
most of which the flow already gives.

Each round names and gates the pixels under the current cameras (as the
hybrid fit does for one frame, ``hybrid_calibration.fit``: the gate shrinks
from round to round), then refines all parameters together. The residuals of
a frame are the hybrid's own (``ground_problem``): the distance of each pixel
from its marking, circles included, and the network's landmarks at a lower
weight.

Pixels along one painted line share their errors, so each marking counts as
at most ``line_effective`` independent measurements in each frame. A keyframe
whose pixels are in the fit counts as ``keyframe_share`` of what it did in the
track, since its mapping was made from the same pixels. A calibration the user
saved weighs more than it did there, and its frame's pixels are left out: the
user has settled that frame.

Pixel settings are at the working width (``source.WORKING_WIDTH``).
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field, replace
from typing import TYPE_CHECKING

import numpy as np
from scipy import sparse
from scipy.spatial.transform import Rotation

from ..camera_model.camera import Camera
from ..hybrid_calibration.fit import (
    LENGTH_RANGE,
    WIDTH_RANGE,
    FitSettings,
    Layout,
    assign,
    ground_problem,
)
from ..hybrid_calibration.template import TemplateBasis, basis, primitives
from ..models import PitchDimensions
from .flow import PairMotion
from .solve import (
    _BEHIND,
    Anchor,
    ShotSolution,
    SolveSettings,
    _Block,
    _covariance,
    _links,
    _Problem,
    disagreement,
    distort_each,
    image_sigma,
    solve_shot,
)
from .source import WORKING_WIDTH

if TYPE_CHECKING:
    from ..hybrid_calibration.calibrator import PreparedFrame

#: Parameters shared by the shot: the centre (3), the lens coefficient at the
#: reference focal length and its slope in ``log f``, and the change of the
#: pitch's length and width.
SHARED = 7
_LAYOUT = Layout(lens=True, size=True)


@dataclass(frozen=True)
class ShotLinesSettings:
    #: Assignment gates per round.
    gates_px: tuple[float, ...] = (12.0, 6.0, 3.0)
    #: How many independent measurements one marking's pixels count as in one
    #: frame.
    line_effective: float = 4.0
    #: Pixels of one marking used in one frame, evenly picked.
    line_pixels: int = 40
    #: Weight of a keyframe's ground mapping once its own pixels are fitted.
    keyframe_share: float = 0.1
    #: ... and of a calibration the user saved. At its plain weight, misnamed
    #: lines in the frames around moved the track 2 px off it on the Veo clip.
    saved_share: float = 4.0
    #: Priors: the lens coefficient (as in the hybrid fit) and its change per
    #: unit of ``log f``; the pitch size around the track's (m).
    lens_sigma: float = 0.05
    lens_slope_sigma: float = 0.05
    length_sigma_m: float = 4.0
    width_sigma_m: float = 3.0
    iterations: int = 12
    #: A pixel within this of its marking supports the fit.
    support_px: float = 2.0
    #: A marking needs this many supporting pixels to count as seen.
    marking_points: int = 5
    ground: FitSettings = field(default_factory=FitSettings)


@dataclass(frozen=True)
class FrameSupport:
    """How a frame's own line pixels agree with the shot's camera."""

    #: Pixels on their named marking, the markings with enough of them, and
    #: their RMS distance (px at the working width).
    points: int
    markings: tuple[str, ...]
    rms_px: float | None


@dataclass
class ShotLines:
    solution: ShotSolution
    dimensions: PitchDimensions
    #: Frame position -> how its pixels agree with the final cameras.
    support: dict[int, FrameSupport]

    @property
    def total_support(self) -> int:
        return sum(s.points for s in self.support.values())


@dataclass
class _State:
    centre: np.ndarray
    rotations: np.ndarray
    focals: np.ndarray
    #: Lens at the reference focal length, its slope, and the size change.
    shared: np.ndarray

    def moved(self, step: np.ndarray) -> _State:
        d = step[SHARED:].reshape(-1, 4)
        rot = np.einsum("nij,njk->nik", Rotation.from_rotvec(d[:, :3]).as_matrix(), self.rotations)
        return _State(self.centre + step[:3], rot, self.focals * np.exp(d[:, 3]), self.shared + step[3:SHARED])


def _lens(state: _State, focal_ref: float) -> np.ndarray:
    """Each frame's lens coefficient under the shot's lens curve."""
    return state.shared[0] + state.shared[1] * np.log(state.focals / focal_ref)


def _homographies(rotations: np.ndarray, focals: np.ndarray, centre: np.ndarray, c: np.ndarray) -> np.ndarray:
    """``Camera.ground_homography`` of each frame, ``(n, 3, 3)``."""
    m = np.stack([rotations[:, :, 0], rotations[:, :, 2], -rotations @ centre], axis=2)
    m[:, :2] *= focals[:, None, None]
    m[:, :2] += c[None, :, None] * m[:, 2:3]
    return m


@dataclass
class _Pixels:
    """Every frame's named pixels and landmarks, together: the residuals of
    ``hybrid_calibration.fit.GroundProblem`` for many frames in one go."""

    width: int
    height: int
    basis: TemplateBasis
    #: Straight markings, circles and landmarks: image points, which template
    #: item each belongs to, 1/sigma (with the marking's weight), and which
    #: entry of ``frames``.
    line: tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]
    circle: tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]
    landmark: tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]
    #: Shot positions of the frames with evidence.
    frames: np.ndarray
    #: Cauchy scale of each residual, as a share of the usual one.
    share: np.ndarray

    def __len__(self) -> int:
        return len(self.share)

    @property
    def owner(self) -> np.ndarray:
        """The entry of ``frames`` each residual belongs to."""
        return np.concatenate([self.line[3], self.circle[3], np.repeat(self.landmark[3], 2)])

    def _undistorted(self, points: np.ndarray, k: np.ndarray) -> np.ndarray:
        c = np.array([self.width / 2, self.height / 2])
        s = float(np.hypot(self.width, self.height)) / 2
        d = (points - c) / s
        return c + s * d / (1 + k * (d**2).sum(axis=1))[:, None]

    def residuals(self, h: np.ndarray, k: np.ndarray, dl: float, dw: float) -> np.ndarray:
        """``h`` ``(frames, 3, 3)`` and ``k`` ``(frames,)``: each frame's
        mapping and lens; ``dl``, ``dw``: the change of the pitch size."""
        try:
            inv = np.linalg.inv(h)
        except np.linalg.LinAlgError:
            return np.full(len(self), _BEHIND)
        out = []
        with np.errstate(divide="ignore", invalid="ignore"):
            points, item, weight, f = self.line
            p = self._undistorted(points, k[f])
            ln = np.einsum("pi,pij->pj", self.basis.lines(dl, dw)[item], inv[f])
            d = (p[:, 0] * ln[:, 0] + p[:, 1] * ln[:, 1] + ln[:, 2]) / np.hypot(ln[:, 0], ln[:, 1])
            out.append(np.where(np.isfinite(d), d, _BEHIND) * weight)

            points, item, weight, f = self.circle
            p = self._undistorted(points, k[f])
            q = np.einsum("pij,pj->pi", inv[f], np.column_stack([p, np.ones(len(p))]))
            pitch = q[:, :2] / q[:, 2:3]
            delta = pitch - self.basis.centres(dl, dw)[item]
            rho = np.hypot(delta[:, 0], delta[:, 1])
            hf = h[f]
            w = 1 / q[:, 2]  # the depth under ``h``, since ``h inv(h) = 1``
            j = (hf[:, :2, :2] - p[:, :, None] * hf[:, 2:3, :2]) / w[:, None, None]
            det = j[:, 0, 0] * j[:, 1, 1] - j[:, 0, 1] * j[:, 1, 0]
            ux, uz = delta[:, 0] / rho, delta[:, 1] / rho
            g = np.hypot((j[:, 1, 1] * ux - j[:, 1, 0] * uz) / det, (-j[:, 0, 1] * ux + j[:, 0, 0] * uz) / det)
            d = (rho - self.basis.radius[item]) / g
            out.append(np.where(np.isfinite(d), d, _BEHIND) * weight)

            points, item, weight, f = self.landmark
            world = self.basis.landmarks(dl, dw)[item]
            q = np.einsum("pij,pj->pi", h[f], np.column_stack([world, np.ones(len(world))]))
            seen = distort_each(q[:, :2] / q[:, 2:3], k[f], self.width, self.height) if len(q) else np.zeros((0, 2))
            ok = (q[:, 2] > 0) & np.all(np.isfinite(seen), axis=1)
            out.append((np.where(ok[:, None], seen - points, _BEHIND) * weight[:, None]).ravel())
        return np.concatenate(out)


class _LineProblem(_Problem):
    """The track's joint fit with line pixels, and the lens and pitch size
    among the unknowns (see the module docs)."""

    def __init__(self, *args, lines: ShotLinesSettings, focal_ref: float, size_sigma: tuple[float, float],
                 shared0: np.ndarray, pixels: _Pixels, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self.lines_settings = lines
        self.focal_ref = focal_ref
        self.shared0 = shared0
        self.size_sigma = size_sigma
        self.pixels = pixels
        self._scales = np.zeros(0)

    @property
    def size(self) -> int:
        return SHARED + 4 * self.n

    @staticmethod
    def column(t: np.ndarray, k: int) -> np.ndarray:
        return SHARED + 4 * np.asarray(t) + k

    def line_block(self, st: _State, jac: bool) -> _Block:
        px = self.pixels
        rot, foc = st.rotations[px.frames], st.focals[px.frames]
        slope, dl, dw = (float(v) for v in st.shared[1:])
        log_f = np.log(foc / self.focal_ref)
        k = st.shared[0] + slope * log_f

        def at(rot=rot, foc=foc, centre=st.centre, k=k, dl=dl, dw=dw) -> np.ndarray:
            return px.residuals(_homographies(rot, foc, centre, self.c), k, dl, dw)

        r = at()
        if not jac:
            return _Block(r)
        j = np.empty((len(r), SHARED + 4))
        for i in range(3):
            step = np.eye(3)[i]
            j[:, i] = (at(centre=st.centre + 1e-4 * step) - r) / 1e-4
            j[:, SHARED + i] = (at(rot=Rotation.from_rotvec(1e-6 * step).as_matrix() @ rot) - r) / 1e-6
        owner = px.owner
        j[:, 3] = (at(k=k + 1e-6) - r) / 1e-6
        j[:, 4] = j[:, 3] * log_f[owner]
        j[:, 5] = (at(dl=dl + 1e-4) - r) / 1e-4
        j[:, 6] = (at(dw=dw + 1e-4) - r) / 1e-4
        # The lens follows the zoom, along its slope.
        j[:, SHARED + 3] = (at(foc=foc * math.exp(1e-6)) - r) / 1e-6 + j[:, 3] * slope
        j = np.where(np.isfinite(j), j, 0.0)
        cols = np.column_stack([np.broadcast_to(np.arange(SHARED), (len(r), SHARED)),
                                SHARED + 4 * px.frames[owner][:, None] + np.arange(4)])
        return _Block(r, np.repeat(np.arange(len(r)), SHARED + 4), cols.ravel(), j.ravel())

    def evaluate(self, st: _State, jac: bool = True) -> tuple[_Block, _Block]:
        track, plain = super().evaluate(st, jac)
        lines = self.line_block(st, jac)
        r = np.concatenate([track.r, lines.r])
        self._scales = self.s.robust_scale * np.concatenate([np.ones(len(track.r)), self.pixels.share])
        s = self.lines_settings
        prior = (st.shared - [0.0, 0.0, *self.shared0[2:]]) / [s.lens_sigma, s.lens_slope_sigma, *self.size_sigma]
        if not jac:
            return _Block(r), _Block(np.concatenate([plain.r, prior]))
        weights = 1 / np.array([s.lens_sigma, s.lens_slope_sigma, *self.size_sigma])
        return (_Block(r, np.concatenate([track.rows, lines.rows + len(track.r)]),
                       np.concatenate([track.cols, lines.cols]), np.concatenate([track.vals, lines.vals])),
                _Block(np.concatenate([plain.r, prior]),
                       np.concatenate([plain.rows, np.arange(4) + len(plain.r)]),
                       np.concatenate([plain.cols, np.arange(3, SHARED)]), np.concatenate([plain.vals, weights])))

    def cost(self, robust: np.ndarray, plain: np.ndarray) -> float:
        a = self._scales
        return float(np.sum(a * a * np.log1p((robust / a) ** 2)) + np.sum(plain**2))

    def normal(self, robust: _Block, plain: _Block) -> tuple[sparse.csc_matrix, np.ndarray]:
        w = 1.0 / (1.0 + (robust.r / self._scales) ** 2)
        jr = sparse.csr_matrix((robust.vals, (robust.rows, robust.cols)), shape=(len(robust.r), self.size))
        jp = sparse.csr_matrix((plain.vals, (plain.rows, plain.cols)), shape=(len(plain.r), self.size))
        jw = sparse.diags(w) @ jr
        return (jr.T @ jw + jp.T @ jp).tocsc(), jw.T @ robust.r + jp.T @ plain.r


def _thinned(index: np.ndarray, effective: float, limit: int) -> tuple[np.ndarray, np.ndarray]:
    """At most ``limit`` pixels of each marking, evenly picked, and their
    weights, so that each marking counts as at most ``effective``
    measurements."""
    keep, weight = [], []
    for item in np.unique(index):
        own = np.nonzero(index == item)[0]
        if len(own) > limit:
            own = own[np.linspace(0, len(own) - 1, limit).round().astype(int)]
        keep.append(own)
        weight.append(np.full(len(own), math.sqrt(min(1.0, effective / len(own)))))
    if not keep:
        return np.zeros(0, dtype=np.int64), np.zeros(0)
    return np.concatenate(keep), np.concatenate(weight)


def _name_pixels(frames: Mapping[int, PreparedFrame], state: _State, lens: np.ndarray, size: tuple[float, float],
                 base: PitchDimensions, gate: float, s: ShotLinesSettings, width: int, height: int
                 ) -> _Pixels | None:
    """Every frame's pixels, named and gated under its current camera."""
    tb = basis(base)
    prims = primitives(tb.dimensions(*size))
    c = np.array([width / 2, height / 2])
    order = sorted(frames)
    hs = _homographies(state.rotations[order], state.focals[order], state.centre, c)
    kinds: tuple[list, list, list] = ([], [], [])
    shares: tuple[list, list, list] = ([], [], [])
    used = []
    for t, h in zip(order, hs):
        frame, k = frames[t], float(lens[t])
        a = assign(h, k, frame.evidence, prims, gate, s.ground, width, height)
        p, _, _ = ground_problem(h, k, size, frame.evidence, a, frame.detection, tb, gate, s.ground, _LAYOUT)
        if not len(p.line_points) and not len(p.circle_points) and not len(p.kp_image):
            continue
        for kind, points, index, weight in ((0, p.line_points, p.line_index, p.line_weight),
                                            (1, p.circle_points, p.circle_index, p.circle_weight)):
            keep, w = _thinned(index, s.line_effective, s.line_pixels)
            kinds[kind].append((points[keep], index[keep], weight[keep] * w, np.full(len(keep), len(used))))
            shares[kind].append(w)
        m = len(p.kp_image)
        kinds[2].append((p.kp_image, p.kp_index, np.full(m, p.kp_weight), np.full(m, len(used))))
        shares[2].append(np.ones(2 * m))
        used.append(t)
    if not used:
        return None
    line, circle, landmark = (tuple(np.concatenate(part) for part in zip(*kind)) for kind in kinds)
    return _Pixels(width, height, tb, line, circle, landmark, np.array(used),
                   np.concatenate([np.concatenate(s_) for s_ in shares]))


def frame_support(frame: PreparedFrame, cam: Camera, dims: PitchDimensions,
                  s: ShotLinesSettings = ShotLinesSettings()) -> FrameSupport:
    """How the frame's own pixels agree with ``cam``."""
    from ..semantic_markings.classes import LINE_IDS

    unit = cam.width / WORKING_WIDTH
    a = assign(cam.ground_homography(), cam.lens_k, frame.evidence, primitives(dims), s.gates_px[-1] * unit, s.ground,
               cam.width, cam.height)
    on = (a.classes >= 0) & (a.distances <= s.support_px * unit)
    count = np.bincount(a.classes[on], minlength=len(LINE_IDS))
    rms = float(np.sqrt(np.mean(a.distances[on] ** 2))) / unit if on.any() else None
    return FrameSupport(int(on.sum()), tuple(LINE_IDS[c] for c in np.nonzero(count >= s.marking_points)[0]), rms)


def fit_shot_lines(start: ShotSolution, frames: Mapping[int, PreparedFrame], anchors: Sequence[Anchor],
                   motions: Sequence[PairMotion | None], dims: PitchDimensions, width: int, height: int,
                   settings: SolveSettings = SolveSettings(), lines: ShotLinesSettings = ShotLinesSettings(),
                   known_size: tuple[bool, bool] = (False, False)) -> ShotLines | None:
    """Refine the track ``start`` on the line pixels of ``frames`` (shot
    position -> the detectors' output). ``anchors`` are the keyframes the
    track rests on and ``motions`` the flow, as for ``solve.solve_shot``;
    ``dims`` is the pitch size they refer to, with ``known_size`` saying which
    of length and width are known and held. ``None`` when no frame has a pixel
    on any marking."""
    n = len(start.focals)
    unit = width / WORKING_WIDTH
    settled = {a.t for a in anchors if a.calibration.source == "saved"}
    frames = {t: f for t, f in frames.items() if t not in settled}
    used = [a for a in anchors if a.key not in start.rejected]
    focal_ref = float(np.exp(np.mean(np.log(start.focals))))
    logs = np.log(start.focals / focal_ref)
    slope, k0 = (np.polyfit(logs, start.lens, 1) if np.ptp(logs) > 0.05 else (0.0, float(np.median(start.lens))))
    shared0 = np.array([float(k0), float(slope), 0.0, 0.0])
    state = _State(start.centre.copy(), start.rotations.copy(), start.focals.copy(), shared0.copy())
    size_sigma = (0.01 if known_size[0] else lines.length_sigma_m, 0.01 if known_size[1] else lines.width_sigma_m)
    information = robust = None
    for gate in lines.gates_px:
        lens = _lens(state, focal_ref)
        pairs, _ = _links(motions, lens, width, height)
        size = (float(np.clip(state.shared[2], LENGTH_RANGE[0] - dims.length, LENGTH_RANGE[1] - dims.length)),
                float(np.clip(state.shared[3], WIDTH_RANGE[0] - dims.width, WIDTH_RANGE[1] - dims.width)))
        pixels = _name_pixels(frames, state, lens, size, dims, gate * unit, lines, width, height)
        if pixels is None:
            return None
        problem = _LineProblem(n, width, height, state.rotations.copy(), state.focals.copy(), used, pairs, lens,
                               start.centre.copy(), float(max(settings.centre_prior_floor_m, 2.0)), settings,
                               lines=lines, focal_ref=focal_ref, size_sigma=size_sigma, shared0=shared0, pixels=pixels)
        share = np.ones(n)
        share[pixels.frames] = lines.keyframe_share
        share[list(settled)] = lines.saved_share
        problem.kweight = problem.kweight * np.sqrt(share[problem.kt])
        state, information, robust = problem.solve(state, lines.iterations)
    lens = _lens(state, focal_ref)
    size = PitchDimensions(**{**dims.model_dump(), "length": float(np.clip(dims.length + state.shared[2], *LENGTH_RANGE)),
                              "width": float(np.clip(dims.width + state.shared[3], *WIDTH_RANGE))})
    scale = max(1.0, float(np.median(np.abs(robust))) / 0.6745) if len(robust) else 1.0
    cov = _covariance(information, scale * settings.uncertainty_inflation)
    keep = np.r_[0:3, SHARED:SHARED + 4 * n]
    cov = cov[np.ix_(keep, keep)]
    var = np.maximum(np.diag(cov), 0.0)
    blocks = var[3:].reshape(n, 4)
    out = replace(start, centre=state.centre, centre_sigma=np.sqrt(var[:3]), rotations=state.rotations,
                  focals=state.focals, lens=lens, rotation_sigma=np.sqrt(blocks[:, :3]),
                  log_focal_sigma=np.sqrt(blocks[:, 3]))
    cams = [out.camera(t, width, height) for t in range(n)]
    out.image_sigma = np.array([image_sigma(cams[t], cov, t) for t in range(n)])
    out.disagreement = {a.key: disagreement(a.calibration, cams[a.t]) for a in anchors}
    return ShotLines(out, size, {t: frame_support(f, cams[t], size, lines) for t, f in frames.items()})


@dataclass(frozen=True)
class RescueSettings:
    #: Weak calibrations tried as the shot's only anchor, spread over it.
    candidates: int = 6
    #: Each try: a short fit from a wide gate.
    trial: ShotLinesSettings = field(default_factory=lambda: ShotLinesSettings(gates_px=(20.0, 10.0), iterations=5))
    #: Other weak calibrations the winner's camera agrees with to within this
    #: (90th percentile over their visible pitch, px) join it as anchors.
    agree_px: float = 15.0


def rescue_shot(n: int, width: int, height: int, times: Sequence[float], weak: Sequence[Anchor],
                frames: Mapping[int, PreparedFrame], motions: Sequence[PairMotion | None], dims: PitchDimensions,
                settings: SolveSettings = SolveSettings(), lines: ShotLinesSettings = ShotLinesSettings(),
                known_size: tuple[bool, bool] = (False, False), rescue: RescueSettings = RescueSettings()
                ) -> tuple[ShotLines, list[Anchor]] | None:
    """The camera of a shot none of whose keyframes was rated high enough to
    anchor it (``weak``: the ones that were calibrated at all).

    Each weak calibration may be wrong, but a wrong one carried through the
    shot by the flow puts the markings where the other frames have no paint.
    So several are tried as the only anchor, and the one whose camera the
    line pixels of all frames agree with most is kept. Returns the fit and
    the anchors it rests on; how far to trust it is the caller's to judge from
    its support."""
    if not weak or not frames:
        return None
    picks = sorted(weak, key=lambda a: a.t)
    if len(picks) > rescue.candidates:
        picks = [picks[i] for i in np.linspace(0, len(picks) - 1, rescue.candidates).round().astype(int)]
    best: tuple[int, ShotLines] | None = None
    for a in picks:
        start = solve_shot(n, width, height, times, [a], motions, settings)
        if start is None:
            continue
        found = fit_shot_lines(start, frames, [a], motions, a.calibration.dimensions, width, height, settings,
                               rescue.trial, known_size)
        if found is not None and (best is None or found.total_support > best[0]):
            best = (found.total_support, found)
    if best is None:
        return None
    trial = best[1]
    anchors = [a for a in weak if disagreement(a.calibration, trial.solution.camera(a.t, width, height))
               <= rescue.agree_px]
    # The trial's camera is the start: its anchors only hold it loosely.
    fitted = fit_shot_lines(trial.solution, frames, anchors, motions, trial.dimensions, width, height, settings, lines,
                            known_size)
    return None if fitted is None else (fitted, anchors)

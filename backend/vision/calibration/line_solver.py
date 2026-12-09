"""Fit the manual homography to clicked points and drawn lines together,
measuring the pitch's length and width where they can be measured.

A drawn line is the visible stretch of a straight painted line (a
touchline, a penalty area edge). Where it stops in the image says nothing,
since the painted line runs on past the frame or behind players, so only
where it runs is used: the pitch line, mapped into the image, should pass
through both of the drawn line's ends. That is two constraints, as many as
a clicked point gives, so four points or lines in all fix the homography
(no three lines through one point, and not all of them parallel on the
pitch). Lines are usually easier to draw accurately than points are to
click, and they can be seen when the corners where they meet are out of
the frame.

**Pitch size.** Pitches differ by several metres between grounds, so a
template of the wrong size makes correct points and lines disagree (and
the right ones get rejected). Every landmark and line moves with the
pitch's length or width in a known way (the right goal line is at ``x =
length``, the box edges at ``width / 2`` plus or minus a fixed distance),
so the length and width can be fitted with the homography (``SizeFit``):
each with a prior at the size given, like the automatic fit. Each counts
as *measured* when the evidence pins it down (its standard deviation is
under half the prior's: two touchlines, or a touchline and a box, for the
width); one that is not measured goes back to the size given and the fit
is made again without it, so evidence that cannot see the size changes
nothing. A size the user knows is held fixed.

The fit:

1. *Linear.* A direct linear transform on ``G = H^-1`` (image to pitch) at
   the size given, with image and pitch coordinates normalised (Hartley):
   a point gives ``[x, z, 1] x G [u, v, 1] = 0`` (two rows), a line's end
   ``e`` gives ``L . G e = 0`` (one row), ``L`` the pitch line.
2. *Refined* by least squares on pixel errors, with the free sizes: each
   point's distance from its landmark mapped into the image, and each drawn
   end's perpendicular distance from its pitch line mapped into the image,
   plus the size priors.
3. *Outliers.* With six or more points and lines, the worst one is dropped
   while it misses the fit by more than the outlier threshold and dropping
   it leaves a determined fit that agrees better; it is reported as
   rejected.
4. *Looseness* (:func:`spread_px`). A line fixes where the pitch is across
   it, not along it. When every line runs about the same way in the image
   (a camera looking along the goal line, say), the fit can agree with them
   all to a pixel and still be far off along them. The fit's covariance
   says how far the pitch could move inside the frame; past ``LOOSE_PX``
   a warning asks for a point, or a line running another way.

Errors, ratings and warnings follow :func:`solver.solve`, with each drawn
line's two ends counted among the image errors.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, replace

import cv2
import numpy as np
from scipy.optimize import least_squares

from . import homography as hg
from .models import (
    CalibrationFit,
    CalibrationQuality,
    Correspondence,
    FootballPlacement,
    LineCorrespondence,
    LineResidual,
    PitchDimensions,
    PitchSizeFit,
    PointResidual,
)
from .pitch_model import landmark_map, straight_line_map
from .solver import LOW_COVERAGE, _matrix, _rating, _rms, outlier_threshold_px, project_template

#: A homography has eight degrees of freedom; each point or line gives two.
MIN_CONSTRAINTS = 8
#: From this many points and lines, a bad one can be dropped and still
#: leave a checkable fit.
ROBUST_MIN_ITEMS = 6
#: Below this ratio of the second-smallest to the largest singular value of
#: the normalised linear system, the points and lines do not fix the pitch.
DETERMINED_RATIO = 1e-7
#: Drawn lines shorter than this (px) say little about their direction.
MIN_LINE_PX = 8.0
#: Clicks and drawn ends are taken to be about this precise (px at 1920
#: wide), and a fit that could move further than ``LOOSE_PX`` for that is
#: reported as loose.
CLICK_SIGMA_PX = 1.0
LOOSE_PX = 10.0
#: The pitch sizes the Laws allow for 11-a-side (``PitchDimensions``' limits).
LENGTH_RANGE = (90.0, 120.0)
WIDTH_RANGE = (45.0, 90.0)
#: The size parameters: changes of the pitch's length and width, and of the
#: football field's offset along and across it (``gridiron``).
N_SIZE = 4
#: How far a football field's offset may move from its start (m).
OFFSET_RANGE = (-60.0, 60.0)
#: A size is measured when its standard deviation is under this share of
#: its prior's (as in the automatic fit).
MEASURED_SHARE = 0.5


@dataclass(frozen=True)
class SizeFit:
    """Which of the pitch's length and width the fit may measure, and the
    priors (standard deviations, m) that hold them near the size given."""

    length: bool = True
    width: bool = True
    length_sigma_m: float = 4.0
    width_sigma_m: float = 3.0
    #: A football field's offset along and across the pitch, when there are
    #: football lines: its prior is loose (where the two fields sit is not
    #: known), so it counts as measured only when the evidence fixes it.
    offset_x: bool = False
    offset_z: bool = False
    offset_sigma_m: float = 10.0

    @property
    def sigmas(self) -> np.ndarray:
        return np.array([self.length_sigma_m, self.width_sigma_m, self.offset_sigma_m, self.offset_sigma_m])

    @property
    def free(self) -> list[int]:
        return [i for i, on in enumerate((self.length, self.width, self.offset_x, self.offset_z)) if on]

    def only(self, measured: tuple[bool, ...]) -> SizeFit:
        """The same priors, with only the ``measured`` parameters free."""
        return replace(self, length=measured[0], width=measured[1], offset_x=measured[2], offset_z=measured[3])


FIXED_SIZE = SizeFit(length=False, width=False)


@dataclass(frozen=True)
class _Data:
    """The evidence at the size given, and how it moves with the size
    parameters: ``d*`` are derivatives of pitch positions by ``(length,
    width, football offset x, football offset z)``, ``(k, 2, 4)``."""

    pitch: np.ndarray  # (n, 2) landmark positions
    dpitch: np.ndarray  # (n, 2, 4)
    image: np.ndarray  # (n, 2) clicks
    a: np.ndarray  # (m, 2) two points of each pitch line
    b: np.ndarray
    da: np.ndarray  # (m, 2, 4)
    db: np.ndarray
    ends: np.ndarray  # (m, 2, 2) drawn ends in the image

    def take(self, points: np.ndarray, lines: np.ndarray) -> _Data:
        return _Data(self.pitch[points], self.dpitch[points], self.image[points], self.a[lines], self.b[lines],
                     self.da[lines], self.db[lines], self.ends[lines])

    @property
    def constraints(self) -> int:
        return 2 * (len(self.pitch) + len(self.a))

    def pitch_at(self, s: np.ndarray) -> np.ndarray:
        """Landmark positions for a size change ``s = (dL, dW)``."""
        return self.pitch + self.dpitch @ s if len(self.pitch) else self.pitch

    def lines_at(self, s: np.ndarray) -> np.ndarray:
        """Homogeneous pitch lines ``(m, 3)``, normalised, at size change ``s``."""
        if not len(self.a):
            return np.zeros((0, 3))
        a, b = self.a + self.da @ s, self.b + self.db @ s
        lines = np.cross(np.column_stack([a, np.ones(len(a))]), np.column_stack([b, np.ones(len(b))]))
        return lines / np.hypot(lines[:, 0], lines[:, 1])[:, None]


def _size_derivatives(position, dims: PitchDimensions) -> np.ndarray:
    """``[[dx/dL, dx/dW], [dz/dL, dz/dW]]`` of a template position: it is
    affine in the length and width, so a step of a metre either way gives it
    exactly. ``position(dims)`` returns ``(x, z)``; ``None`` for no
    derivative (an unknown name)."""
    here = position(dims)
    if here is None:
        return np.zeros((2, N_SIZE))
    out = np.zeros((2, N_SIZE))
    for col, (key, (lo, hi)) in enumerate((("length", LENGTH_RANGE), ("width", WIDTH_RANGE))):
        value = getattr(dims, key)
        step = 1.0 if value + 1.0 <= hi else -1.0
        moved = position(dims.model_copy(update={key: value + step}))
        out[:, col] = (np.array(moved) - np.array(here)) / step
    return out


def _data(correspondences: Sequence[Correspondence], lines: Sequence[LineCorrespondence],
          dims: PitchDimensions) -> _Data:
    def landmark(i: str):
        return lambda d: (lambda lm: None if lm is None else (lm.x, lm.z))(landmark_map(d).get(i))

    def end(i: str, which: str):
        return lambda d: (lambda ln: None if ln is None else getattr(ln, which))(straight_line_map(d).get(i))

    # A football line moves with the football field's offset, not with the
    # soccer pitch's size.
    moves = np.array([[0.0, 0.0, 1.0, 0.0], [0.0, 0.0, 0.0, 1.0]])

    def line_derivatives(c: LineCorrespondence, which: str) -> np.ndarray:
        return moves if c.football else _size_derivatives(end(c.line_id, which), dims)

    n, m = len(correspondences), len(lines)
    return _Data(
        pitch=np.array([(c.x, c.z) for c in correspondences], dtype=np.float64).reshape(n, 2),
        dpitch=np.array([_size_derivatives(landmark(c.landmark_id), dims)
                         for c in correspondences]).reshape(n, 2, N_SIZE),
        image=np.array([(c.u, c.v) for c in correspondences], dtype=np.float64).reshape(n, 2),
        a=np.array([(c.x1, c.z1) for c in lines], dtype=np.float64).reshape(m, 2),
        b=np.array([(c.x2, c.z2) for c in lines], dtype=np.float64).reshape(m, 2),
        da=np.array([line_derivatives(c, "a") for c in lines]).reshape(m, 2, N_SIZE),
        db=np.array([line_derivatives(c, "b") for c in lines]).reshape(m, 2, N_SIZE),
        ends=np.array([((c.u1, c.v1), (c.u2, c.v2)) for c in lines], dtype=np.float64).reshape(m, 2, 2),
    )


def _normaliser(points: np.ndarray) -> np.ndarray:
    """Hartley normalisation: centre the points, mean distance sqrt(2)."""
    centre = points.mean(axis=0)
    spread = float(np.mean(np.hypot(*(points - centre).T)))
    s = np.sqrt(2.0) / spread if spread > 0 else 1.0
    return np.array([[s, 0, -s * centre[0]], [0, s, -s * centre[1]], [0, 0, 1.0]])


def _homogeneous(points: np.ndarray) -> np.ndarray:
    return np.column_stack([points, np.ones(len(points))])


def _linear(data: _Data) -> np.ndarray | None:
    """``H_pitch_to_image`` by the direct linear transform at the size
    given; ``None`` when the points and lines do not determine it."""
    if data.constraints < MIN_CONSTRAINTS:
        return None
    lines = data.lines_at(np.zeros(N_SIZE))
    image_all = np.vstack([data.image, data.ends.reshape(-1, 2)])
    pitch_all = np.vstack([data.pitch, data.a, data.b])
    ti, tp = _normaliser(image_all), _normaliser(pitch_all)
    rows = []
    for x, u in zip(_homogeneous(data.pitch) @ tp.T, _homogeneous(data.image) @ ti.T):
        rows.append(np.concatenate([np.zeros(3), -x[2] * u, x[1] * u]))
        rows.append(np.concatenate([x[2] * u, np.zeros(3), -x[0] * u]))
    tp_inv_t = np.linalg.inv(tp).T
    for line, ends in zip(lines, data.ends):
        ln = tp_inv_t @ line
        ln = ln / np.hypot(ln[0], ln[1])
        for e in _homogeneous(ends) @ ti.T:
            rows.append(np.kron(ln, e))
    a = np.array(rows)
    _, s, vt = np.linalg.svd(a)
    if len(s) < 9:  # fewer rows than unknowns: pad, the null space is larger
        s = np.concatenate([s, np.zeros(9 - len(s))])
    if s[0] <= 0 or s[-2] / s[0] < DETERMINED_RATIO:
        return None
    g = np.linalg.inv(tp) @ vt[-1].reshape(3, 3) @ ti
    if hg.is_singular(g):
        return None
    return np.linalg.inv(g)


def linear_homography(correspondences: Sequence[Correspondence], lines: Sequence[LineCorrespondence],
                      dimensions: PitchDimensions) -> np.ndarray | None:
    """``H_pitch_to_image`` through points and lines by the direct linear
    transform alone, at the size given (no refinement, no outliers);
    ``None`` when they do not determine it."""
    return _linear(_data(correspondences, lines, dimensions))


def _errors(h: np.ndarray, data: _Data, s: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Each point's image error (px), and each drawn end's perpendicular
    distance from its pitch line in the image (px, ``(m, 2)``)."""
    pitch = data.pitch_at(s)
    point_err = np.hypot(*(hg.apply(h, pitch) - data.image).T) if len(pitch) else np.zeros(0)
    if not len(data.a):
        return point_err, np.zeros((0, 2))
    image_lines = data.lines_at(s) @ np.linalg.inv(h)  # rows: (H^-T L)^T
    norm = np.hypot(image_lines[:, 0], image_lines[:, 1])[:, None]
    ends = np.concatenate([data.ends, np.ones((len(data.a), 2, 1))], axis=2)
    return point_err, np.abs(np.einsum("mk,mjk->mj", image_lines, ends)) / norm


class _Chart:
    """Eight parameters for a homography near ``h0``: its entries, scaled to
    unit norm, but for the largest, which is held fixed."""

    def __init__(self, h0: np.ndarray) -> None:
        self.base = h0 / float(np.linalg.norm(h0))
        fixed = int(np.argmax(np.abs(self.base)))
        self.free = [i for i in range(9) if i != fixed]

    @property
    def start(self) -> np.ndarray:
        return self.base.ravel()[self.free]

    def matrix(self, theta: np.ndarray) -> np.ndarray:
        flat = self.base.ravel().copy()
        flat[self.free] = theta
        return flat.reshape(3, 3)


def _residuals(h: np.ndarray, data: _Data, s: np.ndarray) -> np.ndarray:
    """Signed pixel errors: each point's (u, v) error, then each drawn end's
    distance from its pitch line in the image."""
    parts = [np.zeros(0)]
    if len(data.pitch):
        parts.append((hg.apply(h, data.pitch_at(s)) - data.image).ravel())
    if len(data.a):
        image_lines = data.lines_at(s) @ np.linalg.inv(h)
        norm = np.hypot(image_lines[:, 0], image_lines[:, 1])[:, None]
        ends = np.concatenate([data.ends, np.ones((len(data.a), 2, 1))], axis=2)
        parts.append((np.einsum("mk,mjk->mj", image_lines, ends) / norm).ravel())
    out = np.concatenate(parts)
    return np.where(np.isfinite(out), out, 1e6)


@dataclass(frozen=True)
class _Problem:
    """The parameters of one fit: the homography's chart, then the free
    sizes (changes from the size given, m)."""

    chart: _Chart
    free: list[int]

    def unpack(self, x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        s = np.zeros(N_SIZE)
        s[self.free] = x[8:]
        return self.chart.matrix(x[:8]), s


def _jacobian(f, x: np.ndarray, step: float = 1e-7) -> np.ndarray:
    cols = []
    for i in range(len(x)):
        d = np.zeros_like(x)
        d[i] = step
        cols.append((f(x + d) - f(x - d)) / (2 * step))
    return np.column_stack(cols)


def _covariance(h: np.ndarray, s: np.ndarray, data: _Data, size: SizeFit, free: list[int], sigma_px: float
                ) -> tuple[_Problem, np.ndarray] | None:
    """The parameters' covariance with the evidence ``sigma_px`` precise,
    the free sizes' priors included; ``None`` when it is singular."""
    problem = _Problem(_Chart(h), free)
    x = np.concatenate([problem.chart.start, s[free]])
    def residuals(v: np.ndarray) -> np.ndarray:
        h_v, s_v = problem.unpack(v)
        return _residuals(h_v, data, s_v)

    j = _jacobian(residuals, x)
    information = j.T @ j / sigma_px**2
    for k, i in enumerate(free):
        information[8 + k, 8 + k] += 1.0 / size.sigmas[i] ** 2
    if not np.all(np.isfinite(information)):
        return None
    # The parameters differ in scale by orders of magnitude (a homography's
    # perspective terms against its others, metres of pitch size), so the
    # conditioning is judged with each scaled to unit information.
    unit = np.sqrt(np.diag(information))
    if np.any(unit <= 0):
        return None
    scaled = information / np.outer(unit, unit)
    if np.linalg.cond(scaled) > 1e12:
        return None
    return problem, np.linalg.inv(scaled) / np.outer(unit, unit)


def _refine(h0: np.ndarray, s0: np.ndarray, data: _Data, size: SizeFit, free: list[int], dims: PitchDimensions,
            sigma_px: float) -> tuple[np.ndarray, np.ndarray]:
    """Least squares on the pixel errors and the free sizes' priors, from
    ``(h0, s0)``."""
    problem = _Problem(_Chart(h0), free)
    x0 = np.concatenate([problem.chart.start, s0[free]])
    weights = sigma_px / size.sigmas[free]

    def fun(x: np.ndarray) -> np.ndarray:
        h, s = problem.unpack(x)
        return np.concatenate([_residuals(h, data, s), weights * s[free]])

    base = (problem.chart.base, s0)
    try:
        if free:
            ranges = np.array([LENGTH_RANGE, WIDTH_RANGE, OFFSET_RANGE, OFFSET_RANGE])[free]
            current = np.array([dims.length, dims.width, 0.0, 0.0])[free]
            lower = np.concatenate([np.full(8, -np.inf), ranges[:, 0] - current])
            upper = np.concatenate([np.full(8, np.inf), ranges[:, 1] - current])
            x0 = np.clip(x0, lower + 1e-9, upper - 1e-9)
            result = least_squares(fun, x0, method="trf", bounds=(lower, upper), x_scale="jac", max_nfev=400)
        else:
            result = least_squares(fun, x0, method="lm", x_scale="jac", max_nfev=200)
    except (ValueError, np.linalg.LinAlgError):
        return base
    h, s = problem.unpack(result.x)
    if hg.is_singular(h) or result.cost > 0.5 * float(np.sum(fun(x0) ** 2)) + 1e-9:
        return base
    return h, s


def _size_sd(h: np.ndarray, s: np.ndarray, data: _Data, size: SizeFit, free: list[int], scale: float
             ) -> np.ndarray:
    """Standard deviations (m) of the free sizes, with the evidence taken to
    be as precise as it agrees (at least ``CLICK_SIGMA_PX``); ``inf`` where
    they cannot be worked out."""
    out = np.full(N_SIZE, np.inf)
    residuals = _residuals(h, data, s)
    sigma = max(CLICK_SIGMA_PX * scale, _rms(residuals) if len(residuals) else 0.0)
    found = _covariance(h, s, data, size, free, sigma)
    if found is not None:
        _, cov = found
        for k, i in enumerate(free):
            out[i] = float(np.sqrt(max(cov[8 + k, 8 + k], 0.0)))
    return out


@dataclass(frozen=True)
class _Fit:
    h: np.ndarray
    s: np.ndarray  # size change from the size given (m)
    sd: np.ndarray  # standard deviations of the sizes measured (inf: not)
    measured: tuple[bool, ...]  # one per size parameter


def _feet(h: np.ndarray, data: _Data, s: np.ndarray) -> np.ndarray:
    """Pitch points to orient ``h`` with: the landmarks, and where the drawn
    lines' ends fall on the pitch."""
    pts = [data.pitch_at(s)]
    if len(data.a):
        pts.append(hg.apply(np.linalg.inv(h), data.ends.reshape(-1, 2)))
    return np.vstack(pts)


def _fit(data: _Data, size: SizeFit, dims: PitchDimensions, scale: float, decide: bool = True) -> _Fit | None:
    """Fit the homography and the free sizes; a size the evidence does not
    measure goes back to the size given, and the fit is made without it.
    Without ``decide`` the free sizes are fitted and not tested (a refit of
    nearly the same evidence, whose sizes were measured already)."""
    h = _linear(data)
    if h is None:
        return None
    sigma_px = CLICK_SIGMA_PX * scale
    free = size.free
    h, s = _refine(h, np.zeros(N_SIZE), data, size, free, dims, sigma_px)
    sd = np.full(N_SIZE, np.inf)
    if free and decide:
        sd = _size_sd(h, s, data, size, free, scale)
        measured = [i for i in free if sd[i] < MEASURED_SHARE * size.sigmas[i]]
        if measured != free:
            s = np.where(np.isin(np.arange(N_SIZE), measured), s, 0.0)
            h, s = _refine(h, s, data, size, measured, dims, sigma_px)
            sd = np.where(np.isin(np.arange(N_SIZE), measured), _size_sd(h, s, data, size, measured, scale), np.inf)
        free = measured
    h = hg.orient(h, _feet(h, data, s))
    if h is None:
        return None
    return _Fit(h, s, sd, tuple(i in free for i in range(N_SIZE)))


def spread_px(fit: _Fit, data: _Data, size: SizeFit, width: int, height: int, sigma_px: float) -> float | None:
    """How far the fitted pitch could move in the frame if every click and
    drawn end were off by about ``sigma_px``: the largest standard deviation
    (px), from the fit's covariance (measured sizes included), of where the
    pitch lands under the clicks, the drawn ends, and a grid over the part
    of the frame they cover (the mapping is only expected to hold there).
    Large when the evidence leaves the fit loose, as when every drawn line
    runs the same way in the image. ``None`` when it cannot be worked out."""
    free = [i for i in range(N_SIZE) if fit.measured[i]]
    try:
        found = _covariance(fit.h, fit.s, data, size, free, sigma_px)
        if found is None:
            return None
        problem, cov = found
        evidence = np.vstack([data.image, data.ends.reshape(-1, 2)])
        hull = cv2.convexHull(evidence.astype(np.float32))
        us, vs = np.meshgrid(np.linspace(0, width, 9), np.linspace(0, height, 9))
        grid = np.column_stack([us.ravel(), vs.ravel()])
        inside = np.array([cv2.pointPolygonTest(hull, (float(u), float(v)), False) >= 0 for u, v in grid], bool)
        pitch = hg.apply(np.linalg.inv(fit.h), np.vstack([evidence, grid[inside]]))
        ahead = hg.depths(fit.h, pitch) > 0
        if not ahead.any():
            return None
        pitch = pitch[ahead]
        theta = problem.chart.start
        jp = _jacobian(lambda t: hg.apply(problem.chart.matrix(t), pitch).ravel(), theta)
        var = np.einsum("ij,jk,ik->i", jp, cov[:8, :8], jp).reshape(-1, 2).sum(axis=1)
    except (np.linalg.LinAlgError, ValueError):
        return None
    if not np.all(np.isfinite(var)):
        return None
    return float(np.sqrt(np.max(np.maximum(var, 0.0))))


def _item_errors(fit: _Fit, data: _Data) -> np.ndarray:
    """One error per point then per line: a line's is its worse end."""
    point_err, line_err = _errors(fit.h, data, fit.s)
    return np.concatenate([point_err, line_err.max(axis=1) if len(line_err) else np.zeros(0)])


def _without(n_points: int, use: np.ndarray, i: int) -> tuple[np.ndarray, np.ndarray]:
    keep = use.copy()
    keep[i] = False
    return np.flatnonzero(keep[:n_points]), np.flatnonzero(keep[n_points:])


def _leave_one_out(data: _Data, use: np.ndarray, i: int, size: SizeFit, dims: PitchDimensions,
                   scale: float) -> float | None:
    """Item ``i``'s error with the fit made without it; the sizes the full
    fit measured stay free, the others stay as given."""
    points, lines = _without(len(data.pitch), use, i)
    fit = _fit(data.take(points, lines), size, dims, scale, decide=False)
    if fit is None:
        return None
    return float(_item_errors(fit, data)[i])


def _degenerate(message: str) -> CalibrationFit:
    return CalibrationFit(status="degenerate", warnings=[message])


UNDETERMINED = ("These points and lines do not fix the pitch: it could still slide or turn. Add a point or "
                "a line in another direction, such as a line across the pitch (a goal line, the halfway line or "
                "a penalty area front edge) as well as one along it (a touchline).")


def _fitted_dimensions(dims: PitchDimensions, s: np.ndarray) -> PitchDimensions:
    return dims.model_copy(update={"length": round(dims.length + float(s[0]), 2),
                                   "width": round(dims.width + float(s[1]), 2)})


def solve_with_lines(
    correspondences: Sequence[Correspondence],
    lines: Sequence[LineCorrespondence],
    width: int,
    height: int,
    dimensions: PitchDimensions,
    size: SizeFit = FIXED_SIZE,
) -> CalibrationFit:
    """Fit ``H_image_to_pitch`` to clicked points and drawn lines, and the
    pitch size where ``size`` lets it and the evidence measures it (see the
    module docs)."""
    line_ids = [c.line_id for c in lines]
    if len(set(line_ids)) != len(line_ids):
        raise ValueError("Each line can be drawn only once.")
    for c in lines:
        if np.hypot(c.u2 - c.u1, c.v2 - c.v1) < MIN_LINE_PX:
            raise ValueError(f"The line drawn for {c.line_id!r} is too short; draw along more of it.")
    if any(c.football for c in lines) and not (size.offset_x or size.offset_z):
        size = replace(size, offset_x=True, offset_z=True)
    ids = [c.landmark_id for c in correspondences]
    n, m = len(correspondences), len(lines)
    data = _data(correspondences, lines, dimensions)
    if data.constraints < MIN_CONSTRAINTS:
        what = "points and lines" if m else "points"
        return CalibrationFit(
            status="insufficient_points",
            warnings=[f"Mark at least 4 {what} in all; a drawn line counts like a point ({n + m} so far)."
                      if m else f"Mark at least 4 points ({n} so far)."],
        )

    threshold = outlier_threshold_px(width, height)
    scale = width / 1920.0
    warnings: list[str] = []
    use = np.ones(n + m, dtype=bool)
    fit = _fit(data, size, dimensions, scale)
    if fit is None:
        return _degenerate(UNDETERMINED)
    robust = n + m >= ROBUST_MIN_ITEMS
    if robust:
        # Drop the worst point or line while it clearly disagrees and the
        # rest still fix the pitch and agree better without it.
        while use.sum() > ROBUST_MIN_ITEMS - 1:
            errors = _item_errors(fit, data)
            errors[~use] = -1
            worst = int(np.argmax(errors))
            if errors[worst] <= threshold:
                break
            points, kept_lines = _without(n, use, worst)
            subset = data.take(points, kept_lines)
            fit2 = _fit(subset, size, dimensions, scale)
            if fit2 is None:
                break
            if float(np.max(_item_errors(fit2, subset))) >= float(np.max(errors[use])):
                break
            use[worst] = False
            fit = fit2
    kept = data.take(np.flatnonzero(use[:n]), np.flatnonzero(use[n:]))
    h, s = fit.h, fit.s
    if np.any(hg.depths(h, _feet(h, kept, s)) <= 0):
        return _degenerate(
            "The fit puts some points behind the camera, so at least one point or line is assigned to the "
            "wrong marking. Check left/right and top/bottom."
        )
    if hg.is_mirrored(h):
        warnings.append(
            "The fit is mirrored, which no real camera produces. Left/right or top/bottom points or lines are "
            "probably swapped."
        )

    h_inv = np.linalg.inv(h)
    point_err, line_err = _errors(h, data, s)
    pitch_err = np.hypot(*(hg.apply(h_inv, data.image) - data.pitch_at(s)).T) if n else np.zeros(0)
    measured = size.only(fit.measured)
    residuals = [
        PointResidual(landmark_id=ids[i], image_error_px=float(point_err[i]), pitch_error_m=float(pitch_err[i]),
                      inlier=bool(use[i]), leave_one_out_px=_leave_one_out(data, use, i, measured, dimensions, scale))
        for i in range(n)
    ]
    line_residuals = [
        LineResidual(line_id=line_ids[j], image_error_px=float(line_err[j].max()),
                     rms_image_px=_rms(line_err[j]), inlier=bool(use[n + j]),
                     leave_one_out_px=_leave_one_out(data, use, n + j, measured, dimensions, scale))
        for j in range(m)
    ]

    n_in, m_in = int(use[:n].sum()), int(use[n:].sum())
    inlier_err = np.concatenate([point_err[use[:n]], line_err[use[n:]].ravel()])
    hull_points = np.vstack([data.image[use[:n]], data.ends[use[n:]].reshape(-1, 2)])
    coverage = float(cv2.contourArea(cv2.convexHull(hull_points.astype(np.float32)))) / float(width * height)
    rms_px, max_px = _rms(inlier_err), float(np.max(inlier_err))
    unknowns = MIN_CONSTRAINTS + sum(fit.measured)
    exact = 2 * (n_in + m_in) <= unknowns
    rating = "unchecked" if exact else _rating(MIN_CONSTRAINTS, rms_px, max_px)
    pitch_in = pitch_err[use[:n]]
    spread = spread_px(fit, kept, size, width, height, CLICK_SIGMA_PX * scale) if m else None
    fitted = _fitted_dimensions(dimensions, s)
    size_fit = PitchSizeFit(
        length_m=fitted.length, width_m=fitted.width,
        length_sd_m=float(fit.sd[0]) if fit.measured[0] else None,
        width_sd_m=float(fit.sd[1]) if fit.measured[1] else None,
        length_measured=fit.measured[0], width_measured=fit.measured[1],
        length_fixed=not size.length, width_fixed=not size.width,
    )
    quality = CalibrationQuality(
        rating=rating,
        point_count=n,
        inlier_count=n_in,
        line_count=m,
        line_inlier_count=m_in,
        rms_image_px=rms_px,
        max_image_px=max_px,
        rms_pitch_m=_rms(pitch_in),
        max_pitch_m=float(np.max(pitch_in)) if len(pitch_in) else 0.0,
        coverage=coverage,
        outlier_threshold_px=threshold,
        spread_px=spread,
    )
    if not use.all():
        rejected = ", ".join([ids[i] for i in range(n) if not use[i]] + [line_ids[j] for j in range(m)
                                                                          if not use[n + j]])
        warnings.append(f"Rejected as inconsistent with the others: {rejected}.")
    if rating == "unchecked":
        warnings.append(
            ("Four points and lines" if m else "Four points") + " fit any homography exactly, so errors cannot be "
            "measured. Add more to check the calibration."
        )
    elif not robust:
        warnings.append(f"Add points or lines up to {ROBUST_MIN_ITEMS} or more to enable outlier rejection."
                        if m else f"Add points up to {ROBUST_MIN_ITEMS} or more to enable outlier rejection.")
    if m and (spread is None or spread > LOOSE_PX * scale):
        warnings.append(
            ("The fit is loose" if spread is None else
             f"The fit is loose: points or line ends about 1 px off could move parts of the frame by {spread:.0f} px")
            + ". Lines fix the pitch across them, not along them, so when they all run about the same way in the "
              "image, add a clicked point (far from the others) or a line running another way."
        )
    if coverage < LOW_COVERAGE:
        warnings.append(
            f"The {'points and lines' if m else 'points'} cover {coverage:.0%} of the frame. Spread them out; the "
            "mapping is least reliable far from them."
        )
    football = None
    if any(c.football for c in lines):
        football = FootballPlacement(
            shift_x_m=round(float(s[2]), 3), shift_z_m=round(float(s[3]), 3),
            x_sd_m=float(fit.sd[2]) if fit.measured[2] else None, z_sd_m=float(fit.sd[3]) if fit.measured[3] else None,
            x_measured=fit.measured[2], z_measured=fit.measured[3])
    projected, visible = project_template(h, fitted, width, height)
    return CalibrationFit(
        status="ok",
        method="exact" if exact else "least_squares",
        homography_image_to_pitch=_matrix(h_inv),
        homography_pitch_to_image=_matrix(h),
        residuals=residuals,
        line_residuals=line_residuals,
        quality=quality,
        warnings=warnings,
        projected_markings=projected,
        projected_landmarks=visible,
        dimensions=fitted,
        size=size_fit,
        football=football,
    )

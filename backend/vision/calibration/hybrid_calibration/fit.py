"""Fit the pitch homography, lens distortion and pitch size to named evidence.

Starting from a rough homography (see ``hypotheses``), the fit alternates
two steps, like iterative closest point with names:

1. *Assign.* Each evidence point goes to the template marking that is
   nearest to it under the current model, among the markings the network
   names it as. It must lie within a gate, within the marking's extent, and
   run in the same direction as the marking there. The gate shrinks each
   round (``FitSettings.gates_px``).
2. *Refine.* The model is refined by robust least squares on the
   perpendicular pixel distances of the assigned points to their markings,
   plus the network's keypoints at a lower weight. Markings the classical
   detector barely sees contribute points sampled along the network's own
   line instead, also at a lower weight.

A user correcting the result clicks landmarks on the frame, or draws over
the visible stretch of a straight painted line (:class:`Corrections`). Each
click is a strong constraint on where its landmark lands, and each drawn
line one on where its painted line runs (both drawn ends must lie on it,
wherever along it they are). Both are kept outside the robust loss so they
are never discarded as outliers: the fit passes through them, and the
painted lines fix the rest of the model.

The model has up to eleven parameters:

- a homography ``H`` from the pitch to the undistorted image, parametrised
  around its current value in normalised coordinates (image and pitch both
  scaled to about [-1, 1]) so its eight parameters are well conditioned;
- one radial lens coefficient ``k`` (see ``lens``), with a weak prior
  towards zero and a hard limit;
- the pitch length and width, with priors at the given dimensions. Pitches
  differ by several metres between grounds; where the view shows, say, a
  touchline and a penalty area, the width is measured instead of assumed.
  Where it does not, the prior keeps the given size.

Distances, gates and sigmas are in pixels at 960 px wide and scale with the
frame width.
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass, field

import numpy as np
from scipy.optimize import least_squares

from ..models import PitchDimensions
from ..pitch_model import DEFAULT_PITCH, landmark_map
from ..semantic_markings.classes import LINE_IDS, mirrored
from ..semantic_markings.models import SemanticDetection
from .evidence import REFERENCE_WIDTH, Evidence
from .lens import distort, undistort
from .template import Primitive, TemplateBasis, basis, distances, inverse, jacobians, primitives, project, to_pitch

#: Residual given to a point that falls behind the camera during a step, so
#: the solver backs off without seeing infinities.
_BEHIND = 1e3
#: Pitch sizes the Laws of the Game allow for international matches (and
#: that ``PitchDimensions`` accepts), metres.
LENGTH_RANGE = (90.0, 120.0)
WIDTH_RANGE = (45.0, 90.0)


@dataclass(frozen=True)
class FitSettings:
    #: A point may be assigned to a marking whose heatmap value there (or
    #: that of its left-right mirror, see ``mirror_names``) is at least this.
    semantic_threshold: float = 0.25
    #: Also accept the mirrored class's heatmap as a name: the network's
    #: most common naming error is left for right, and the geometry decides.
    mirror_names: bool = True
    #: Assignment gates per round.
    gates_px: tuple[float, ...] = (12.0, 6.0, 3.0)
    #: A point's line direction must be within this of the marking's.
    orientation_tol_deg: float = 20.0
    #: How far past the end of an edge or arc a point may lie, metres.
    extent_margin_m: float = 1.0
    #: Noise of the classical points, and the robust (Cauchy) scale in
    #: units of each residual's sigma.
    line_sigma_px: float = 1.0
    robust_scale: float = 2.0
    keypoint_sigma_px: float = 3.0
    #: Markings with fewer assigned classical points than this also use
    #: points along the network's line, spaced and weighted as below.
    min_class_points: int = 6
    network_line_sigma_px: float = 3.0
    network_line_step_px: float = 8.0
    max_evaluations: int = 60
    #: Fit the lens coefficient, with a zero-mean prior of this standard
    #: deviation and a hard limit on ``|k|``. Broadcast cameras measure 0 to
    #: 0.07 on the SoccerNet validation frames; beyond the limit the
    #: coefficient would only be absorbing mismatched evidence.
    lens: bool = True
    lens_prior_sigma: float = 0.05
    lens_limit: float = 0.15
    #: Fit the pitch length and width, with these prior standard deviations
    #: (metres) around the given dimensions.
    pitch_size: bool = True
    length_prior_m: float = 4.0
    width_prior_m: float = 3.0
    #: Noise of a user's correction click. Small, and under a plain
    #: (non-robust) loss, so the fit follows the clicks.
    correction_sigma_px: float = 0.5

    def px(self, value: float, width: int) -> float:
        return value * width / REFERENCE_WIDTH


@dataclass(frozen=True)
class Corrections:
    """What a user marked on the frame to correct the calibration: landmarks
    clicked (template landmark IDs and the clicked image pixels) and straight
    painted lines drawn over (line class IDs, the same names as
    ``pitch_model.straight_lines``, and the two drawn ends). Image positions
    are as seen, so with the lens distortion. A drawn line fixes where its
    painted line runs, not where it ends."""

    landmark_ids: tuple[str, ...] = ()
    image: np.ndarray = field(default_factory=lambda: np.zeros((0, 2)))
    line_ids: tuple[str, ...] = ()
    #: ``(m, 2, 2)``: each drawn line's two ends.
    line_ends: np.ndarray = field(default_factory=lambda: np.zeros((0, 2, 2)))

    def __len__(self) -> int:
        """Points and lines together: each fixes two degrees of freedom."""
        return len(self.landmark_ids) + len(self.line_ids)

    @staticmethod
    def of(points: Iterable[tuple[str, float, float]],
           lines: Iterable[tuple[str, float, float, float, float]] = ()) -> Corrections:
        items = list(points)
        ids = tuple(i for i, _, _ in items)
        if len(set(ids)) != len(ids):
            raise ValueError("Each landmark can be corrected only once.")
        drawn = list(lines)
        line_ids = tuple(i for i, *_ in drawn)
        if len(set(line_ids)) != len(line_ids):
            raise ValueError("Each line can be drawn only once.")
        return Corrections(ids, np.array([(u, v) for _, u, v in items], dtype=np.float64).reshape(-1, 2),
                           line_ids,
                           np.array([((u1, v1), (u2, v2)) for _, u1, v1, u2, v2 in drawn],
                                    dtype=np.float64).reshape(-1, 2, 2))


@dataclass
class Assignment:
    #: Per evidence point: index into ``LINE_IDS`` or -1.
    classes: np.ndarray
    #: Distance to the assigned marking (px), ``inf`` when unassigned.
    distances: np.ndarray


_MIRROR = np.array([LINE_IDS.index(mirrored(c)) for c in LINE_IDS])


def cauchy(residuals: np.ndarray, scale: float) -> np.ndarray:
    """Residuals whose squares are the Cauchy loss of the originals, so a
    plain least-squares solver minimises the same robust cost as
    ``least_squares(loss="cauchy", f_scale=scale)``. Used when some
    residuals (the corrections) must stay outside the robust loss."""
    z = (residuals / scale) ** 2
    with np.errstate(divide="ignore", invalid="ignore"):
        ratio = np.where(z > 1e-12, np.log1p(z) / z, 1.0)
    return residuals * np.sqrt(ratio)


def covariance(information: np.ndarray) -> np.ndarray:
    """Inverse of an information matrix in which directions the data leave
    (nearly) free get a huge variance. A pseudo-inverse would give them
    zero variance instead, which would make an under-determined fit look
    certain."""
    values, vectors = np.linalg.eigh((information + information.T) / 2)
    floor = max(float(values.max()), 1e-300) * 1e-14
    return (vectors / np.maximum(values, floor)) @ vectors.T


def normalisers(width: int, height: int, dims: PitchDimensions) -> tuple[np.ndarray, np.ndarray]:
    """``(A, B)``: image pixels -> ~[-1, 1] and pitch metres -> ~[-1, 1]."""
    s = width / 2
    a = np.array([[1 / s, 0, -width / 2 / s], [0, 1 / s, -height / 2 / s], [0, 0, 1]])
    t = dims.length / 2
    b = np.array([[1 / t, 0, -dims.length / 2 / t], [0, 1 / t, -dims.width / 2 / t], [0, 0, 1]])
    return a, b


def _chart(hn0: np.ndarray, theta: np.ndarray) -> np.ndarray:
    p = np.zeros(9)
    p[:8] = theta
    return hn0 @ (np.eye(3) + p.reshape(3, 3))


def oriented(h: np.ndarray, image_points: np.ndarray) -> np.ndarray:
    """``h`` scaled to unit norm, signed so most ``image_points`` are in front."""
    h = h / np.linalg.norm(h)
    if len(image_points):
        _, front = to_pitch(h, image_points)
        if front.mean() < 0.5:
            h = -h
    return h


@dataclass(frozen=True)
class Layout:
    """Where each kind of parameter sits in the solution vector."""

    lens: bool
    size: bool

    @property
    def count(self) -> int:
        return 8 + self.lens + 2 * self.size

    def k(self, x: np.ndarray) -> float:
        return float(x[8]) if self.lens else 0.0

    def size_change(self, x: np.ndarray) -> tuple[float, float]:
        if not self.size:
            return 0.0, 0.0
        i = 8 + self.lens
        return float(x[i]), float(x[i + 1])


@dataclass
class FitResult:
    homography: np.ndarray
    #: Lens distortion coefficient (0 when not fitted).
    k: float
    #: Pitch dimensions the homography refers to (fitted or as given).
    dimensions: PitchDimensions
    assignment: Assignment
    #: Network keypoints used in the last round, by landmark ID.
    keypoints: list[str]
    #: Network line classes that contributed their own samples.
    network_lines: list[str]
    #: The last round's chart: normalised homography ``hn0``, transforms
    #: ``a`` and ``b``, solution ``x``, and its covariance (marginal over
    #: every parameter) and information matrix (for :func:`spread`).
    hn0: np.ndarray
    a: np.ndarray
    b: np.ndarray
    x: np.ndarray
    covariance: np.ndarray
    information: np.ndarray
    layout: Layout
    #: Robust spread of the last round's residuals, in sigma units (>= 1).
    residual_scale: float
    residual_count: int
    width: int
    height: int
    rounds: int = 0
    history: list[float] = field(default_factory=list)

    def model_at(self, x: np.ndarray) -> tuple[np.ndarray, float]:
        h = np.linalg.inv(self.a) @ _chart(self.hn0, x[:8]) @ self.b
        return h, self.layout.k(x)

    def to_image(self, pitch: np.ndarray, x: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray]:
        """Pitch points to image pixels (with distortion), and a mask of
        those in front of the camera."""
        h, k = self.model_at(self.x if x is None else x)
        image, front = project(h, pitch)
        return distort(image, k, self.width, self.height), front


def correction_errors(result: FitResult, corrections: Corrections | None) -> tuple[np.ndarray, np.ndarray]:
    """For each correction: where the fit puts its landmark in the image
    (``nan`` when behind the camera) and the distance to the click (``inf``
    then)."""
    if corrections is None or not corrections.landmark_ids:
        return np.zeros((0, 2)), np.zeros(0)
    template = landmark_map(result.dimensions)
    image, front = result.to_image(np.array([(template[i].x, template[i].z) for i in corrections.landmark_ids]))
    image = np.where(front[:, None], image, np.nan)
    errors = np.hypot(*(image - corrections.image).T)
    return image, np.where(np.isfinite(errors), errors, np.inf)


def line_correction_errors(result: FitResult, corrections: Corrections | None) -> np.ndarray:
    """For each drawn line: how far the fitted painted line passes from the
    farther of its two drawn ends (px, perpendicular, lens removed); ``inf``
    when an end is behind the camera."""
    if corrections is None or not corrections.line_ids:
        return np.zeros(0)
    prims = primitives(result.dimensions)
    out = np.full(len(corrections.line_ids), np.inf)
    for i, line_id in enumerate(corrections.line_ids):
        prim = prims.get(line_id)
        if prim is None or prim.kind != "line":
            continue
        ends = undistort(corrections.line_ends[i], result.k, result.width, result.height)
        d, _, _ = distances(result.homography, prim, ends)
        _, front = to_pitch(result.homography, ends)
        if np.all(front) and np.all(np.isfinite(d)):
            out[i] = float(np.max(np.abs(d)))
    return out


@dataclass
class GroundProblem:
    """Residuals for a fixed assignment, vectorised over all points.
    :meth:`residuals` reads the lens coefficient and pitch size change from
    ``x`` at the positions ``layout`` gives; the homography is passed in."""

    width: int
    height: int
    basis: TemplateBasis
    #: Straight markings: image points, index into ``basis.line_ids``, 1/sigma.
    line_points: np.ndarray
    line_index: np.ndarray
    line_weight: np.ndarray
    #: Circles: image points, index into ``basis.circle_ids``, 1/sigma.
    circle_points: np.ndarray
    circle_index: np.ndarray
    circle_weight: np.ndarray
    #: Keypoints: image points, index into ``basis.landmark_ids``.
    kp_image: np.ndarray
    kp_index: np.ndarray
    kp_weight: float
    layout: Layout
    #: Prior weights (1/sigma) for k, length and width.
    priors: tuple[float, float, float]
    #: User corrections: clicked image points, index into
    #: ``basis.landmark_ids``, and 1/sigma. Their residuals come last.
    user_image: np.ndarray = field(default_factory=lambda: np.zeros((0, 2)))
    user_index: np.ndarray = field(default_factory=lambda: np.zeros(0, dtype=np.int64))
    user_weight: float = 0.0
    #: Drawn lines' ends (two per line) and index into ``basis.line_ids``,
    #: with ``user_weight``; their residuals come after the clicks'.
    user_line_points: np.ndarray = field(default_factory=lambda: np.zeros((0, 2)))
    user_line_index: np.ndarray = field(default_factory=lambda: np.zeros(0, dtype=np.int64))

    @property
    def has_user(self) -> bool:
        return bool(len(self.user_image) or len(self.user_line_points))

    @property
    def robust_size(self) -> int:
        """Residuals under the robust loss: all but the corrections'."""
        return (len(self.line_points) + len(self.circle_points) + 2 * len(self.kp_image)
                + self.layout.lens + 2 * self.layout.size)

    @property
    def size(self) -> int:
        return self.robust_size + 2 * len(self.user_image) + len(self.user_line_points)

    def residuals(self, h: np.ndarray, x: np.ndarray) -> np.ndarray:
        k = self.layout.k(x)
        dl, dw = self.layout.size_change(x)
        h_inv = inverse(h)
        if h_inv is None:
            return np.full(self.size, _BEHIND)
        out = []
        if len(self.line_points):
            p = undistort(self.line_points, k, self.width, self.height)
            lines = (self.basis.lines(dl, dw) @ h_inv)[self.line_index]
            with np.errstate(invalid="ignore", divide="ignore"):
                d = (p[:, 0] * lines[:, 0] + p[:, 1] * lines[:, 1] + lines[:, 2]) / np.hypot(lines[:, 0], lines[:, 1])
            out.append(np.where(np.isfinite(d), d, _BEHIND) * self.line_weight)
        if len(self.circle_points):
            p = undistort(self.circle_points, k, self.width, self.height)
            q = np.column_stack([p, np.ones(len(p))]) @ h_inv.T
            with np.errstate(invalid="ignore", divide="ignore"):
                pitch = q[:, :2] / q[:, 2:3]
                delta = pitch - self.basis.centres(dl, dw)[self.circle_index]
                rho = np.hypot(delta[:, 0], delta[:, 1])
                j = jacobians(h, pitch)
                det = j[:, 0, 0] * j[:, 1, 1] - j[:, 0, 1] * j[:, 1, 0]
                ux, uz = delta[:, 0] / rho, delta[:, 1] / rho
                # J^-T times the radial unit vector, written out for 2x2.
                gx = (j[:, 1, 1] * ux - j[:, 1, 0] * uz) / det
                gy = (-j[:, 0, 1] * ux + j[:, 0, 0] * uz) / det
                d = (rho - self.basis.radius[self.circle_index]) / np.hypot(gx, gy)
            out.append(np.where(np.isfinite(d), d, _BEHIND) * self.circle_weight)
        if len(self.kp_image):
            proj, front = project(h, self.basis.landmarks(dl, dw)[self.kp_index])
            proj = distort(proj, k, self.width, self.height)
            err = np.where(front[:, None] & np.isfinite(proj), proj - self.kp_image, _BEHIND)
            out.append(err.ravel() * self.kp_weight)
        if self.layout.lens:
            out.append(np.array([k * self.priors[0]]))
        if self.layout.size:
            out.append(np.array([dl * self.priors[1], dw * self.priors[2]]))
        if len(self.user_image):
            proj, front = project(h, self.basis.landmarks(dl, dw)[self.user_index])
            proj = distort(proj, k, self.width, self.height)
            err = np.where(front[:, None] & np.isfinite(proj), proj - self.user_image, _BEHIND)
            out.append(err.ravel() * self.user_weight)
        if len(self.user_line_points):
            p = undistort(self.user_line_points, k, self.width, self.height)
            lines = (self.basis.lines(dl, dw) @ h_inv)[self.user_line_index]
            with np.errstate(invalid="ignore", divide="ignore"):
                d = (p[:, 0] * lines[:, 0] + p[:, 1] * lines[:, 1] + lines[:, 2]) / np.hypot(lines[:, 0], lines[:, 1])
            out.append(np.where(np.isfinite(d), d, _BEHIND) * self.user_weight)
        return np.concatenate(out) if out else np.zeros(0)


def assign(h: np.ndarray, k: float, ev: Evidence, prims: dict[str, Primitive], gate: float,
           s: FitSettings, width: int, height: int) -> Assignment:
    """Nearest named marking for each evidence point (see module docs)."""
    n = len(ev)
    best_c = np.full(n, -1)
    best_d = np.full(n, np.inf)
    if not n:
        return Assignment(best_c, best_d)
    points = undistort(ev.points, k, width, height)
    pitch, front = to_pitch(h, points)
    cos_tol = np.cos(np.radians(s.orientation_tol_deg))
    probs = np.maximum(ev.probs, ev.probs[:, _MIRROR]) if s.mirror_names else ev.probs
    for c, class_id in enumerate(LINE_IDS):
        prim = prims.get(class_id)
        if prim is None:
            continue
        cand = np.nonzero(probs[:, c] >= s.semantic_threshold)[0]
        if not len(cand):
            continue
        d, normal, inside = distances(h, prim, points[cand], s.extent_margin_m, pitch[cand], front[cand])
        agree = np.abs(np.einsum("ij,ij->i", normal, ev.normals[cand])) >= cos_tol
        ok = inside & agree & (np.abs(d) <= gate) & (np.abs(d) < best_d[cand])
        best_c[cand[ok]] = c
        best_d[cand[ok]] = np.abs(d[ok])
    return Assignment(best_c, best_d)


def network_samples(detection: SemanticDetection, class_id: str, step: float) -> np.ndarray:
    """Points every ``step`` px along the network's line of ``class_id``."""
    for line in detection.lines:
        if line.class_id == class_id:
            pts = np.asarray(line.points, dtype=np.float64)
            out = [pts[0]]
            for a, b in zip(pts[:-1], pts[1:]):
                n = max(1, int(np.ceil(np.hypot(*(b - a)) / step)))
                out += [a + (b - a) * t for t in np.linspace(0, 1, n + 1)[1:]]
            return np.array(out)
    return np.zeros((0, 2))


def ground_problem(h: np.ndarray, k: float, size: tuple[float, float], ev: Evidence, assignment: Assignment,
                   detection: SemanticDetection, tb: TemplateBasis, gate: float, s: FitSettings, layout: Layout,
                   corrections: Corrections | None = None) -> tuple[GroundProblem, list[str], list[str]]:
    """The residuals of one refinement round (see the module docs), for a
    fixed ``assignment``. Also used by the camera model's fit, which feeds
    them the homography its camera implies."""
    w, hgt = detection.image_width, detection.image_height
    prims = primitives(tb.dimensions(*size))
    line_pos = {name: i for i, name in enumerate(tb.line_ids)}
    circle_pos = {name: i for i, name in enumerate(tb.circle_ids)}
    lp, li, lw, cp, ci, cw = [], [], [], [], [], []
    network_lines = []

    def add(class_id: str, pts: np.ndarray, sigma: float) -> None:
        if class_id in line_pos:
            lp.append(pts)
            li.append(np.full(len(pts), line_pos[class_id]))
            lw.append(np.full(len(pts), 1 / sigma))
        else:
            cp.append(pts)
            ci.append(np.full(len(pts), circle_pos[class_id]))
            cw.append(np.full(len(pts), 1 / sigma))

    for c, class_id in enumerate(LINE_IDS):
        prim = prims.get(class_id)
        if prim is None:
            continue
        sel = assignment.classes == c
        if sel.sum() >= 2:
            add(class_id, ev.points[sel], s.px(s.line_sigma_px, w))
        if sel.sum() < s.min_class_points:
            pts = network_samples(detection, class_id, s.px(s.network_line_step_px, w))
            if len(pts):
                d, _, inside = distances(h, prim, undistort(pts, k, w, hgt), s.extent_margin_m)
                pts = pts[inside & (np.abs(d) <= 2 * gate)]
                if len(pts) >= 2:
                    add(class_id, pts, s.px(s.network_line_sigma_px, w))
                    network_lines.append(class_id)

    def stack(parts: list[np.ndarray], shape: tuple[int, ...], dtype=np.float64) -> np.ndarray:
        return np.concatenate(parts) if parts else np.zeros(shape, dtype=dtype)

    landmark_pos = {name: i for i, name in enumerate(tb.landmark_ids)}
    kps = [kp for kp in detection.keypoints if kp.landmark_id in landmark_pos]
    kp_image = np.array([(kp.u, kp.v) for kp in kps]).reshape(-1, 2)
    kp_index = np.array([landmark_pos[kp.landmark_id] for kp in kps], dtype=np.int64)
    used: list[str] = []
    if len(kps):
        proj, front = project(h, tb.landmarks(*size)[kp_index])
        err = np.hypot(*(distort(proj, k, w, hgt) - kp_image).T)
        keep = front & (err <= 2 * gate)
        kp_image, kp_index = kp_image[keep], kp_index[keep]
        used = [kp.landmark_id for kp, ok in zip(kps, keep) if ok]
    user_image, user_index = np.zeros((0, 2)), np.zeros(0, dtype=np.int64)
    user_lines, user_line_index = np.zeros((0, 2)), np.zeros(0, dtype=np.int64)
    if corrections is not None and len(corrections):
        # Never gated: a correction holds however far the model is from it.
        unknown = [i for i in corrections.landmark_ids if i not in landmark_pos]
        if unknown:
            raise ValueError(f"Unknown landmark {unknown[0]!r}.")
        unknown = [i for i in corrections.line_ids if i not in line_pos]
        if unknown:
            raise ValueError(f"Unknown straight line {unknown[0]!r}.")
        user_image = corrections.image
        user_index = np.array([landmark_pos[i] for i in corrections.landmark_ids], dtype=np.int64)
        user_lines = corrections.line_ends.reshape(-1, 2)
        user_line_index = np.repeat(np.array([line_pos[i] for i in corrections.line_ids], dtype=np.int64), 2)
    problem = GroundProblem(
        w, hgt, tb, stack(lp, (0, 2)), stack(li, (0,), np.int64), stack(lw, (0,)), stack(cp, (0, 2)),
        stack(ci, (0,), np.int64), stack(cw, (0,)), kp_image, kp_index, 1 / s.px(s.keypoint_sigma_px, w), layout,
        (1 / s.lens_prior_sigma, 1 / s.length_prior_m, 1 / s.width_prior_m),
        user_image, user_index, 1 / s.px(s.correction_sigma_px, w), user_lines, user_line_index,
    )
    return problem, used, network_lines


def refine(h0: np.ndarray, ev: Evidence, detection: SemanticDetection, s: FitSettings = FitSettings(),
           dims: PitchDimensions = DEFAULT_PITCH, k0: float = 0.0, size0: tuple[float, float] = (0.0, 0.0),
           gates: tuple[float, ...] | None = None, corrections: Corrections | None = None) -> FitResult | None:
    """ICP-style refinement of ``h0`` (pitch to image, for ``dims``), with
    the lens coefficient and pitch size change (from ``dims``) starting at
    ``k0`` and ``size0``. ``gates`` overrides ``s.gates_px``, e.g. to run
    only some of the rounds. ``corrections`` are the user's clicks (see the
    module docs). ``None`` when the evidence holds too few residuals to fix
    the model."""
    gates = s.gates_px if gates is None else gates
    w, hgt = detection.image_width, detection.image_height
    tb = basis(dims)
    layout = Layout(s.lens, s.pitch_size)
    a, b = normalisers(w, hgt, dims)
    a_inv = np.linalg.inv(a)
    k = float(np.clip(k0, -s.lens_limit, s.lens_limit)) if s.lens else 0.0
    size = size0 if s.pitch_size else (0.0, 0.0)
    h = oriented(h0, undistort(ev.points, k, w, hgt))
    lower, upper = np.full(layout.count, -np.inf), np.full(layout.count, np.inf)
    if s.lens:
        lower[8], upper[8] = -s.lens_limit, s.lens_limit
    if s.pitch_size:
        i = 8 + s.lens
        lower[i], upper[i] = LENGTH_RANGE[0] - dims.length, LENGTH_RANGE[1] - dims.length
        lower[i + 1], upper[i + 1] = WIDTH_RANGE[0] - dims.width, WIDTH_RANGE[1] - dims.width
    result = None
    history = []
    for rounds, gate_ref in enumerate(gates, start=1):
        gate = s.px(gate_ref, w)
        prims = primitives(tb.dimensions(*size))
        assignment = assign(h, k, ev, prims, gate, s, w, hgt)
        problem, used, network_lines = ground_problem(h, k, size, ev, assignment, detection, tb, gate, s, layout,
                                                     corrections)
        if problem.size - layout.lens - 2 * layout.size < 8:
            return None
        hn0 = a @ h @ np.linalg.inv(b)
        hn0 = hn0 / np.linalg.norm(hn0)
        # With corrections the robust loss is applied here, to every residual
        # but theirs; without, the solver applies it, as tuned.
        split = problem.robust_size if problem.has_user else None

        def fun(x: np.ndarray) -> np.ndarray:
            r = problem.residuals(a_inv @ _chart(hn0, x[:8]) @ b, x)
            if split is None:
                return r
            return np.concatenate([cauchy(r[:split], s.robust_scale), r[split:]])

        x0 = np.zeros(layout.count)
        if s.lens:
            x0[8] = k
        if s.pitch_size:
            x0[8 + s.lens: 10 + s.lens] = size
        sol = least_squares(fun, x0, bounds=(lower, upper), loss="cauchy" if split is None else "linear",
                            f_scale=s.robust_scale, method="trf", x_scale="jac", max_nfev=s.max_evaluations)
        k = layout.k(sol.x)
        size = layout.size_change(sol.x)
        h = oriented(a_inv @ _chart(hn0, sol.x[:8]) @ b, undistort(ev.points, k, w, hgt))
        history.append(float(sol.cost))
        scale = max(1.0, float(np.median(np.abs(sol.fun))) / 0.6745)
        info = sol.jac.T @ sol.jac / scale**2
        result = FitResult(h, k, tb.dimensions(*size), assignment, used, network_lines, hn0, a, b, sol.x.copy(),
                           covariance(info), info, layout, scale, problem.size, w, hgt, rounds, history)
    if result is not None:
        # Final assignment at the last gate, for scoring and reporting.
        result.assignment = assign(h, k, ev, primitives(result.dimensions), s.px(gates[-1], w), s, w, hgt)
    return result


def spread(result: FitResult, pitch_points: np.ndarray, step: float = 1e-6) -> np.ndarray:
    """One-sigma image uncertainty (px, along the worst direction) of where
    each pitch point appears, from the covariance of the homography and lens
    parameters with the pitch size held at its estimate.

    Holding the size fixed matters: in a view of the right-hand end, the
    pitch length and the homography trade off exactly (a longer pitch moves
    every pitch coordinate, while the visible markings stay put), so the
    marginal covariance would report a huge uncertainty that says nothing
    about where the visible markings are."""
    if not len(pitch_points):
        return np.zeros(0)
    base, _ = result.to_image(pitch_points)
    n = 8 + result.layout.lens
    jac = np.empty((len(pitch_points), 2, n))
    for i in range(n):
        x = result.x.copy()
        x[i] += step
        moved, _ = result.to_image(pitch_points, x)
        jac[:, :, i] = (moved - base) / step
    cov = np.einsum("nik,kl,njl->nij", jac, covariance(result.information[:n, :n]), jac)
    return np.sqrt(np.maximum(np.linalg.eigvalsh(cov)[:, -1], 0))

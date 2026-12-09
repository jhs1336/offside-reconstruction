"""Fit the camera to the frame's evidence: steps 4 and 5.

The parameters are the camera's (``log f`` around a reference, a rotation
vector, the centre's change in metres), the lens coefficient and the pitch
length and width, so the fit stays a real camera throughout: seven
numbers for the ground plane where a homography has eight. The residuals
are:

- **Ground markings**, exactly as the hybrid fit computes them
  (``hybrid_calibration.fit.ground_problem``), through the homography the
  camera implies: classical line points on their named markings, the
  network's landmarks and lines, and the priors on the lens and the pitch
  size. Assignments are redone each round, as in the hybrid's iterative
  closest point.
- **Goal frames**, the 3D landmarks of step 4: points along the network's
  post and crossbar lines, against the image of each post's and
  crossbar's centreline (``goal_frame``). Posts give the image direction of
  the vertical; the crossbar, 2.5 m up, gives scale off the ground.
- **User clicks** on landmarks, on the ground or on the goal frame, and
  straight lines the user drew over (each drawn end's distance from its
  painted line): plain (not robust) residuals with a small sigma, so the
  camera passes through them.
- **Priors:** the focal length (``intrinsics.FocalPrior``), and optionally
  the camera position from other frames of the same camera
  (:class:`CameraPrior`).

Ground and goal residuals share a Cauchy loss; clicks and priors are kept
outside it, as in the hybrid fit. Pixel values are at 960 px wide and scale
with the frame width.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from scipy.optimize import least_squares

from ..hybrid_calibration.evidence import REFERENCE_WIDTH, Evidence
from ..hybrid_calibration.fit import (
    LENGTH_RANGE,
    WIDTH_RANGE,
    FitResult,
    FitSettings,
    GroundProblem,
    Layout,
    assign,
    cauchy,
    covariance,
    ground_problem,
)
from ..hybrid_calibration.lens import undistort
from ..hybrid_calibration.template import basis, inverse, primitives
from ..models import PitchDimensions
from ..pitch_model import landmark_map
from ..semantic_markings.classes import mirrored
from ..semantic_markings.models import SemanticDetection
from .camera import Camera
from .goal_frame import GOAL_HEIGHT_M, POST_WIDTH_M, landmark_3d_map
from .intrinsics import FocalPrior
from .pose import perturbed

_BEHIND = 1e3
#: Parameter names, in the order of the solution vector.
CAMERA_PARAMETERS = ("log_focal", "rot_x", "rot_y", "rot_z", "centre_x", "centre_y", "centre_z")


@dataclass(frozen=True)
class CameraPrior:
    """Where the camera is known to be from other frames of the same camera
    (a broadcast camera pans, tilts and zooms but stays put)."""

    position_m: tuple[float, float, float]
    sigma_m: float = 2.0
    #: What the prior came from, for reporting (incident IDs, say).
    sources: tuple[str, ...] = ()


@dataclass(frozen=True)
class CameraSettings:
    focal_prior: FocalPrior = field(default_factory=FocalPrior)
    #: Sigmas, lens and pitch-size priors for the ground evidence, as in
    #: the hybrid fit.
    ground: FitSettings = field(default_factory=FitSettings)
    #: Assignment gates per round (px at 960 wide). The start is already
    #: close: the camera nearest the hybrid's homography.
    gates_px: tuple[float, ...] = (6.0, 3.0)
    #: Use the network's goal posts and crossbars.
    goal_frame: bool = True
    goal_sigma_px: float = 2.0
    goal_step_px: float = 6.0
    #: Goal-line points further than this from their structure's image at
    #: the start of a round are left out of it (px at 960 wide), and how far
    #: past a post's or crossbar's ends one may lie (m).
    goal_gate_px: float = 12.0
    goal_extent_margin_m: float = 0.3
    #: Refit the pitch length and width with the camera. Off by default:
    #: the camera then uses exactly the pitch size of the ground calibration
    #: it belongs to, so the two share one world frame. (On the SoccerNet
    #: validation frames refitting it changed the results by under half a
    #: point.)
    fit_pitch_size: bool = False
    #: Noise of a user's click on a landmark.
    correction_sigma_px: float = 0.5
    max_evaluations: int = 80
    #: Factor applied to the reported standard deviations. The fit's formal
    #: covariance treats every line pixel as an independent measurement;
    #: pixels along one painted line are not (their errors come from the
    #: line's width, the lens model, the ground's flatness). On the SoccerNet
    #: validation frames the formal values were about 8 times too small
    #: against the camera fitted to the annotations (see the experiment
    #: write-up), so automatic calibrations use 8. Clicks are independent,
    #: so manual calibrations use 1.
    uncertainty_inflation: float = 1.0

    def px(self, value: float, width: int) -> float:
        return value * width / REFERENCE_WIDTH


@dataclass(frozen=True)
class Click:
    """A landmark a user clicked: ground (``pitch_model``) or goal frame
    (``goal_frame.landmarks_3d``)."""

    landmark_id: str
    u: float
    v: float


@dataclass(frozen=True)
class LineClick:
    """A straight painted line a user drew over: its ID (as
    ``pitch_model.straight_lines`` names it) and two image points on it."""

    line_id: str
    u1: float
    v1: float
    u2: float
    v2: float


def landmark_world(landmark_id: str, dims: PitchDimensions) -> np.ndarray | None:
    """World position of a ground or goal-frame landmark; ``None`` if unknown."""
    ground = landmark_map(dims).get(landmark_id)
    if ground is not None:
        return np.array([ground.x, 0.0, ground.z])
    above = landmark_3d_map(dims).get(landmark_id)
    return None if above is None else np.array(above.world)


def is_landmark(landmark_id: str) -> bool:
    return landmark_world(landmark_id, PitchDimensions()) is not None


def _affine_landmarks(ids: list[str], base: PitchDimensions) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """World positions of landmarks as ``p0 + dL * p_l + dW * p_w`` for a
    pitch ``dL`` longer and ``dW`` wider than ``base``."""
    longer = base.model_copy(update={"length": base.length + 1.0})
    wider = base.model_copy(update={"width": base.width + 1.0})
    p0, pl, pw = (np.array([landmark_world(i, d) for i in ids]).reshape(-1, 3) for d in (base, longer, wider))
    return p0, pl - p0, pw - p0


def _goal_ends(class_id: str, length: float, width: float, goal_width: float) -> tuple[np.ndarray, np.ndarray]:
    """End points of a goal-frame centreline for a pitch of the given size
    (``goal_frame.goal_segments``, written out so the size can vary)."""
    side = "left" if "_left_" in class_id else "right"
    x0 = 0.0 if side == "left" else length
    cz, hw, e = width / 2, goal_width / 2, POST_WIDTH_M / 2
    if class_id.endswith("crossbar"):
        y = GOAL_HEIGHT_M + e
        return np.array([x0, y, cz - hw - 2 * e]), np.array([x0, y, cz + hw + 2 * e])
    z = cz - hw - e if class_id.endswith("post_top") else cz + hw + e
    return np.array([x0, 0.0, z]), np.array([x0, GOAL_HEIGHT_M + POST_WIDTH_M, z])


GOAL_CLASSES = tuple(f"goal_{s}_{p}" for s in ("left", "right") for p in ("post_top", "post_bottom", "crossbar"))


def _polyline_samples(points: list, step: float) -> np.ndarray:
    pts = np.asarray(points, dtype=np.float64)
    out = [pts[0]]
    for a, b in zip(pts[:-1], pts[1:]):
        n = max(1, int(np.ceil(np.hypot(*(b - a)) / step)))
        out += [a + (b - a) * t for t in np.linspace(0, 1, n + 1)[1:]]
    return np.array(out)


@dataclass
class GoalEvidence:
    """Network goal-frame points (image pixels, as seen) and the structure
    each belongs to."""

    points: np.ndarray
    class_ids: list[str]
    index: np.ndarray

    def __len__(self) -> int:
        return len(self.points)


def goal_evidence(cam: Camera, detection: SemanticDetection, dims: PitchDimensions, s: CameraSettings,
                  gate_px: float) -> GoalEvidence:
    """Points along the network's goal-frame lines that lie near the image of
    their structure (under the class's own name or its left-right mirror,
    whichever is nearer) and within its extent."""
    w = cam.width
    step, gate = s.px(s.goal_step_px, w), s.px(gate_px, w)
    pts_out, ids, index = [], [], []
    for line in detection.lines:
        if line.kind != "goal_frame" or line.class_id not in GOAL_CLASSES:
            continue
        raw = _polyline_samples(line.points, step)
        samples = undistort(raw, cam.lens_k, cam.width, cam.height)
        best = None
        for name in dict.fromkeys((line.class_id, mirrored(line.class_id))):
            a3, b3 = _goal_ends(name, dims.length, dims.width, dims.goal_width)
            (a, b), front = cam.project_undistorted(np.vstack([a3, b3]))
            if not front.all():
                continue
            d = b - a
            length2 = float(d @ d)
            if length2 < 1e-6:
                continue
            normal = np.array([-d[1], d[0]]) / np.sqrt(length2)
            dist = np.abs((samples - a) @ normal)
            t = ((samples - a) @ d) / length2
            m = s.goal_extent_margin_m / float(np.linalg.norm(b3 - a3))
            keep = (dist <= gate) & (t >= -m) & (t <= 1 + m)
            score = int(keep.sum())
            if score >= 2 and (best is None or score > best[0]):
                best = (score, name, raw[keep])
        if best is None:
            continue
        _, name, kept = best
        if name in ids:
            continue  # the class and its mirror both matched one structure
        pts_out.append(kept)
        index.append(np.full(len(kept), len(ids)))
        ids.append(name)
    if not pts_out:
        return GoalEvidence(np.zeros((0, 2)), [], np.zeros(0, dtype=np.int64))
    return GoalEvidence(np.vstack(pts_out), ids, np.concatenate(index))


@dataclass
class CameraFit:
    camera: Camera
    #: Pitch size the camera refers to (fitted or as given).
    dimensions: PitchDimensions
    #: Solution vector (camera parameters, then lens and size if fitted) at
    #: the last round, with its covariance and information matrix, the
    #: reference camera it is relative to, and the parameter names.
    x: np.ndarray
    covariance: np.ndarray
    information: np.ndarray
    reference: Camera
    names: tuple[str, ...]
    layout: Layout
    residual_scale: float
    #: RMS of the ground and goal residuals (px), over points within the
    #: last gate.
    ground_rms_px: float | None
    goal_rms_px: float | None
    goal_classes: list[str]
    goal_points: int
    clicks: list[Click]
    click_errors_px: list[float]
    prior: CameraPrior | None
    settings: CameraSettings
    #: The ground problem of the last round, for diagnostics.
    ground: GroundProblem | None = None
    #: Where the camera puts each clicked landmark (``None`` behind it).
    click_fitted: list[tuple[float, float] | None] = field(default_factory=list)

    def camera_at(self, x: np.ndarray) -> Camera:
        k = float(x[7]) if self.layout.lens else self.camera.lens_k
        cam = perturbed(self.reference, x[:7], self.reference.focal_px, self.reference.centre,
                        self.reference.rotation)
        return Camera(cam.focal_px, cam.rotation, cam.centre, cam.width, cam.height, k)


def _layout_vector(layout: Layout, x: np.ndarray) -> np.ndarray:
    """The hybrid fit's solution vector holding only lens and size, as
    ``GroundProblem.residuals`` reads them."""
    out = np.zeros(layout.count)
    out[8:] = x[7:]
    return out


@dataclass(frozen=True)
class GroundSamples:
    """Ground points (world metres, ``y = 0``) and where a homography puts
    them in the image, each with ``sigma_px``."""

    world: np.ndarray
    image: np.ndarray
    sigma_px: float


def fit_camera(start: Camera, result: FitResult | None, base: PitchDimensions, detection: SemanticDetection | None,
               evidence: Evidence | None, clicks: list[Click] = (), prior: CameraPrior | None = None,
               s: CameraSettings = CameraSettings(), lens: bool = True, size: bool = True,
               click_sigma_px: float | None = None, robust_clicks: bool = False,
               samples: GroundSamples | None = None, line_clicks: list[LineClick] = ()) -> CameraFit:
    """Refine ``start`` on the evidence.

    ``result`` is the hybrid fit the evidence was assigned under (its pitch
    size is the starting size, relative to ``base``, the size the priors are
    centred on). Without ``result``, ``detection`` and ``evidence`` (manual
    calibration), only the clicks and priors are used, with
    ``click_sigma_px`` and, if ``robust_clicks``, a robust loss, since
    manual clicks are placed by eye. ``lens`` and ``size`` choose whether
    the lens coefficient and pitch size are fitted. ``samples`` are ground
    points with where a manual calibration's homography puts them, so the
    camera follows the whole fitted pitch and not only the clicks.
    ``line_clicks`` are straight lines the user drew over, weighted like the
    clicks.
    """
    w, hgt = start.width, start.height
    gs = s.ground
    use_ground = result is not None and detection is not None and evidence is not None
    layout = Layout(lens and use_ground and gs.lens, size and use_ground and gs.pitch_size)
    tb = basis(base)
    size0 = (0.0, 0.0)
    if result is not None and layout.size:
        size0 = (result.dimensions.length - base.length, result.dimensions.width - base.width)
    n_cam = 7
    n = n_cam + layout.lens + 2 * layout.size
    names = CAMERA_PARAMETERS + (("lens_k",) if layout.lens else ()) + (("d_length", "d_width") if layout.size else ())
    lower, upper = np.full(n, -np.inf), np.full(n, np.inf)
    lower[0], upper[0] = -3.0, 3.0
    if layout.lens:
        lower[7], upper[7] = -gs.lens_limit, gs.lens_limit
    if layout.size:
        i = 7 + layout.lens
        lower[i], upper[i] = LENGTH_RANGE[0] - base.length, LENGTH_RANGE[1] - base.length
        lower[i + 1], upper[i + 1] = WIDTH_RANGE[0] - base.width, WIDTH_RANGE[1] - base.width
    sigma_click = s.px(s.correction_sigma_px if click_sigma_px is None else click_sigma_px, w)
    log_prior = np.log(s.focal_prior.focal(w))
    clicks = [c for c in clicks if is_landmark(c.landmark_id)]
    click_image = np.array([(c.u, c.v) for c in clicks]).reshape(-1, 2)
    click_world = _affine_landmarks([c.landmark_id for c in clicks], base)
    line_pos = {name: i for i, name in enumerate(tb.line_ids)}
    line_clicks = [c for c in line_clicks if c.line_id in line_pos]
    line_ends = np.array([((c.u1, c.v1), (c.u2, c.v2)) for c in line_clicks], dtype=np.float64).reshape(-1, 2)
    line_index = np.repeat(np.array([line_pos[c.line_id] for c in line_clicks], dtype=np.int64), 2)

    cam = start
    k = start.lens_k
    x_size = size0
    gates = s.gates_px if use_ground else (0.0,)
    out: CameraFit | None = None
    for gate_ref in gates:
        reference = Camera(cam.focal_px, cam.rotation, cam.centre, w, hgt, k)
        dims = tb.dimensions(*x_size)
        problem = None
        goal = GoalEvidence(np.zeros((0, 2)), [], np.zeros(0, dtype=np.int64))
        if use_ground:
            gate = s.px(gate_ref, w)
            h = reference.ground_homography()
            assignment = assign(h, k, evidence, primitives(dims), gate, gs, w, hgt)
            problem, _, _ = ground_problem(h, k, x_size, evidence, assignment, detection, tb, gate, gs, layout)
            if s.goal_frame:
                goal = goal_evidence(reference, detection, dims, s, 2 * gate_ref)
        goal_weight = 1 / s.px(s.goal_sigma_px, w)

        def split(x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
            c = perturbed(reference, x[:n_cam], reference.focal_px, reference.centre, reference.rotation)
            kk = float(x[7]) if layout.lens else k
            dl, dw = (float(x[7 + layout.lens]), float(x[8 + layout.lens])) if layout.size else x_size
            c = Camera(c.focal_px, c.rotation, c.centre, w, hgt, kk)
            robust, plain = [], []
            if problem is not None:
                robust.append(problem.residuals(c.ground_homography(), _layout_vector(layout, x)))
            if len(goal):
                ends = np.array([np.concatenate(_goal_ends(cid, base.length + dl, base.width + dw, base.goal_width))
                                 for cid in goal.class_ids]).reshape(-1, 3)
                image, front = c.project_undistorted(ends)
                a, b = image[0::2], image[1::2]
                ok = front[0::2] & front[1::2]
                lines = np.cross(np.column_stack([a, np.ones(len(a))]), np.column_stack([b, np.ones(len(b))]))
                li = lines[goal.index]
                p = undistort(goal.points, kk, w, hgt)
                with np.errstate(invalid="ignore", divide="ignore"):
                    d = (p[:, 0] * li[:, 0] + p[:, 1] * li[:, 1] + li[:, 2]) / np.hypot(li[:, 0], li[:, 1])
                d = np.where(ok[goal.index] & np.isfinite(d), d, _BEHIND)
                robust.append(d * goal_weight)
            if samples is not None:
                proj, front = c.project(samples.world)
                err = np.where(front[:, None] & np.isfinite(proj), proj - samples.image, _BEHIND) / samples.sigma_px
                robust.append(err.ravel())
            if len(clicks):
                world = click_world[0] + dl * click_world[1] + dw * click_world[2]
                proj, front = c.project(world)
                err = np.where(front[:, None] & np.isfinite(proj), proj - click_image, _BEHIND) / sigma_click
                (robust if robust_clicks else plain).append(err.ravel())
            if len(line_clicks):
                h_inv = inverse(c.ground_homography())
                if h_inv is None:
                    d = np.full(len(line_ends), _BEHIND)
                else:
                    lines = (tb.lines(dl, dw) @ h_inv)[line_index]
                    p = undistort(line_ends, kk, w, hgt)
                    with np.errstate(invalid="ignore", divide="ignore"):
                        d = (p[:, 0] * lines[:, 0] + p[:, 1] * lines[:, 1] + lines[:, 2]) / np.hypot(lines[:, 0],
                                                                                                      lines[:, 1])
                    d = np.where(np.isfinite(d), d, _BEHIND)
                (robust if robust_clicks else plain).append(d / sigma_click)
            plain.append(np.array([(np.log(c.focal_px) - log_prior) / s.focal_prior.sigma_log]))
            if prior is not None:
                plain.append((c.centre - np.asarray(prior.position_m)) / prior.sigma_m)
            return (np.concatenate(robust) if robust else np.zeros(0)), np.concatenate(plain)

        def fun(x: np.ndarray) -> np.ndarray:
            r, p = split(x)
            return np.concatenate([cauchy(r, gs.robust_scale), p])

        x0 = np.zeros(n)
        if layout.lens:
            x0[7] = k
        if layout.size:
            x0[7 + layout.lens: 9 + layout.lens] = x_size
        sol = least_squares(fun, x0, bounds=(lower, upper), method="trf", x_scale="jac", max_nfev=s.max_evaluations)
        scale = max(1.0, float(np.median(np.abs(sol.fun))) / 0.6745)
        # The information matrix, with each row's own scale: measurements
        # are scaled by the residuals' robust spread, and line-pixel
        # evidence (ground and goal) also by the inflation, since its pixels
        # are not independent; priors stand as they are, so a parameter the
        # frame does not measure keeps its prior's uncertainty.
        n_robust = len(sol.fun) - len(split(sol.x)[1])
        divisor = np.full(len(sol.fun), scale)
        n_evidence = (0 if problem is None else problem.robust_size) + len(goal)
        divisor[:n_evidence] *= s.uncertainty_inflation
        if problem is not None:
            n_priors = layout.lens + 2 * layout.size
            divisor[problem.robust_size - n_priors:problem.robust_size] = 1.0
        n_plain_priors = 1 + (3 if prior is not None else 0)
        divisor[len(sol.fun) - n_plain_priors:] = 1.0
        assert n_robust >= n_evidence
        weighted = sol.jac / divisor[:, None]
        info = weighted.T @ weighted
        k = float(sol.x[7]) if layout.lens else k
        if layout.size:
            x_size = (float(sol.x[7 + layout.lens]), float(sol.x[8 + layout.lens]))
        fitted = perturbed(reference, sol.x[:n_cam], reference.focal_px, reference.centre, reference.rotation)
        cam = Camera(fitted.focal_px, fitted.rotation, fitted.centre, w, hgt, k)
        robust, _ = split(sol.x)
        n_ground = 0 if problem is None else problem.robust_size
        ground_px = robust[:n_ground]
        gate_px = s.px(gates[-1], w) if use_ground else np.inf
        out = CameraFit(
            camera=cam, dimensions=tb.dimensions(*x_size), x=sol.x.copy(), covariance=covariance(info),
            information=info, reference=reference, names=names, layout=layout, residual_scale=scale,
            ground_rms_px=_rms(ground_px, problem, gate_px), goal_rms_px=None, goal_classes=goal.class_ids,
            goal_points=len(goal), clicks=list(clicks), click_errors_px=[], prior=prior, settings=s, ground=problem)
        if len(goal):
            d = robust[n_ground:n_ground + len(goal)] / goal_weight
            near = np.abs(d) <= s.px(2 * gates[-1], w)
            out.goal_rms_px = float(np.sqrt(np.mean(d[near] ** 2))) if near.any() else None
    if len(clicks):
        world = np.array([landmark_world(cl.landmark_id, out.dimensions) for cl in clicks])
        proj, front = out.camera.project(world)
        out.click_errors_px = [float(np.hypot(*(p - q))) if f else float("inf")
                               for p, q, f in zip(proj, click_image, front)]
        out.click_fitted = [(float(p[0]), float(p[1])) if f and np.all(np.isfinite(p)) else None
                            for p, f in zip(proj, front)]
    return out


def _rms(robust: np.ndarray, problem: GroundProblem | None, gate_px: float) -> float | None:
    """RMS pixel distance of the classical line points (the first block of
    the ground residuals), over those within the gate."""
    if problem is None or not len(problem.line_points):
        return None
    d = robust[: len(problem.line_points)] / problem.line_weight
    near = np.abs(d) <= gate_px
    return float(np.sqrt(np.mean(d[near] ** 2))) if near.any() else None

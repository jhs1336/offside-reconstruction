"""Approach C's fit: the body model's mesh moved, scaled, turned and
slightly re-posed until it agrees with the frame and the pitch.

**Start.** Approach A's placement of the same estimate (``placement``):
the camera-frame mesh turned into pitch axes and scaled along the camera's
rays until its lowest point touches the pitch. It projects exactly where
the model put it.

**Unknowns**, per person: a change of the body's free pose parameters
(``body.FREE_DOFS``, radians), a turn ``w`` of the whole body (axis-angle,
world axes), a log size ``l`` and a move ``tau`` (metres). The posed body
goes to the world as

    world = pivot_0 + tau + exp(l) R(w) s_0 R_cam^T (body(pose) - body_pivot_0)

about the start's hips' middle (``pivot_0``): at zero it is the start.
Shape and scale parameters stay the model's: the proportions are kept,
only the size changes.

**Energy** ``E = w_r E_reprojection + w_g E_ground + w_s E_stature +
w_u E_upright + w_p E_pose``, each term a sum of squared residuals over
their spreads (as approach B's, ``geometric.problem``):

- ``reprojection``: the body's canonical landmarks through the calibrated
  camera (pinhole; the 2D landmarks have the lens removed) against the 2D
  landmarks: ``pixel_sigma`` of the box height over the square root of the
  confidence, robust beyond 3 spreads. Without usable 2D landmarks the
  start's own projection stands in (the body then stays on its image);
- ``ground``: the lower foot's lowest vertex on the pitch (or at the
  airborne height); a foot known to be planted on it; no vertex more than
  1 cm below it; the feet's horizontal centre at the person's ground
  position, within its covariance plus 10 cm (as B), with a loss that
  levels off (Geman-McClure): a ground position many spreads from where
  the image stands the body (a mask or box estimate of a hidden person)
  stops pulling, instead of tipping the body over to reach it;
- ``stature``: the body's standing height against the class prior (B's
  ``skeleton.STATURE_PRIOR``): with the ground, what sets the size where
  the model's own depth guess left it;
- ``upright``: the trunk (hips' middle to neck) within about 10 degrees of
  the vertical, as B: the image shows a lean across its view, which
  overrides this; a lean along the camera's ray it cannot see;
- ``pose``: the pose change and the body's turn against zero (the model's
  estimate is the prior): what keeps the joints plausible and the body
  looking as the model made it.

**Someone partly hidden** behind another person (``FitTarget.hidden``, made by
``hidden``) has little of this evidence. Their height is then their own instead of
the class's, their legs may move further from where they start (``loose_sigma_rad``),
and a part without a 2D landmark must be where it is out of sight, or seen as
theirs: ``hidden_sigma`` of the box height for how far outside it lies. Where they stand keeps
pulling from far (``hidden_position_scale``): one slid 1.9 m along the ray without it.

The fit is L-BFGS on all the people of a batch at once (their energies
are independent). Then the Laplace spread of the stature and of the
body's place, from a finite-difference Jacobian of the residuals.
"""

from __future__ import annotations

import math
import time
from collections.abc import Callable
from dataclasses import dataclass, field

import numpy as np
import torch

from backend.vision.calibration.camera_model.camera import Camera
from backend.vision.calibration.hybrid_calibration.lens import undistort
from backend.vision.pose.landmarks import INDEX, LANDMARKS

from ..geometric.problem import GroundEvidence
from ..geometric.skeleton import DEFAULT_STATURE, STATURE_PRIOR
from ..mhr import CANONICAL_TO_MHR, MHR_INDEX, SUPPORT
from .body import PosableBodies
from .offsets import apply as apply_offsets

TERMS: tuple[str, ...] = ("reprojection", "ground", "stature", "upright", "pose")
#: Canonical landmarks the body has a point for (all but the top of the head).
FITTED: tuple[int, ...] = tuple(INDEX[n] for n in LANDMARKS if n != "head_top")
_HIPS = (MHR_INDEX["left_hip"], MHR_INDEX["right_hip"])
_NECK = MHR_INDEX["neck"]
_FOOT_POINTS = {side: tuple(MHR_INDEX[f"{side}_{p}"] for p in ("ankle", "heel", "big_toe", "small_toe"))
                for side in ("left", "right")}
#: Confidence given to the start's own projection when there are no 2D landmarks.
_SELF_CONFIDENCE = 0.25


@dataclass(frozen=True)
class Weights:
    reprojection: float = 1.0
    ground: float = 1.0
    stature: float = 1.0
    upright: float = 1.0
    pose: float = 1.0

    def of(self, term: str) -> float:
        return float(getattr(self, term))


@dataclass(frozen=True)
class HybridSettings:
    weights: Weights = field(default_factory=Weights)
    #: 2D landmarks below this confidence are not used.
    min_confidence: float = 0.3
    #: A landmark's spread: this share of the box height over the square
    #: root of its confidence, at least ``min_pixel_sigma`` (as B).
    pixel_sigma: float = 0.02
    min_pixel_sigma: float = 1.0
    reprojection_robust: float = 3.0
    #: The lower foot on the pitch (B's value: ground contact fixes depth).
    contact_sigma_m: float = 0.02
    airborne_sigma_m: float = 0.1
    planted_sigma_m: float = 0.02
    #: No vertex further than ``penetration_tolerance_m`` below the pitch.
    penetration_sigma_m: float = 0.01
    penetration_tolerance_m: float = 0.01
    #: Added in quadrature to the ground position's own spread (as B).
    ground_extra_m: float = 0.1
    clicked_sigma_m: float = 0.15
    ground_robust: float = 3.0
    #: Multiplies the ground position's residuals within the ground term
    #: (0: the feet's contact with the pitch only).
    position_weight: float = 1.0
    #: The ground position's loss levels off beyond this many spreads (its
    #: energy is at most this squared). With B's linear-growing loss a
    #: 44 px player whose ground position was 3.3 m from the image's was
    #: tipped 60 degrees over to reach it.
    position_scale: float = 3.0
    #: The trunk's lean from the vertical, as a sine (0.17: about 10 degrees; B's).
    lean_sigma: float = 0.17
    #: How far the pose parameters may move from the model's estimate
    #: (radians, per parameter), and the whole body's turn. On landmarks
    #: hidden from the model and the fit (``evaluation hybrid-bodies
    #: holdout``), 0.4 clearly fitted the given landmarks at the hidden
    #: ones' expense; 0.05-0.2 were within noise of each other and of the
    #: start, 0.1 the best share within 5% of the box height.
    pose_sigma_rad: float = 0.1
    rotation_sigma_rad: float = 0.5
    #: Vertices within this distance of a foot's ankle, heel or toes (at
    #: the model's size) are that foot's.
    foot_radius_m: float = 0.12
    #: L-BFGS iterations. On a 15-person incident, 60 left the energy 14%
    #: above its minimum, 100 within 0.1% (about 1 s a person on the GPU).
    max_iterations: int = 100
    #: People fitted together (fewer if the device runs out of memory). The
    #: whole frame at once is faster than in parts: one shared sequence of
    #: body evaluations instead of one per part.
    batch_size: int = 16
    #: Compute the Laplace spreads (a finite-difference Jacobian: one body
    #: evaluation per unknown).
    uncertainty: bool = True
    #: The 2D model's vertical definition offsets against the body model's
    #: keypoints (``offsets``: 26 values, box heights), taken off the 2D
    #: landmarks before the fit; ``None``: the landmarks as given.
    landmark_offsets: tuple[float, ...] | None = None
    #: Of someone partly hidden: the spread of their legs' pose about the start
    #: (radians), and of how far (shares of the box height) a part nobody sees may
    #: lie from where it could be hidden. Choices; what the whole gives is measured
    #: (docs/experiments/hidden-players.md).
    loose_sigma_rad: float = 0.3
    hidden_sigma: float = 0.03
    #: ``position_scale`` for them: little else says how far away they are, and the place is
    #: from their own track, without the feet of whoever is in front.
    hidden_position_scale: float = 15.0


@dataclass(frozen=True)
class Hidden:
    """What stands in for what is not seen of someone partly behind another."""

    #: Their own height and its spread (m); ``None``: the class's.
    stature: tuple[float, float] | None = None
    #: The free pose parameters (positions in ``body.FREE_DOFS``) that are loose.
    loose: tuple[int, ...] = ()
    #: How far (px) each pixel is from where they may be: their own mask and those of
    #: the people in front; and the pixel of its corner. ``None``: not known.
    away: np.ndarray | None = None
    corner: tuple[int, int] = (0, 0)


@dataclass(frozen=True)
class Start:
    """The estimate in the camera frame and where approach A put it."""

    #: The model's translation of the body (camera frame).
    translation: np.ndarray
    #: A's scale about the camera centre, and the shift it added after
    #: (``anchored``; zero for ``contact``).
    scale: float
    shift: np.ndarray
    rest_height_m: float


@dataclass(frozen=True)
class FitTarget:
    key: str
    class_name: str
    box: tuple[float, float, float, float]
    #: Canonical ``(26, 3)`` landmarks in frame pixels, or ``None``.
    landmarks: np.ndarray | None
    ground: GroundEvidence | None
    start: Start
    hidden: Hidden | None = None


@dataclass
class PersonFit:
    #: World ``(V, 3)`` and ``(70, 3)``, at the start and fitted.
    vertices: np.ndarray
    keypoints: np.ndarray
    start_vertices: np.ndarray
    start_keypoints: np.ndarray
    #: Model-frame MHR70 keypoints (camera axes, the model's size), start and fitted.
    body_keypoints: np.ndarray
    start_body_keypoints: np.ndarray
    stature_m: float
    #: Size against the start (``exp(l)``), turn ``R(w)`` and move ``tau``.
    scale: float
    rotation: np.ndarray
    move: np.ndarray
    #: The pose parameters' change (radians).
    delta: np.ndarray
    #: The similarity from the posed body (camera axes, no translation) to the world.
    pivot: np.ndarray
    body_pivot: np.ndarray
    world_scale: float
    world_rotation: np.ndarray
    energies: dict[str, float]
    start_energies: dict[str, float]
    #: The body model's parameters with the pose change applied.
    params: dict[str, list[float]] = field(default_factory=dict)
    stature_sigma_m: float | None = None
    depth_sigma_m: float | None = None
    position_sigma_m: float | None = None
    #: The 2D landmarks were missing: the start's projection stood in.
    self_targets: bool = False


@dataclass
class FitResult:
    people: list[PersonFit]
    evaluations: int
    elapsed_s: float


# ----------------------------------------------------------------- helpers


def robust(r: torch.Tensor, c: float) -> torch.Tensor:
    """Pseudo-Huber as a residual (``geometric.problem.robust``)."""
    q = torch.sqrt(1.0 + (r / c) ** 2)
    return r * torch.sqrt(2.0 / (1.0 + q))


def redescending(e: torch.Tensor, c: float | torch.Tensor) -> torch.Tensor:
    """Geman-McClure on a vector's length, as a residual: the energy
    ``c² |e|² / (|e|² + c²)`` is quadratic near zero and levels off at ``c²``."""
    n2 = (e * e).sum(-1, keepdim=True)
    return e * c / torch.sqrt(n2 + c * c)


def rotation_matrix(w: torch.Tensor) -> torch.Tensor:
    """Axis-angle ``(N, 3)`` to rotations ``(N, 3, 3)``, smooth at zero."""
    th2 = (w * w).sum(-1)[:, None, None]
    th = torch.sqrt(th2 + 1e-12)
    zero = torch.zeros_like(w[:, 0])
    K = torch.stack([zero, -w[:, 2], w[:, 1], w[:, 2], zero, -w[:, 0], -w[:, 1], w[:, 0], zero], -1).reshape(-1, 3, 3)
    a = torch.sin(th) / th
    b = (1.0 - torch.cos(th)) / (th2 + 1e-12)
    b = torch.where(th2 < 1e-8, torch.full_like(b, 0.5), b)
    return torch.eye(3, device=w.device, dtype=w.dtype) + a * K + b * (K @ K)


def stature_prior(class_name: str) -> tuple[float, float]:
    return STATURE_PRIOR.get(class_name, DEFAULT_STATURE)


def _canonical(kp: torch.Tensor) -> torch.Tensor:
    """MHR70 ``(N, 70, 3)`` to the fitted canonical landmarks ``(N, len(FITTED), 3)``."""
    out = []
    for j in FITTED:
        name = LANDMARKS[j]
        out.append(kp[:, list(_HIPS)].mean(1) if name == "pelvis" else kp[:, CANONICAL_TO_MHR[name]])
    return torch.stack(out, 1)


def foot_masks(vertices: np.ndarray, keypoints: np.ndarray, radius: float) -> np.ndarray:
    """``(2, V)``: each vertex near the left or the right foot's points
    (nearer that foot than the other)."""
    d = []
    for side in ("left", "right"):
        pts = keypoints[list(_FOOT_POINTS[side])]
        d.append(np.linalg.norm(vertices[:, None] - pts[None], axis=-1).min(1))
    d = np.stack(d)
    return np.stack([(d[0] < radius) & (d[0] <= d[1]), (d[1] < radius) & (d[1] < d[0])])


# ------------------------------------------------------------------ problem


class _Batch:
    """The fit of one batch of people (tensors on the body model's device)."""

    def __init__(self, body: PosableBodies, camera: Camera, targets: list[FitTarget], settings: HybridSettings,
                 fallback_2d: list[np.ndarray]) -> None:
        self.body, self.camera, self.targets, self.s = body, camera, targets, settings
        dev = body.device
        f32 = torch.float32
        self.dev, self.N, self.F = dev, len(targets), body.dofs
        T = lambda a: torch.as_tensor(np.asarray(a, np.float32), device=dev)  # noqa: E731
        self.R, self.C = T(camera.rotation), T(camera.centre)
        K = camera.intrinsic_matrix
        self.K = (float(K[0, 0]), float(K[1, 1]), float(K[0, 2]), float(K[1, 2]))
        with torch.no_grad():
            v0, k0 = body(torch.zeros((self.N, self.F), device=dev, dtype=f32))
        self.v0, self.k0 = v0, k0
        v0n, k0n = v0.cpu().numpy(), k0.cpu().numpy()
        self.pivot0 = k0[:, list(_HIPS)].mean(1)
        s0 = np.array([t.start.scale for t in targets])
        t0 = np.array([t.start.translation for t in targets])
        shift = np.array([t.start.shift for t in targets])
        self.s0 = T(s0)
        # The start's world pivot: C + s0 R^T (pivot0 + t0) + shift.
        self.base = self.C + self.s0[:, None] * ((self.pivot0 + T(t0)) @ self.R) + T(shift)
        self.rest = T([t.start.rest_height_m for t in targets])
        mu_sd = np.array([t.hidden.stature if t.hidden is not None and t.hidden.stature is not None
                          else stature_prior(t.class_name) for t in targets])
        self.mu, self.sd = T(mu_sd[:, 0]), T(mu_sd[:, 1])
        self.hidden = [i for i, t in enumerate(targets) if t.hidden is not None]
        self.position_scale: float | torch.Tensor = settings.position_scale
        self.pose_sd: float | torch.Tensor = settings.pose_sigma_rad
        if self.hidden:
            spread = np.full((self.N, self.F), settings.pose_sigma_rad)
            for i in self.hidden:
                spread[i, list(targets[i].hidden.loose)] = settings.loose_sigma_rad
            self.pose_sd = T(spread)
            self.position_scale = T([[settings.position_scale if t.hidden is None else settings.hidden_position_scale] for t in targets])
        self.away = {i: (T(targets[i].hidden.away), targets[i].hidden.corner,
                         max(settings.hidden_sigma * (targets[i].box[3] - targets[i].box[1]), settings.min_pixel_sigma))
                     for i in self.hidden if targets[i].hidden.away is not None}
        self.feet = torch.as_tensor(np.stack([foot_masks(v, k, settings.foot_radius_m) for v, k in zip(v0n, k0n)]),
                                    device=dev)
        self.has_foot = self.feet.any(-1)
        # 2D targets, pinhole pixels.
        n_fit = len(FITTED)
        uv = np.zeros((self.N, n_fit, 2))
        sig = np.ones((self.N, n_fit))
        valid = np.zeros((self.N, n_fit), bool)
        self.self_targets = []
        for i, t in enumerate(targets):
            h = max(t.box[3] - t.box[1], 1.0)
            lm = None
            if t.landmarks is not None:
                offsets = None if settings.landmark_offsets is None else np.asarray(settings.landmark_offsets)
                lm = apply_offsets(np.asarray(t.landmarks, np.float64), offsets, h)[list(FITTED)]
            ok = (np.zeros(n_fit, bool) if lm is None else
                  np.isfinite(lm[:, 0]) & np.isfinite(lm[:, 2]) & (lm[:, 2] >= settings.min_confidence))
            own = not ok.any()
            if own:
                # No usable 2D: the start's own projection keeps the body on its image.
                lm = np.asarray(fallback_2d[i], np.float64)[list(FITTED)]
                lm = np.column_stack([lm, np.full(n_fit, _SELF_CONFIDENCE)])
                ok = np.isfinite(lm[:, 0])
            self.self_targets.append(own)
            uv[i, ok] = undistort(lm[ok, :2], camera.lens_k, camera.width, camera.height)
            sig[i] = np.maximum(settings.pixel_sigma * h / np.sqrt(np.clip(np.nan_to_num(lm[:, 2]), 1e-3, 1.0)),
                                settings.min_pixel_sigma)
            valid[i] = ok
        self.uv, self.sig, self.valid = T(uv), T(sig), torch.as_tensor(valid, device=dev)
        # Ground.
        has, target, white = np.zeros(self.N, bool), np.zeros((self.N, 2)), np.tile(np.eye(2), (self.N, 1, 1))
        c_target, c_sigma, planted = np.zeros(self.N), np.full(self.N, settings.contact_sigma_m), np.zeros((self.N, 2), bool)
        for i, t in enumerate(targets):
            g = t.ground
            if g is None:
                continue
            if g.airborne_height_m is not None:
                c_target[i], c_sigma[i] = g.airborne_height_m, settings.airborne_sigma_m
            planted[i] = [bool(p) for p in g.planted]
            cov = np.asarray(g.covariance_m2, np.float64)
            if g.method == "clicked":
                cov = np.eye(2) * settings.clicked_sigma_m ** 2
            cov = cov + np.eye(2) * settings.ground_extra_m ** 2
            has[i], target[i] = True, g.pitch_m
            white[i] = np.linalg.inv(np.linalg.cholesky(cov))
        self.has_ground = torch.as_tensor(has, device=dev)
        self.g_target, self.g_white = T(target), T(white)
        self.c_target, self.c_sigma = T(c_target), T(c_sigma)
        self.planted = torch.as_tensor(planted, device=dev)
        self.w = {term: math.sqrt(settings.weights.of(term)) for term in TERMS}

    @property
    def size(self) -> int:
        return self.F + 7

    def split(self, P: torch.Tensor):
        F = self.F
        return P[:, :F], P[:, F:F + 3], P[:, F + 3], P[:, F + 4:F + 7]

    def world(self, P: torch.Tensor, posed=None):
        """World vertices and keypoints, the turn and the size."""
        delta, w, l, tau = self.split(P)
        v, kp = self.body(delta) if posed is None else posed
        Rr = rotation_matrix(w)
        k = torch.exp(l)[:, None, None]

        def tf(x):
            local = self.s0[:, None, None] * ((x - self.pivot0[:, None]) @ self.R)
            return self.base[:, None] + tau[:, None] + k * (local @ Rr.transpose(1, 2))

        return tf(v), tf(kp), v, kp

    def residuals(self, P: torch.Tensor) -> dict[str, torch.Tensor]:
        """Each term's residuals ``(N, r)``, weighted."""
        s = self.s
        delta, w, l, tau = self.split(P)
        V, KP, _, _ = self.world(P)
        # Reprojection (pinhole).
        X = _canonical(KP)
        q = (X - self.C) @ self.R.T
        z = q[..., 2].clamp_min(0.1)
        fx, fy, cx, cy = self.K
        p = torch.stack([fx * q[..., 0] / z + cx, fy * q[..., 1] / z + cy], -1)
        rep = robust((p - self.uv) / self.sig[..., None], s.reprojection_robust) * self.valid[..., None]
        rep = rep.reshape(self.N, -1)
        if self.away:
            rep = torch.cat([rep, self._out_of_place(p)], 1)
        # Ground.
        y = V[..., 1]
        inf = torch.full_like(y, float("inf"))
        feet = torch.stack([torch.where(self.feet[:, 0], y, inf).min(-1).values,
                            torch.where(self.feet[:, 1], y, inf).min(-1).values], -1)
        # A foot without vertices (its points not apart from the other's)
        # stands in with the whole body's lowest point.
        feet = torch.where(self.has_foot, feet, y.min(-1).values[:, None])
        lower = feet.min(-1).values
        contact = robust((lower - self.c_target) / self.c_sigma, s.ground_robust)[:, None]
        planted = torch.where(self.planted, feet / s.planted_sigma_m, torch.zeros_like(feet))
        pen = (torch.relu(-y.min(-1).values - s.penetration_tolerance_m) / s.penetration_sigma_m)[:, None]
        support = KP[:, list(SUPPORT)][..., [0, 2]].mean(1)
        pos = redescending(torch.einsum("nij,nj->ni", self.g_white, support - self.g_target), self.position_scale)
        pos = pos * self.has_ground[:, None] * math.sqrt(s.position_weight)
        ground = torch.cat([contact, planted, pen, pos], 1)
        # Stature, upright, pose.
        stature = ((torch.exp(l) * self.s0 * self.rest - self.mu) / self.sd)[:, None]
        up = KP[:, _NECK] - KP[:, list(_HIPS)].mean(1)
        up = up / up.norm(dim=-1, keepdim=True).clamp_min(1e-9)
        upright = up[:, [0, 2]] / s.lean_sigma
        pose = torch.cat([delta / self.pose_sd, w / s.rotation_sigma_rad], 1)
        r = {"reprojection": rep, "ground": ground, "stature": stature, "upright": upright,
             "pose": pose}
        return {k: self.w[k] * v for k, v in r.items()}

    def _out_of_place(self, p: torch.Tensor) -> torch.Tensor:
        """``(N, landmarks)``: how far the parts without a 2D landmark are from where
        they may be hidden (``Hidden.away``), in spreads."""
        rows = []
        for i in range(self.N):
            if i not in self.away:
                rows.append(torch.zeros_like(p[i, :, 0]))
                continue
            away, (x0, y0), sigma = self.away[i]
            h, w = away.shape
            at = torch.stack([2 * (p[i, :, 0] - x0) / (w - 1) - 1, 2 * (p[i, :, 1] - y0) / (h - 1) - 1], -1)
            far = torch.nn.functional.grid_sample(away[None, None], at[None, None], align_corners=True,
                                                  padding_mode="border")[0, 0, 0]
            rows.append(robust(far / sigma, self.s.reprojection_robust) * ~self.valid[i])
        return torch.stack(rows)

    def energies(self, P: torch.Tensor) -> list[dict[str, float]]:
        with torch.no_grad():
            r = self.residuals(P)
        per = {k: (v.double() ** 2).sum(1).cpu().numpy() for k, v in r.items()}
        return [{k: float(per[k][i]) for k in TERMS} for i in range(self.N)]

    def fit(self, told: Callable[[int], None] = lambda n: None) -> tuple[torch.Tensor, int]:
        P = torch.zeros((self.N, self.size), device=self.dev, requires_grad=True)
        opt = torch.optim.LBFGS([P], lr=1.0, max_iter=self.s.max_iterations, history_size=20,
                                line_search_fn="strong_wolfe", tolerance_grad=1e-5, tolerance_change=1e-7)
        count = [0]

        def closure():
            opt.zero_grad()
            e = sum((v ** 2).sum() for v in self.residuals(P).values())
            e.backward()
            count[0] += 1
            told(count[0])
            return e

        opt.step(closure)
        return P.detach(), count[0]

    def spreads(self, P: torch.Tensor, told: Callable[[int], None] = lambda n: None
                ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Laplace one-sigma of the stature, of the pivot along its camera
        ray and of its horizontal position, per person: the inverse of
        ``J^T J`` from forward differences (one body evaluation per unknown)."""
        n = self.size
        steps = np.full(n, 1e-3)
        with torch.no_grad():
            r0 = torch.cat(list(self.residuals(P).values()), 1).double()
            J = torch.zeros((self.N, r0.shape[1], n), dtype=torch.float64, device=self.dev)
            for c in range(n):
                Q = P.clone()
                Q[:, c] += steps[c]
                J[:, :, c] = (torch.cat(list(self.residuals(Q).values()), 1).double() - r0) / steps[c]
                told(c + 1)
        J = J.cpu().numpy()
        H = np.einsum("nri,nrj->nij", J, J) + np.eye(n) * 1e-9
        cov = np.linalg.inv(H)
        F = self.F
        _, _, l, tau = self.split(P)
        stature = (torch.exp(l) * self.s0 * self.rest).cpu().numpy()
        stature_sigma = stature * np.sqrt(np.maximum(cov[:, F + 3, F + 3], 0.0))
        ct = cov[:, F + 4:F + 7, F + 4:F + 7]
        pivot = (self.base + tau).cpu().numpy()
        ray = pivot - self.camera.centre
        ray /= np.linalg.norm(ray, axis=1, keepdims=True)
        depth = np.sqrt(np.maximum(np.einsum("ni,nij,nj->n", ray, ct, ray), 0.0))
        horizontal = ct[:, [0, 2]][:, :, [0, 2]]
        position = np.sqrt(np.maximum(np.linalg.eigvalsh(horizontal).max(-1), 0.0))
        return stature_sigma, depth, position


def _is_oom(exc: BaseException) -> bool:
    return isinstance(exc, torch.OutOfMemoryError) or "out of memory" in str(exc).lower()


def fit(make_body, camera: Camera, targets: list[FitTarget], settings: HybridSettings = HybridSettings(),
        fallback_2d: list[np.ndarray] | None = None, progress: Callable[[int, int], None] | None = None) -> FitResult:
    """Fit every person (see the module docstring). ``make_body(rows)``
    gives the ``PosableBodies`` of those people (row indices of
    ``targets``); ``fallback_2d`` is each person's start projection,
    canonical ``(26, 2)`` frame pixels, used where they have no 2D
    landmarks. People are fitted ``batch_size`` at a time, fewer if the
    device runs out of memory. ``progress(done, total)`` is told after every
    evaluation, in thousandths of the people; what it raises stops the fit."""
    start = time.perf_counter()
    fallback_2d = fallback_2d or [np.full((len(LANDMARKS), 2), np.nan)] * len(targets)
    out: list[PersonFit | None] = [None] * len(targets)
    evaluations = 0
    size = max(1, settings.batch_size)
    i = 0
    while i < len(targets):
        rows = list(range(i, min(i + size, len(targets))))

        def told(share: float, before: int = i, people: int = len(rows)) -> None:
            if progress is not None:
                progress(round(1000 * (before + people * share)), 1000 * len(targets))

        try:
            fits, n = _fit_batch(make_body(rows), camera, [targets[r] for r in rows], settings,
                                 [fallback_2d[r] for r in rows], told)
        except Exception as exc:
            if not _is_oom(exc) or size == 1:
                raise
            size = max(1, size // 2)
            continue
        for r, f in zip(rows, fits):
            out[r] = f
        evaluations += n
        i += len(rows)
    return FitResult([f for f in out if f is not None], evaluations, time.perf_counter() - start)


#: The solver's share of a batch's progress; the spreads are the rest.
SOLVING = 0.7


def _fit_batch(body: PosableBodies, camera: Camera, targets: list[FitTarget], settings: HybridSettings,
               fallback_2d: list[np.ndarray], told: Callable[[float], None] = lambda share: None
               ) -> tuple[list[PersonFit], int]:
    b = _Batch(body, camera, targets, settings, fallback_2d)
    zero = torch.zeros((b.N, b.size), device=b.dev)
    e0 = b.energies(zero)
    # The solver usually stops before its last iteration, and may need several evaluations for one.
    P, n = b.fit(lambda k: told(SOLVING * min(1.0, k / settings.max_iterations)))
    e1 = b.energies(P)
    with torch.no_grad():
        V, KP, v, kp = b.world(P)
        V0, KP0, _, _ = b.world(zero, posed=(b.v0, b.k0))
        delta, w, l, tau = b.split(P)
        Rr = rotation_matrix(w)
    sigmas = b.spreads(P, lambda k: told(SOLVING + (1 - SOLVING) * k / b.size)) if settings.uncertainty else None
    if sigmas is not None:
        n += b.size
    Rcam = camera.rotation
    params = body.params(delta.cpu().numpy().astype(np.float64))
    out = []
    for i, t in enumerate(targets):
        k = float(torch.exp(l[i]))
        Rw = Rr[i].cpu().numpy().astype(np.float64)
        s0 = t.start.scale
        out.append(PersonFit(
            vertices=V[i].cpu().numpy().astype(np.float64), keypoints=KP[i].cpu().numpy().astype(np.float64),
            start_vertices=V0[i].cpu().numpy().astype(np.float64),
            start_keypoints=KP0[i].cpu().numpy().astype(np.float64),
            body_keypoints=kp[i].cpu().numpy().astype(np.float64),
            start_body_keypoints=b.k0[i].cpu().numpy().astype(np.float64),
            stature_m=k * s0 * t.start.rest_height_m, scale=k, rotation=Rw,
            move=tau[i].cpu().numpy().astype(np.float64), delta=delta[i].cpu().numpy().astype(np.float64),
            pivot=(b.base[i] + tau[i]).cpu().numpy().astype(np.float64),
            body_pivot=b.pivot0[i].cpu().numpy().astype(np.float64),
            world_scale=k * s0, world_rotation=Rw @ Rcam.T,
            energies=e1[i], start_energies=e0[i], params=params[i],
            stature_sigma_m=None if sigmas is None else float(sigmas[0][i]),
            depth_sigma_m=None if sigmas is None else float(sigmas[1][i]),
            position_sigma_m=None if sigmas is None else float(sigmas[2][i]),
            self_targets=b.self_targets[i]))
    return out, n

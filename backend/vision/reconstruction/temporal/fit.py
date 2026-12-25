"""Approach C over a sequence: SAM 3D Body's bodies of every frame fitted
together, with one size per person and motion that is physically smooth.

**Unknowns**, per person: one log size ``l`` (shared by all frames), and
per frame a change of the body's free pose parameters, a turn ``w`` and a
move ``tau``, as approach C's (``hybrid.fit``). Frame ``t``'s body goes to
the world as

    world_t = pivot_t + tau_t + (S exp(l) / rest) R(w_t) R_cam,t^T (body_t(pose) - body_pivot_t)

about its start pivot ``pivot_t`` (the frame's own contact placement), with
``S`` the start's shared height (the median of the frames' contact heights)
and ``rest`` the locked shape's rest-pose height: the shape parameters are
the sequence's mean (``smoothing.lock_shapes``), so ``exp(l) S`` is the
person's height in every frame.

**Energy.** Per frame, C's terms with C's settings (reprojection through
that frame's camera, ground with that frame's tracked ground evidence,
upright, pose against that frame's own estimate); the stature prior once
per person; and two terms over time:

- ``temporal``: the acceleration of every fitted landmark in the world
  (non-uniform second differences of consecutive frames, ``accel_sigma``
  m/s², pseudo-Huber beyond ``accel_robust`` spreads so a kick stays a
  kick);
- ``skate`` (off by default): a foot on the ground in two consecutive
  frames does not slide (its ankle, heel and toes' horizontal speed,
  ``skate_sigma`` m/s); on the ground by the start's own feet, or by the
  tracked ground positions' planted flags (``skate_source``).

No term ties the pose parameters themselves over time: the landmarks'
acceleration does, in the world, which is what is seen.

L-BFGS on whole people (all their frames) in batches of at most
``max_bodies`` bodies; no Laplace spreads.
"""

from __future__ import annotations

import math
import time
from collections.abc import Callable
from dataclasses import dataclass, field

import numpy as np
import torch

from backend.vision.calibration.hybrid_calibration.lens import undistort

from ..hybrid.fit import (
    _FOOT_POINTS,
    _HIPS,
    _NECK,
    FITTED,
    HybridSettings,
    _canonical,
    _is_oom,
    foot_masks,
    redescending,
    robust,
    rotation_matrix,
    stature_prior,
)
from ..hybrid.offsets import apply as apply_offsets
from ..mhr import SUPPORT
from .sequence import PersonSequence, first_differences, second_differences

TERMS: tuple[str, ...] = ("reprojection", "ground", "stature", "upright", "pose", "temporal", "skate")
_SELF_CONFIDENCE = 0.25


@dataclass(frozen=True)
class TemporalSettings:
    #: C's per-frame settings (weights, spreads, offsets).
    hybrid: HybridSettings = field(default_factory=lambda: HybridSettings(uncertainty=False))
    #: A landmark's acceleration spread (m/s²). Sprinting players' feet
    #: reach 100 m/s² and more within a stride; the trunk far less. On
    #: held-out landmarks (``evaluation temporal-bodies``), 100 was as
    #: close to the image as approach C frame by frame (closer than A on
    #: short gaps) with half its pose jitter; 30 smoothed more and lost
    #: some image agreement where landmarks stay hidden; 300 hardly smoothed.
    accel_sigma: float = 100.0
    accel_robust: float = 3.0
    #: A foot on the ground's horizontal speed spread (m/s), where the
    #: foot is on the ground in two consecutive frames: by the tracked
    #: ground positions' planted flags (``tracked``; unreliable on these
    #: incidents: both feet "planted" in 57% of frames while running), or
    #: by the start's own feet, the foot's lowest point within
    #: ``skate_contact_m`` of the pitch in both (``own``).
    skate_sigma: float = 0.3
    skate_source: str = "own"
    skate_contact_m: float = 0.03
    w_temporal: float = 1.0
    #: Off by default: not shown to help yet (``temporal-bodies``).
    w_skate: float = 0.0
    max_iterations: int = 150
    #: Bodies (person-frames) fitted at once; whole people only.
    max_bodies: int = 48


@dataclass(frozen=True)
class SequenceStart:
    """One person's estimates per frame and where they start."""

    sequence: PersonSequence
    #: Locked-shape estimates, one per frame (``sam3d.BodyEstimate``).
    estimates: list
    #: Per frame: the start pivot (world), the camera-frame pivot of the
    #: posed body (without translation), and the start's 2D projection
    #: (canonical frame pixels) used where a frame has no 2D landmarks.
    pivots: np.ndarray
    body_pivots: np.ndarray
    fallback_2d: np.ndarray
    #: The shared start height and the locked rest-pose height.
    stature_m: float
    rest_height_m: float


@dataclass
class SequenceFit:
    key: str
    #: ``(T, V, 3)`` and ``(T, 70, 3)`` world, fitted.
    vertices: np.ndarray
    keypoints: np.ndarray
    stature_m: float
    #: ``(T, F)`` pose changes; ``(T, 3)`` turns; ``(T, 3)`` moves.
    delta: np.ndarray
    turn: np.ndarray
    move: np.ndarray
    energies: dict[str, float]
    start_energies: dict[str, float]
    #: Per frame, the similarity from the posed body (camera axes, without
    #: translation) to the world: ``world = pivot + scale R_turn R_cam^T
    #: (body - body_pivot)``; and the posed body's MHR70 keypoints.
    pivots: np.ndarray | None = None
    body_pivots: np.ndarray | None = None
    world_scales: np.ndarray | None = None
    body_keypoints: np.ndarray | None = None
    #: Start world vertices and keypoints (the shared-size placement).
    start_vertices: np.ndarray | None = None
    start_keypoints: np.ndarray | None = None


@dataclass
class TemporalFitResult:
    people: list[SequenceFit]
    evaluations: int
    elapsed_s: float


class _Batch:
    """Whole people's frames as one batch of bodies (tensors on the body's device)."""

    def __init__(self, body, starts: list[SequenceStart], settings: TemporalSettings) -> None:
        self.body, self.starts, self.s = body, starts, settings
        hs = settings.hybrid
        dev = body.device
        self.dev = dev
        T = lambda a, dt=torch.float32: torch.as_tensor(np.asarray(a), dtype=dt, device=dev)
        frames = [(p, t) for p, st in enumerate(starts) for t in range(len(st.sequence.frames))]
        self.B, self.P, self.F = len(frames), len(starts), body.dofs
        self.person = T([p for p, _ in frames], torch.long)
        cams = [starts[p].sequence.frames[t].camera for p, t in frames]
        self.R = T(np.stack([c.rotation for c in cams]))
        self.C = T(np.stack([c.centre for c in cams]))
        K = np.stack([c.intrinsic_matrix for c in cams])
        self.fx, self.fy, self.cx, self.cy = T(K[:, 0, 0]), T(K[:, 1, 1]), T(K[:, 0, 2]), T(K[:, 1, 2])
        with torch.no_grad():
            v0, k0 = body(torch.zeros((self.B, self.F), device=dev))
        self.v0, self.k0 = v0, k0
        v0n, k0n = v0.cpu().numpy(), k0.cpu().numpy()
        self.pivot0 = k0[:, list(_HIPS)].mean(1)
        self.base = T(np.concatenate([st.pivots for st in starts]))
        rest = np.array([starts[p].rest_height_m for p, _ in frames])
        s0 = np.array([starts[p].stature_m for p, _ in frames]) / rest
        self.s0 = T(s0)
        self.S0 = T([st.stature_m for st in starts])
        mu_sd = np.array([stature_prior(st.sequence.class_name) for st in starts])
        self.mu, self.sd = T(mu_sd[:, 0]), T(mu_sd[:, 1])
        self.feet = torch.as_tensor(np.stack([foot_masks(v, k, hs.foot_radius_m) for v, k in zip(v0n, k0n)]),
                                    device=dev)
        self.has_foot = self.feet.any(-1)
        # 2D targets (pinhole pixels of each frame's camera).
        n_fit = len(FITTED)
        uv, sig, valid = np.zeros((self.B, n_fit, 2)), np.ones((self.B, n_fit)), np.zeros((self.B, n_fit), bool)
        offsets = None if hs.landmark_offsets is None else np.asarray(hs.landmark_offsets)
        has, target, white = np.zeros(self.B, bool), np.zeros((self.B, 2)), np.tile(np.eye(2), (self.B, 1, 1))
        c_target, c_sigma = np.zeros(self.B), np.full(self.B, hs.contact_sigma_m)
        planted = np.zeros((self.B, 2), bool)
        for b, (p, t) in enumerate(frames):
            fr = starts[p].sequence.frames[t]
            h = max(fr.box_height, 1.0)
            lm = None
            if fr.landmarks is not None:
                lm = apply_offsets(np.asarray(fr.landmarks, np.float64), offsets, h)[list(FITTED)]
            ok = (np.zeros(n_fit, bool) if lm is None else
                  np.isfinite(lm[:, 0]) & np.isfinite(lm[:, 2]) & (lm[:, 2] >= hs.min_confidence))
            if not ok.any():
                own = np.asarray(starts[p].fallback_2d[t], np.float64)[list(FITTED)]
                lm = np.column_stack([own, np.full(n_fit, _SELF_CONFIDENCE)])
                ok = np.isfinite(lm[:, 0])
            cam = fr.camera
            uv[b, ok] = undistort(lm[ok, :2], cam.lens_k, cam.width, cam.height)
            sig[b] = np.maximum(hs.pixel_sigma * h / np.sqrt(np.clip(np.nan_to_num(lm[:, 2]), 1e-3, 1.0)),
                                hs.min_pixel_sigma)
            valid[b] = ok
            g = fr.ground
            if g is None:
                continue
            if g.airborne_height_m is not None:
                c_target[b], c_sigma[b] = g.airborne_height_m, hs.airborne_sigma_m
            planted[b] = [bool(x) for x in g.planted]
            cov = np.asarray(g.covariance_m2, np.float64)
            if g.method == "clicked":
                cov = np.eye(2) * hs.clicked_sigma_m ** 2
            cov = cov + np.eye(2) * hs.ground_extra_m ** 2
            has[b], target[b] = True, g.pitch_m
            white[b] = np.linalg.inv(np.linalg.cholesky(cov))
        self.uv, self.sig, self.valid = T(uv), T(sig), torch.as_tensor(valid, device=dev)
        self.has_ground, self.g_target, self.g_white = torch.as_tensor(has, device=dev), T(target), T(white)
        self.c_target, self.c_sigma = T(c_target), T(c_sigma)
        self.planted = torch.as_tensor(planted, device=dev)
        # The start's feet on the ground (each foot's lowest point).
        with torch.no_grad():
            start_v = self.base[:, None] + self.s0[:, None, None] * ((v0 - self.pivot0[:, None]) @ self.R)
            y = start_v[..., 1]
            inf = torch.full_like(y, float("inf"))
            low = torch.stack([torch.where(self.feet[:, 0], y, inf).min(-1).values,
                               torch.where(self.feet[:, 1], y, inf).min(-1).values], -1).cpu().numpy()
        own = low <= settings.skate_contact_m
        # Over time: triples for accelerations, pairs for feet on the ground.
        tri, wts, pairs, pair_dt, pair_feet = [], [], [], [], []
        offset = 0
        for st in starts:
            times = st.sequence.times
            for i0, i1, i2, dt1, dt2 in second_differences(times):
                tri.append((offset + i0, offset + i1, offset + i2))
                wts.append((dt1, dt2))
            pl = (st.sequence.planted() if settings.skate_source == "tracked"
                  else own[offset:offset + len(times)])
            for i0, i1, dt in first_differences(times):
                both = pl[i0] & pl[i1]
                if both.any():
                    pairs.append((offset + i0, offset + i1))
                    pair_dt.append(dt)
                    pair_feet.append(both)
            offset += len(times)
        self.tri = T(np.array(tri, np.int64).reshape(-1, 3), torch.long)
        self.tri_dt = T(np.array(wts).reshape(-1, 2))
        self.tri_person = self.person[self.tri[:, 1]] if len(tri) else self.tri[:, 0]
        self.pairs = T(np.array(pairs, np.int64).reshape(-1, 2), torch.long)
        self.pair_dt = T(np.array(pair_dt).reshape(-1))
        self.pair_feet = torch.as_tensor(np.array(pair_feet, bool).reshape(-1, 2), device=dev)
        self.pair_person = self.person[self.pairs[:, 0]] if len(pairs) else self.pairs[:, 0]
        self.foot_idx = [list(_FOOT_POINTS[s]) for s in ("left", "right")]
        self.w = {term: math.sqrt(w) for term, w in (
            ("reprojection", hs.weights.reprojection), ("ground", hs.weights.ground),
            ("stature", hs.weights.stature), ("upright", hs.weights.upright), ("pose", hs.weights.pose),
            ("temporal", settings.w_temporal), ("skate", settings.w_skate))}

    @property
    def size(self) -> int:
        return self.B * (self.F + 6) + self.P

    def split(self, X: torch.Tensor):
        per = X[: self.B * (self.F + 6)].reshape(self.B, self.F + 6)
        l = X[self.B * (self.F + 6):]
        return per[:, :self.F], per[:, self.F:self.F + 3], per[:, self.F + 3:self.F + 6], l

    def world(self, X: torch.Tensor, posed=None):
        delta, w, tau, l = self.split(X)
        v, kp = self.body(delta) if posed is None else posed
        Rr = rotation_matrix(w)
        k = torch.exp(l)[self.person] * self.s0

        def tf(x):
            local = (x - self.pivot0[:, None]) @ self.R
            return self.base[:, None] + tau[:, None] + k[:, None, None] * (local @ Rr.transpose(1, 2))

        return tf(v), tf(kp), l

    def residuals(self, X: torch.Tensor) -> dict[str, torch.Tensor]:
        """Each term's weighted residuals, flattened."""
        hs, s = self.s.hybrid, self.s
        delta, w, _, _ = self.split(X)
        V, KP, l = self.world(X)
        Xc = _canonical(KP)
        q = torch.einsum("bij,bkj->bki", self.R, Xc - self.C[:, None])
        z = q[..., 2].clamp_min(0.1)
        p = torch.stack([self.fx[:, None] * q[..., 0] / z + self.cx[:, None],
                         self.fy[:, None] * q[..., 1] / z + self.cy[:, None]], -1)
        rep = robust((p - self.uv) / self.sig[..., None], hs.reprojection_robust) * self.valid[..., None]
        y = V[..., 1]
        inf = torch.full_like(y, float("inf"))
        feet = torch.stack([torch.where(self.feet[:, 0], y, inf).min(-1).values,
                            torch.where(self.feet[:, 1], y, inf).min(-1).values], -1)
        feet = torch.where(self.has_foot, feet, y.min(-1).values[:, None])
        lower = feet.min(-1).values
        contact = robust((lower - self.c_target) / self.c_sigma, hs.ground_robust)[:, None]
        planted = torch.where(self.planted, feet / hs.planted_sigma_m, torch.zeros_like(feet))
        pen = (torch.relu(-y.min(-1).values - hs.penetration_tolerance_m) / hs.penetration_sigma_m)[:, None]
        support = KP[:, list(SUPPORT)][..., [0, 2]].mean(1)
        pos = redescending(torch.einsum("nij,nj->ni", self.g_white, support - self.g_target), hs.position_scale)
        pos = pos * self.has_ground[:, None] * math.sqrt(hs.position_weight)
        ground = torch.cat([contact, planted, pen, pos], 1)
        stature = (self.S0 * torch.exp(l) - self.mu) / self.sd
        up = KP[:, _NECK] - KP[:, list(_HIPS)].mean(1)
        up = up / up.norm(dim=-1, keepdim=True).clamp_min(1e-9)
        upright = up[:, [0, 2]] / hs.lean_sigma
        pose = torch.cat([delta / hs.pose_sigma_rad, w / hs.rotation_sigma_rad], 1)
        if len(self.tri):
            x0, x1, x2 = Xc[self.tri[:, 0]], Xc[self.tri[:, 1]], Xc[self.tri[:, 2]]
            d1, d2 = self.tri_dt[:, 0, None, None], self.tri_dt[:, 1, None, None]
            acc = 2.0 * ((x2 - x1) / d2 - (x1 - x0) / d1) / (d1 + d2)
            temporal = robust(acc / s.accel_sigma, s.accel_robust)
        else:
            temporal = torch.zeros((0, Xc.shape[1], 3), device=self.dev)
        if len(self.pairs):
            pts = [KP[:, idx][..., [0, 2]].mean(1) for idx in self.foot_idx]
            speed = torch.stack([(f[self.pairs[:, 1]] - f[self.pairs[:, 0]]) for f in pts], 1) / self.pair_dt[:, None, None]
            skate = speed / s.skate_sigma * self.pair_feet[..., None]
        else:
            skate = torch.zeros((0, 2, 2), device=self.dev)
        return {"reprojection": self.w["reprojection"] * rep, "ground": self.w["ground"] * ground,
                "stature": self.w["stature"] * stature, "upright": self.w["upright"] * upright,
                "pose": self.w["pose"] * pose, "temporal": self.w["temporal"] * temporal,
                "skate": self.w["skate"] * skate}

    def energies(self, X: torch.Tensor) -> list[dict[str, float]]:
        """Per person, each term's energy."""
        with torch.no_grad():
            r = self.residuals(X)
        out = [{k: 0.0 for k in TERMS} for _ in range(self.P)]
        owner = {"reprojection": self.person, "ground": self.person, "upright": self.person, "pose": self.person,
                 "stature": torch.arange(self.P, device=self.dev), "temporal": self.tri_person,
                 "skate": self.pair_person}
        for k, v in r.items():
            e = (v.double() ** 2).reshape(len(v), -1).sum(1) if len(v) else torch.zeros(0, dtype=torch.float64, device=self.dev)
            per = torch.zeros(self.P, dtype=torch.float64, device=self.dev).index_add(0, owner[k], e)
            for p in range(self.P):
                out[p][k] = float(per[p])
        return out

    def fit(self, told: Callable[[int], None] = lambda n: None) -> tuple[torch.Tensor, int]:
        X = torch.zeros(self.size, device=self.dev, requires_grad=True)
        opt = torch.optim.LBFGS([X], lr=1.0, max_iter=self.s.max_iterations, history_size=20,
                                line_search_fn="strong_wolfe", tolerance_grad=1e-5, tolerance_change=1e-7)
        count = [0]

        def closure():
            opt.zero_grad()
            e = sum((v ** 2).sum() for v in self.residuals(X).values())
            e.backward()
            count[0] += 1
            told(count[0])
            return e

        opt.step(closure)
        return X.detach(), count[0]


def fit_sequences(make_body, starts: list[SequenceStart], settings: TemporalSettings = TemporalSettings(),
                  progress: Callable[[int, int], None] | None = None) -> TemporalFitResult:
    """Fit every person over their frames. ``make_body(estimates)`` gives
    the ``PosableBodies`` of those estimates (``SamBodyEstimator.posable``).
    ``progress`` as for ``hybrid.fit.fit``."""
    begin = time.perf_counter()
    out: list[SequenceFit] = []
    evaluations = 0
    limit = max(1, settings.max_bodies)
    i = 0
    while i < len(starts):
        group, n = [], 0
        while i + len(group) < len(starts):
            m = len(starts[i + len(group)].sequence.frames)
            if group and n + m > limit:
                break
            group.append(starts[i + len(group)])
            n += m

        def told(k: int, before: int = i, people: int = len(group)) -> None:
            if progress is not None:
                progress(round(1000 * (before + people * min(1.0, k / settings.max_iterations))), 1000 * len(starts))

        try:
            fits, e = _fit_group(make_body, group, settings, told)
        except Exception as exc:
            if not _is_oom(exc) or len(group) == 1:
                raise
            limit = max(1, n // 2)  # fewer people at once
            continue
        out += fits
        evaluations += e
        i += len(group)
    return TemporalFitResult(out, evaluations, time.perf_counter() - begin)


def _fit_group(make_body, starts: list[SequenceStart], settings: TemporalSettings,
               told: Callable[[int], None] = lambda n: None) -> tuple[list[SequenceFit], int]:
    body = make_body([e for st in starts for e in st.estimates])
    b = _Batch(body, starts, settings)
    zero = torch.zeros(b.size, device=b.dev)
    e0 = b.energies(zero)
    X, n = b.fit(told)
    e1 = b.energies(X)
    with torch.no_grad():
        delta, w, tau, l = b.split(X)
        posed = b.body(delta)
        V, KP, _ = b.world(X, posed=posed)
        V0, KP0, _ = b.world(torch.zeros_like(X), posed=(b.v0, b.k0))
        scales = torch.exp(l)[b.person] * b.s0
    np_ = lambda a: a.cpu().numpy().astype(np.float64)
    V, KP, V0, KP0, body_kp = np_(V), np_(KP), np_(V0), np_(KP0), np_(posed[1])
    pivots, body_pivots, scales = np_(b.base + tau), np_(b.pivot0), np_(scales)
    delta, w, tau = np_(delta), np_(w), np_(tau)
    S = (b.S0 * torch.exp(l)).cpu().numpy()
    out, offset = [], 0
    for p, st in enumerate(starts):
        T = len(st.sequence.frames)
        sl = slice(offset, offset + T)
        out.append(SequenceFit(key=st.sequence.key, vertices=V[sl], keypoints=KP[sl], stature_m=float(S[p]),
                               delta=delta[sl], turn=w[sl], move=tau[sl], energies=e1[p], start_energies=e0[p],
                               pivots=pivots[sl], body_pivots=body_pivots[sl], world_scales=scales[sl],
                               body_keypoints=body_kp[sl], start_vertices=V0[sl], start_keypoints=KP0[sl]))
        offset += T
    return out, n


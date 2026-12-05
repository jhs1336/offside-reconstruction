"""Fitting a person's window, looking for other solutions, and keeping
the uncertainty.

**Why one fit is not enough.** The constraints do not make depth
observable by themselves. A bone seen foreshortened fits the image with
its far end either nearer the camera or further from it; a broadcast
camera only turns and zooms, so the neighbouring frames see the player
from the same point and add no parallax. What decides between the two is
the priors (joint limits, the neutral pose), the ground (the feet's
depth is fixed where their rays meet the pitch), and the bone lengths
shared over the window (a bone seen side-on in one frame fixes its
length, and so its depth in the others, up to the same two-way choice).
Often that is enough; sometimes several solutions fit about as well.

**Hypotheses.** After the first fit, each of these is tried from the
best solution so far and fitted again:

- the 2D model's left and right swapped (all landmarks; the legs only),
  a common 2D error on a player seen from behind or with crossed legs;
- each elbow, wrist and knee moved to its other point on its ray (the
  other side of its bone's depth choice), and each foot and the head
  mirrored in depth about the ankle or the neck.

One replaces the first fit only when its energy is lower by more than
``switch_delta`` (greedily, in that order); every one within
``plausible_delta`` of the final best is kept as an alternative. On
synthetic poses, taking any lower energy chose wrong solutions about as
often as right ones (the energies of the depth choices differ by little),
while keeping them as alternatives doubled how often the truth was among
the solutions (``evaluation geometric synthetic``).

**Uncertainty**, per joint of the incident frame: the Laplace
covariance (the inverse of ``J^T J`` at the best fit), as a standard
deviation along the camera's ray (depth) and overall; and the
**ambiguity**, the farthest the joint is in any plausible alternative.
The first says how tightly the chosen solution is held; the second
whether another solution is nearly as good. The fit has no 3D truth to
be checked against; ``evaluation body synthetic`` measures both on known
3D poses.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field

import numpy as np
from scipy import sparse
from scipy.linalg import cho_factor, cho_solve
from scipy.sparse.linalg import splu

from backend.vision.pose.landmarks import INDEX

from .initial import anchor, initial_skeleton, lift, usable
from .problem import TERMS, GeometricSettings, PersonWindow, Problem
from .skeleton import GROUPS, LEG_PAIRS, PAIRS, J, body_frame

#: Problems up to this many unknowns are solved with dense matrices.
DENSE_LIMIT = 200
#: At most this many of the incident frame's alternatives are fitted again
#: over the window (the nearest in energy first).
MAX_RESCORED = 3
#: Iteration caps: hypotheses and neighbouring frames start near a solution.
HYPOTHESIS_ITERATIONS = 25
NEIGHBOUR_ITERATIONS = 30


@dataclass(frozen=True)
class Flip:
    label: str
    parent: str
    #: The joints moved: ``joint`` kind moves only ``joints[0]`` along its
    #: ray; ``rigid`` mirrors them all in depth about the parent.
    joints: tuple[str, ...]
    kind: str


def _side(side: str) -> list[Flip]:
    return [
        Flip(f"{side} elbow flipped in depth", f"{side}_shoulder", (f"{side}_elbow",), "joint"),
        Flip(f"{side} wrist flipped in depth", f"{side}_elbow", (f"{side}_wrist",), "joint"),
        Flip(f"{side} knee flipped in depth", f"{side}_hip", (f"{side}_knee",), "joint"),
        Flip(f"{side} foot mirrored in depth", f"{side}_ankle",
             (f"{side}_heel", f"{side}_big_toe", f"{side}_small_toe"), "rigid"),
    ]


FLIPS: tuple[Flip, ...] = (
    *_side("left"), *_side("right"),
    Flip("head mirrored in depth", "neck", ("nose", "left_eye", "right_eye", "left_ear", "right_ear", "head_top"),
         "rigid"),
)
SWAPS: tuple[tuple[str, tuple[tuple[int, int], ...]], ...] = (
    ("2D left and right swapped", PAIRS),
    ("2D legs swapped", LEG_PAIRS),
)


@dataclass(frozen=True)
class Solution:
    label: str
    #: Which 2D labels were swapped (``()``: as given).
    swap: tuple[tuple[int, int], ...]
    X: np.ndarray
    stature_m: float
    lengths_m: np.ndarray
    energy: float
    energies: dict[str, float]
    nfev: int


@dataclass(frozen=True)
class Alternative:
    label: str
    energy_delta: float
    #: The incident frame's joints ``(J, 3)``.
    joints: np.ndarray


@dataclass
class Fit:
    best: Solution
    #: Within ``plausible_delta`` of the best, nearest first.
    alternatives: list[Alternative]
    #: Per joint of the incident frame: Laplace covariance ``(J, 3, 3)``,
    #: and the same of its position relative to the pelvis.
    covariance: np.ndarray
    pose_covariance: np.ndarray
    stature_sigma_m: float
    #: Per joint of the incident frame: farthest distance in a plausible alternative (m).
    ambiguity_m: np.ndarray
    #: ``seen``, ``neighbours`` (in another frame of the window only) or ``prior``.
    evidence: list[str]
    #: The swap hypotheses' energies against the best (how surely the labels are as given).
    tried: list[tuple[str, float]] = field(default_factory=list)
    elapsed_s: float = 0.0
    nfev: int = 0


def minimise(problem: Problem, v0: np.ndarray, max_iter: int = 60, ftol: float = 1e-6) -> tuple[np.ndarray, int]:
    """Levenberg-Marquardt on ``problem`` from ``v0`` (Marquardt's scaling:
    the damping is proportional to the normal matrix's diagonal). Returns
    the unknowns and the number of residual evaluations."""
    v = np.asarray(v0, np.float64).copy()
    r = problem.residuals(v)
    cost = float(r @ r)
    lam, nfev = 1e-3, 1
    dense = len(v) <= DENSE_LIMIT
    for _ in range(max_iter):
        Jm = problem.jacobian(v)
        grad = Jm.T @ r
        H = Jm.T @ Jm
        H = H.toarray() if dense else H.tocsc()
        diag = (np.diag(H) if dense else H.diagonal()) + 1e-12
        while True:
            if dense:
                A = H + np.diag(lam * diag)
                try:
                    step = -cho_solve(cho_factor(A, check_finite=False), grad, check_finite=False)
                except np.linalg.LinAlgError:
                    step = -np.linalg.lstsq(A, grad, rcond=None)[0]
            else:
                step = -splu((H + sparse.diags(lam * diag)).tocsc()).solve(grad)
            v_new = v + step
            r_new = problem.residuals(v_new)
            nfev += 1
            c_new = float(r_new @ r_new)
            if np.isfinite(c_new) and c_new < cost:
                gain = cost - c_new
                v, r, cost = v_new, r_new, c_new
                lam = max(lam * 0.3, 1e-10)
                break
            lam *= 10.0
            if lam > 1e10:
                return v, nfev
        if gain < ftol * max(cost, 1.0):
            break
    return v, nfev


def _run(problem: Problem, v0: np.ndarray, label: str, max_iter: int) -> tuple[np.ndarray, Solution]:
    v, nfev = minimise(problem, v0, max_iter)
    X, g = problem.unpack(v)
    energies = problem.energies(v)
    return v, Solution(label=label, swap=problem.swap, X=X.reshape(problem.layout.frames, J, 3).copy(),
                       stature_m=problem.stature(g), lengths_m=problem.lengths(g),
                       energy=float(sum(energies.values())), energies=energies, nfev=nfev)


def _restart(problem: Problem, X: np.ndarray, v_globals: np.ndarray) -> np.ndarray:
    """The unknowns that put ``problem`` at joints ``X`` with given globals."""
    v = np.zeros(problem.layout.size)
    n = problem.layout.joints * 3
    v[:n] = (X - problem.X0).ravel()
    v[n:] = v_globals
    return v


def flip(person: PersonWindow, X: np.ndarray, f: Flip) -> np.ndarray:
    """``X`` (T, J, 3) with one flip applied in every frame."""
    out = X.copy()
    p = INDEX[f.parent]
    moved = [INDEX[n] for n in f.joints]
    for t, frame in enumerate(person.frames):
        C = frame.camera.centre
        if f.kind == "joint":
            j = moved[0]
            ray = out[t, j] - C
            s = float(np.linalg.norm(ray))
            ray /= max(s, 1e-9)
            b = float(ray @ (out[t, p] - C))
            out[t, j] = C + (2 * b - s) * ray
        else:
            ray = out[t, p] - C
            ray /= max(float(np.linalg.norm(ray)), 1e-9)
            d = out[t, moved] - out[t, p]
            out[t, moved] = out[t, moved] - 2 * (d @ ray)[:, None] * ray
    return out


def _swap_joints(X: np.ndarray, pairs) -> np.ndarray:
    out = X.copy()
    for a, b in pairs:
        out[:, [a, b]] = out[:, [b, a]]
    return out


def _covariance(problem: Problem, v: np.ndarray, centre: int) -> tuple[np.ndarray, np.ndarray, float]:
    """Laplace covariance of the incident frame's joints, the same relative
    to the pelvis, and the stature's spread."""
    Jm = problem.jacobian(v)
    H = (Jm.T @ Jm).tocsc()
    n = H.shape[0]
    H = H + sparse.identity(n, format="csc") * 1e-9 * max(float(H.diagonal().max()), 1.0)
    cols = np.concatenate([np.arange(centre * J * 3, (centre + 1) * J * 3), [problem.layout.stature_index]])
    rhs = np.zeros((n, len(cols)))
    rhs[cols, np.arange(len(cols))] = 1.0
    try:
        sol = splu(H).solve(rhs)
    except RuntimeError:
        return np.full((J, 3, 3), np.nan), np.full((J, 3, 3), np.nan), float("nan")
    block = sol[cols]
    cov = np.stack([block[3 * j:3 * j + 3, 3 * j:3 * j + 3] for j in range(J)])
    # Relative to the pelvis: Cov(Xj - Xp) = Cjj + Cpp - Cjp - Cpj.
    p = INDEX["pelvis"]
    cross = np.stack([block[3 * j:3 * j + 3, 3 * p:3 * p + 3] for j in range(J)])
    rel = cov + cov[p][None] - cross - cross.transpose(0, 2, 1)
    var_h = float(block[-1, -1])
    H_m = problem.stature(problem.unpack(v)[1])
    return cov, rel, float(H_m * np.sqrt(max(var_h, 0.0)))


def _single(person: PersonWindow, t: int) -> PersonWindow:
    return PersonWindow(person.key, person.class_name, (person.frames[t],), 0)


def _search(person: PersonWindow, problem: Problem, v: np.ndarray, best: Solution,
            settings: GeometricSettings) -> tuple[Problem, np.ndarray, Solution, list[Solution], list[tuple[str, float]], int]:
    """The hypotheses (see the module docstring) from ``best``: greedy, so
    a better one becomes the start of the next."""
    n = problem.layout.joints * 3
    found: list[Solution] = []
    tried: list[tuple[str, float]] = []
    nfev = 0
    for label, pairs in SWAPS:
        Xs = _swap_joints(best.X, pairs)
        p = Problem(person, Xs, settings, swap=pairs)
        v_try, sol = _run(p, _restart(p, Xs, v[n:]), label, HYPOTHESIS_ITERATIONS)
        nfev += sol.nfev
        tried.append((label, sol.energy - best.energy))
        if sol.energy < best.energy - settings.switch_delta:
            found.append(best)
            problem, v, best = p, v_try, sol
        else:
            found.append(sol)
    for f in FLIPS:
        Xf = flip(person, best.X, f)
        v_try, sol = _run(problem, _restart(problem, Xf, v[n:]), f.label, HYPOTHESIS_ITERATIONS)
        nfev += sol.nfev
        if sol.energy < best.energy - settings.switch_delta:
            found.append(best)
            v, best = v_try, sol
        else:
            found.append(sol)
    return problem, v, best, found, tried, nfev


def _yaw_of(X: np.ndarray) -> float:
    fwd = body_frame(X)[:, 2]
    return float(np.arctan2(fwd[0], fwd[2]))


def fit(person: PersonWindow, settings: GeometricSettings = GeometricSettings()) -> Fit:
    """Fit a person's window (see the module docstring):

    1. the incident frame alone, from the first skeleton, then its
       hypotheses;
    2. each other frame alone, outwards from the incident frame, started
       from its neighbour's fitted skeleton (so a limb swinging through
       the depth of its joint is followed, not flipped) with the same 2D
       labels;
    3. the whole window together, with the temporal term and the bone
       lengths shared;
    4. each plausible alternative of step 1 put in place of the incident
       frame and the window fitted again briefly: its energy against the
       best decides whether it stays plausible.
    """
    start = time.perf_counter()
    T, c = len(person.frames), person.centre
    centre = _single(person, c)
    X_init, _ = initial_skeleton(centre, settings)
    problem = Problem(centre, X_init, settings)
    v, best = _run(problem, np.zeros(problem.layout.size), "first fit", settings.max_nfev)
    nfev = best.nfev
    found: list[Solution] = []
    tried: list[tuple[str, float]] = []
    if settings.hypotheses:
        problem, v, best, found, tried, n = _search(centre, problem, v, best, settings)
        nfev += n
    plausible = [s for s in found if s.energy - best.energy <= settings.plausible_delta
                 and not np.allclose(s.X[0], best.X[0], atol=0.02)]
    if T > 1:
        swap = best.swap
        fitted: dict[int, np.ndarray] = {c: best.X[0]}
        order = [t for k in range(1, T) for t in (c - k, c + k) if 0 <= t < T]
        for t in order:
            near = t + 1 if t < c else t - 1
            frame = person.frames[t]
            ref = fitted[near]
            X0 = lift(frame, anchor(frame, settings), _yaw_of(ref), best.stature_m, settings, reference=ref)
            one = Problem(_single(person, t), X0[None], settings, swap=swap)
            _, sol = _run(one, np.zeros(one.layout.size), f"frame {frame.frame_index}", NEIGHBOUR_ITERATIONS)
            nfev += sol.nfev
            fitted[t] = sol.X[0]
        X_window = np.stack([fitted[t] for t in range(T)])
        problem = Problem(person, X_window, settings, swap=swap)
        v, best = _run(problem, np.zeros(problem.layout.size), best.label, settings.max_nfev)
        nfev += best.nfev
        rescored: list[Solution] = []
        n = problem.layout.joints * 3
        for alt in sorted(plausible, key=lambda a: a.energy)[:MAX_RESCORED]:
            Xa = best.X.copy()
            Xa[c] = alt.X[0]
            p = problem if alt.swap == swap else Problem(person, Xa, settings, swap=alt.swap)
            _, sol = _run(p, _restart(p, Xa, v[n:]), alt.label, HYPOTHESIS_ITERATIONS)
            nfev += sol.nfev
            rescored.append(sol)
        found = rescored
        better = [s for s in found if s.energy < best.energy - settings.switch_delta]
        if better:
            # An alternative fits the whole window better: it becomes the best.
            new = min(better, key=lambda s: s.energy)
            found = [s for s in found if s is not new] + [best]
            problem = Problem(person, new.X, settings, swap=new.swap)
            v, best = np.zeros(problem.layout.size), new
            v[problem.layout.joints * 3:] = _globals_of(problem, new)
    alternatives = sorted(
        (Alternative(s.label, s.energy - best.energy, s.X[c]) for s in found
         if s.energy - best.energy <= settings.plausible_delta and not np.allclose(s.X[c], best.X[c], atol=0.02)),
        key=lambda a: a.energy_delta)
    ambiguity = np.zeros(J)
    for a in alternatives:
        ambiguity = np.maximum(ambiguity, np.linalg.norm(a.joints - best.X[c], axis=1))
    cov, rel, stature_sigma = _covariance(problem, v, c)
    seen_any = np.zeros(J, bool)
    seen_here = usable(person.frames[c], settings.min_confidence)
    for f in person.frames:
        seen_any |= usable(f, settings.min_confidence)
    evidence = ["seen" if seen_here[j] else "neighbours" if seen_any[j] else "prior" for j in range(J)]
    return Fit(best=best, alternatives=alternatives, covariance=cov, pose_covariance=rel,
               stature_sigma_m=stature_sigma,
               ambiguity_m=ambiguity, evidence=evidence, tried=tried, elapsed_s=time.perf_counter() - start,
               nfev=nfev)


def _globals_of(problem: Problem, sol: Solution) -> np.ndarray:
    """The global unknowns (log stature offset, group factors) of a solution."""
    mu = problem.stature_prior[0]
    from .skeleton import GROUPS as _G
    from .problem import _GROUP_RATIO

    g = np.zeros(1 + len(_G))
    g[0] = np.log(sol.stature_m / mu)
    for i, k in enumerate(_G):
        g[1 + i] = np.log(sol.lengths_m[i] / (sol.stature_m * _GROUP_RATIO[k]))
    return g


def depth_sigma(cov: np.ndarray, rays: np.ndarray) -> np.ndarray:
    """Each joint's spread along its camera ray: ``sqrt(r^T C r)``."""
    return np.sqrt(np.maximum(np.einsum("ji,jik,jk->j", rays, cov, rays), 0.0))


__all__ = ["FLIPS", "Fit", "Solution", "Alternative", "fit", "flip", "depth_sigma", "TERMS", "GROUPS"]

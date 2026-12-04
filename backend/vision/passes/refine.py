"""Stage 2 of pass detection: the contact frame of one candidate.

Stage 1 (``touches.find_touches``) finds the candidates in a whole stretch
of video: breaks in the ball's path, the players' feet and heads near
them, and the ball-action spotter's peaks, scored by the touch model.
Its frame is one estimate, from the ball's path alone. Stage 2 looks at
each candidate again, in a window of frames around it (``radius`` either
side), and gives every frame of the window a probability of being the
contact frame:

1. **The ball, frame by frame.** The ball detector already ran on every
   frame of the video, but the tracker keeps only the candidates it
   associates, and around a kick the ball is often weak: blurred, at the
   feet or half hidden by them. Here the two paths stage 1 fitted
   (before and after the contact) predict where the ball was in each
   frame near it, and a weak candidate (down to ``weak_min_score``)
   close to that prediction is taken as the ball. A ball at rest before a
   kick (an onset) is found this way too: its path before is the contact
   point itself.
2. **Where the path breaks, as a distribution.** On one fixed set of
   detections around the candidate (``break_points`` each side), the
   broken straight path is fitted at every moment ``tau`` on a grid of a
   tenth of a frame. How well each fits is a likelihood (the squared
   error in units of the detection noise), so the moment of the break has
   a probability for every frame (``tau`` in ``[f - 0.5, f + 0.5)`` is
   frame ``f``, the trajectory's own rounding). With too few detections
   on one side it is unknown, and says nothing.
3. **The toucher's foot, frame by frame.** The person whose foot, head or
   body comes nearest the ball in the window is the likely toucher; they
   are followed through the window (by box overlap, frame to frame) and
   their nearest part's distance from the ball is measured in every frame
   (body heights; the ball's predicted position where it was not seen).
4. **The spotter** (when it ran): its "any action" score in the frame and
   the next (it peaks a frame late, measured on the first labels).

A **frame model** (``FrameModel``: a softmax over the window's frames,
weights fitted on the labelled clips with ``evaluation pass-detection
--refine --fit-frames``, else hand-set) turns these into each frame's
probability. The most likely frame is the touch's contact frame, and the
frames that together hold ``coverage`` of the probability (at most
``max_candidates``) are listed for the user to step through and confirm.

The contact frame follows the labels' convention (``passes.labels``): the
middle of the frames with the foot or head on the ball. A contact
usually shows in about three frames (the foot arriving, the main
contact, the ball leaving), and the main one, the middle, is wanted; of
two, the earlier; a contact seen in one frame is that frame.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field, replace
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from .interaction import InteractionSettings, PersonPose, _height, _match, _nearest_part, part_distances
from .spotter import SpotterScores
from .trajectory import BallObservations, TrajectoryEvent, TrajectorySettings, _apply, _fit_on, _window, shot_frames, to_reference

FRAME_MODEL_PATH = Path(__file__).with_name("frame_model.json")
FRAME_FEATURES = ("break_log", "gap", "nearest", "ball_here", "spot", "spot_next", "offset")

BallSource = str  # "detected" | "weak" | "path"


@dataclass(frozen=True)
class RefineSettings:
    #: Frames either side of stage 1's frame that may be the contact.
    radius: int = 4
    #: Weak candidates: searched within ``weak_frames`` of the contact, at
    #: least this score, within ``weak_gate_sizes`` ball sizes (at least
    #: ``weak_gate_min_px``, plus ``weak_gate_growth_px`` per frame from the
    #: contact) of the path's prediction.
    use_weak: bool = True
    weak_min_score: float = 0.1
    weak_frames: int = 8
    weak_gate_sizes: float = 2.5
    weak_gate_min_px: float = 12.0
    weak_gate_growth_px: float = 1.5
    #: Detections each side of the candidate the break's distribution is
    #: computed on, and its grid step (frames).
    break_points: int = 4
    break_step: float = 0.1
    #: A frame's distance above the window's nearest is capped at this
    #: (body heights); unknown distances take the cap.
    gap_cap: float = 0.5
    #: Frames listed: until this share of the probability, at most this many.
    coverage: float = 0.9
    max_candidates: int = 4

    def as_dict(self) -> dict:
        return asdict(self)


@dataclass
class FrameEvidence:
    """One frame of a candidate's window."""

    frame: int
    #: The ball's centre (this frame's pixels) and how it was obtained:
    #: ``detected`` (the tracker's), ``weak`` (a weak candidate on the
    #: path) or ``path`` (the fitted path's prediction; not seen).
    ball: tuple[float, float] | None = None
    ball_source: BallSource | None = None
    #: The toucher in this frame (``None``: not followed this far), their
    #: part nearest the ball and its nearest keypoint, and the distance
    #: (body heights; ``inf`` unknown).
    box: tuple[float, float, float, float] | None = None
    part: str | None = None
    part_point: tuple[float, float] | None = None
    distance: float = float("inf")
    #: The probability that the path breaks in this frame (NaN: unknown).
    break_mass: float = float("nan")
    spotter: float | None = None
    features: dict[str, float] = field(default_factory=dict)
    probability: float = 0.0


@dataclass
class Refinement:
    #: The window's frames, in order.
    frames: list[FrameEvidence]
    #: The most likely contact frame, and the frames to step through
    #: (most likely first).
    best: int
    candidates: list[int]
    #: The most likely moment of the break (frames, continuous), when known.
    contact_time: float | None
    #: Weak candidates taken as the ball.
    weak: int
    model: dict = field(default_factory=dict)

    def probability(self, frame: int) -> float:
        return next((f.probability for f in self.frames if f.frame == frame), 0.0)


# --- the frame model ----------------------------------------------------


@dataclass
class FrameModel:
    """A softmax over a window's frames: ``p_f ∝ exp(w · x_f)``."""

    features: tuple[str, ...]
    weights: np.ndarray
    provenance: dict = field(default_factory=dict)

    def probabilities(self, x: np.ndarray) -> np.ndarray:
        z = np.atleast_2d(x) @ self.weights
        z = z - z.max()
        e = np.exp(z)
        return e / e.sum()

    def to_json(self) -> dict:
        return {"features": list(self.features), "weights": self.weights.tolist(), "provenance": self.provenance}

    @classmethod
    def from_json(cls, data: dict) -> FrameModel:
        return cls(tuple(data["features"]), np.array(data["weights"], float), dict(data.get("provenance") or {}))


HAND_WEIGHTS = {"break_log": 1.0, "gap": -8.0, "nearest": 0.5, "ball_here": 0.0, "spot": 0.5, "spot_next": 1.0,
                "offset": -0.3}


def hand_frame_model() -> FrameModel:
    """Unmeasured weights: the ball's break, the foot nearest the ball, the
    spotter a frame later, and stage 1's frame, each counted."""
    return FrameModel(FRAME_FEATURES, np.array([HAND_WEIGHTS[n] for n in FRAME_FEATURES]),
                      {"source": "hand-set, not measured"})


_LOADED: dict[str, FrameModel] = {}


def default_frame_model(path: Path = FRAME_MODEL_PATH) -> FrameModel:
    """The fitted frame model in ``frame_model.json``, else the hand-set one."""
    key = str(path)
    if key not in _LOADED:
        model = None
        if path.is_file():
            data = json.loads(path.read_text(encoding="utf-8"))
            if data.get("frame"):
                model = FrameModel.from_json(data["frame"])
        _LOADED[key] = model or hand_frame_model()
    return _LOADED[key]


def fit_frame_model(groups: list[tuple[np.ndarray, int]], names: tuple[str, ...] = FRAME_FEATURES,
                    l2: float = 1.0, provenance: dict | None = None, iterations: int = 100) -> FrameModel:
    """Conditional logit by Newton's method with an L2 penalty: each group
    is one candidate's window (``(frames, features)``) and the index of
    its labelled frame."""
    k = len(names)
    w = np.zeros(k)
    for _ in range(iterations):
        gradient = l2 * w
        hessian = l2 * np.eye(k)
        for x, y in groups:
            z = x @ w
            p = np.exp(z - z.max())
            p /= p.sum()
            gradient += x.T @ p - x[y]
            mean = x.T @ p
            hessian += (x * p[:, None]).T @ x - np.outer(mean, mean)
        step = np.linalg.solve(hessian + np.eye(k) * 1e-9, gradient)
        w -= step
        if np.abs(step).max() < 1e-8:
            break
    return FrameModel(names, w, {**(provenance or {}), "fitted_at": datetime.now(timezone.utc).isoformat(),
                                 "windows": len(groups), "l2": l2})


# --- the ball in the window --------------------------------------------


@dataclass
class _Shot:
    """The candidate's shot: its frames' positions in the shot's reference
    pixels and back."""

    reference: np.ndarray  # (n, 3, 3) frame k -> reference
    shots: np.ndarray

    def to_ref(self, k: int, p) -> np.ndarray:
        return _apply(self.reference[k], np.asarray(p, float))

    def to_frame(self, k: int, p) -> np.ndarray:
        return _apply(np.linalg.inv(self.reference[k]), np.asarray(p, float))


def _ball_size(observations: BallObservations, centre: int, span: int = 20) -> float:
    lo, hi = max(centre - span, 0), min(centre + span + 1, len(observations))
    sizes = observations.sizes[lo:hi]
    sizes = sizes[np.isfinite(sizes)]
    return float(np.median(sizes)) if len(sizes) else 10.0


def weak_detections(event: TrajectoryEvent, observations: BallObservations, candidates, shot: _Shot,
                    s: RefineSettings) -> dict[int, tuple[float, float, float]]:
    """Weak candidates near the event's two paths, in frames with no
    detection: frame -> ``(x, y, size)`` in that frame's pixels."""
    n = len(observations)
    point = shot.to_ref(event.frame, event.point)
    m = shot.reference[event.frame][:2, :2]
    v_in = m @ np.asarray(event.velocity_in, float)
    v_out = m @ np.asarray(event.velocity_out, float)
    size = _ball_size(observations, event.frame)
    out = {}
    centre = int(np.floor(event.time + 0.5))
    for f in range(max(centre - s.weak_frames, 0), min(centre + s.weak_frames + 1, n)):
        if shot.shots[f] != shot.shots[event.frame] or np.isfinite(observations.positions[f, 0]):
            continue
        c = np.asarray(candidates[f], float).reshape(-1, 5) if candidates is not None and f < len(candidates) else None
        if c is None or not len(c):
            continue
        c = c[c[:, 4] >= s.weak_min_score]
        if not len(c):
            continue
        dt = f - event.time
        predicted = point + (v_in if dt < 0 else v_out) * dt
        gate = max(s.weak_gate_sizes * size, s.weak_gate_min_px) + s.weak_gate_growth_px * abs(dt)
        refs = np.array([shot.to_ref(f, row[:2]) for row in c])
        d = np.hypot(*(refs - predicted).T)
        i = int(np.argmin(d))
        if d[i] <= gate:
            out[f] = (float(c[i, 0]), float(c[i, 1]), float((c[i, 2] + c[i, 3]) / 2))
    return out


@dataclass
class _Break:
    masses: dict[int, float]
    tau: float
    coef: np.ndarray  # straight broken path at tau, reference pixels


def break_distribution(points: dict[int, tuple[float, float]], sizes: dict[int, float], shot: _Shot, centre: int,
                       s: RefineSettings, trajectory: TrajectorySettings, fps: float) -> _Break | None:
    """The probability that the path breaks in each frame near ``centre``,
    from straight broken paths fitted on one fixed set of detections."""
    frames = sorted(f for f in points if shot.shots[f] == shot.shots[centre])
    if len(frames) < 4:
        return None
    times = np.array(frames, float)
    refs = np.array([shot.to_ref(f, points[f]) for f in frames])
    size_arr = np.array([sizes.get(f, np.nan) for f in frames], float)
    local = replace(trajectory, max_points=s.break_points, min_points=2, quadratic=False)
    idx = _window(times, float(centre), local, extra=s.radius + 1)
    if idx is None:
        return None
    grid = np.arange(centre - s.radius - 0.5, centre + s.radius + 0.5 - 1e-9, s.break_step) + s.break_step / 2
    objectives, coefs = [], []
    for tau in grid:
        sides = times[idx] <= tau
        if sides.sum() < 2 or (~sides).sum() < 2:
            objectives.append(np.nan)
            coefs.append(None)
            continue
        fit = _fit_on(idx, float(tau), times, refs, size_arr, local, fps)
        objectives.append(fit.objective)
        coefs.append(fit.coef)
    objectives = np.array(objectives)
    ok = np.isfinite(objectives)
    if not ok.any():
        return None
    log_l = np.where(ok, -(objectives - np.nanmin(objectives)) / (2 * trajectory.noise_px ** 2), -np.inf)
    weights = np.exp(log_l)
    weights /= weights.sum()
    masses: dict[int, float] = {}
    for tau, w in zip(grid, weights):
        f = int(np.floor(tau + 0.5))
        masses[f] = masses.get(f, 0.0) + float(w)
    best = int(np.nanargmin(np.where(ok, objectives, np.inf)))
    return _Break(masses, float(grid[best]), coefs[best])


def _path_point(brk: _Break, f: int, shot: _Shot) -> np.ndarray:
    dt = f - brk.tau
    c = brk.coef
    ref = c[0] + c[1] * min(dt, 0.0) + c[2] * max(dt, 0.0)
    return shot.to_frame(f, ref)


# --- the toucher --------------------------------------------------------


def _nearest(person: PersonPose, ball: np.ndarray, s: InteractionSettings) -> tuple[str, float, tuple | None]:
    """The person's part nearest the ball, its distance (body heights) and
    that part's nearest keypoint (``None`` for the body)."""
    from .interaction import PART_POINTS

    h = _height(person.box)
    part, d_px = _nearest_part(part_distances(person, ball, s), h, s)
    point = None
    if part != "body" and person.pose is not None:
        pts = person.pose[list(PART_POINTS[part])]
        ok = pts[:, 2] >= s.min_confidence
        if ok.any():
            q = pts[ok]
            i = int(np.argmin(np.hypot(q[:, 0] - ball[0], q[:, 1] - ball[1])))
            point = (round(float(q[i, 0]), 1), round(float(q[i, 1]), 1))
    return part, d_px / h, point


def follow_toucher(balls: dict[int, np.ndarray], people: dict[int, list[PersonPose]],
                   s: InteractionSettings) -> dict[int, PersonPose]:
    """The person nearest the ball anywhere in the window, followed through
    its frames by box overlap: frame -> that person."""
    seed, seed_d = None, np.inf
    for f, ball in balls.items():
        for person in people.get(f, []):
            _, d, _ = _nearest(person, ball, s)
            if d < seed_d:
                seed, seed_d = (f, person), d
    if seed is None or seed_d > s.max_distance:
        return {}
    out = {seed[0]: seed[1]}
    frames = sorted(balls)
    for direction in (1, -1):
        f, person = seed
        while True:
            f += direction
            if f < frames[0] or f > frames[-1]:
                break
            nxt = _match(people.get(f, []), person)
            if nxt is None:
                break
            out[f] = person = nxt
    return out


# --- the refinement -----------------------------------------------------


def refine(centre: int, event: TrajectoryEvent | None, observations: BallObservations,
           people: dict[int, list[PersonPose]] | None, candidates=None, spotter: SpotterScores | None = None,
           settings: RefineSettings | None = None, model: FrameModel | None = None,
           trajectory: TrajectorySettings | None = None,
           interaction: InteractionSettings | None = None) -> Refinement | None:
    """Every frame of the window around stage 1's frame ``centre`` (an
    index into ``observations``), with its probability of being the
    contact frame. ``event``: stage 1's break (``None`` for a spotter
    touch); ``people``: frame -> people with keypoints (``None``: not
    looked at); ``candidates``: every ball candidate per frame, ``(N, 5)``
    (``None``: no weak detections); ``spotter`` indexed like
    ``observations``."""
    s = settings or RefineSettings()
    model = model or default_frame_model()
    trajectory = trajectory or TrajectorySettings()
    interaction = interaction or InteractionSettings()
    n = len(observations)
    if not 0 <= centre < n:
        return None
    shot = _Shot(to_reference(observations), shot_frames(observations))
    window = [f for f in range(max(centre - s.radius, 0), min(centre + s.radius + 1, n))
              if shot.shots[f] == shot.shots[centre]]

    # 1. The ball, with weak candidates on the paths.
    points = {f: (float(observations.positions[f, 0]), float(observations.positions[f, 1]))
              for f in range(n) if np.isfinite(observations.positions[f, 0])}
    sizes = {f: float(observations.sizes[f]) for f in points if np.isfinite(observations.sizes[f])}
    weak = (weak_detections(event, observations, candidates, shot, s)
            if s.use_weak and event is not None and candidates is not None else {})
    for f, (x, y, size) in weak.items():
        points[f] = (x, y)
        sizes[f] = size

    # 2. The break's distribution.
    brk = break_distribution(points, sizes, shot, centre, s, trajectory, observations.fps)

    balls: dict[int, np.ndarray] = {}
    sources: dict[int, BallSource] = {}
    for f in window:
        if f in points:
            balls[f] = np.asarray(points[f], float)
            sources[f] = "weak" if f in weak else "detected"
        elif brk is not None:
            balls[f] = _path_point(brk, f, shot)
            sources[f] = "path"
        elif event is not None:
            dt = f - event.time
            v = np.asarray(event.velocity_in if dt < 0 else event.velocity_out, float)
            balls[f] = np.asarray(event.point, float) + v * dt
            sources[f] = "path"

    # 3. The toucher's nearest part, frame by frame.
    toucher = follow_toucher(balls, people, interaction) if people else {}
    rows: list[FrameEvidence] = []
    for f in window:
        row = FrameEvidence(frame=f)
        if f in balls:
            row.ball = (round(float(balls[f][0]), 1), round(float(balls[f][1]), 1))
            row.ball_source = sources[f]
        person = toucher.get(f)
        if person is not None and f in balls:
            part, d, point = _nearest(person, balls[f], interaction)
            row.box = tuple(round(float(v), 1) for v in person.box)
            row.part, row.distance, row.part_point = part, float(d), point
        if brk is not None:
            row.break_mass = brk.masses.get(f, 0.0)
        if spotter is not None and spotter.first_frame <= f <= spotter.last_frame:
            row.spotter = float(spotter.action()[f - spotter.first_frame])
        rows.append(row)

    # 4. Features and probabilities.
    action = spotter.action() if spotter is not None else None

    def spot(f: int) -> float:
        if action is None or not spotter.first_frame <= f <= spotter.last_frame:
            return 0.0
        return float(action[f - spotter.first_frame])

    known = [r.distance for r in rows if np.isfinite(r.distance)]
    nearest = min(known) if known else None
    for r in rows:
        r.features = {
            "break_log": float(np.log(max(r.break_mass, 1e-3))) if np.isfinite(r.break_mass) else 0.0,
            "gap": min(r.distance - nearest, s.gap_cap) if nearest is not None and np.isfinite(r.distance) else s.gap_cap,
            "nearest": float(nearest is not None and r.distance == nearest),
            "ball_here": float(r.ball_source in ("detected", "weak")),
            "spot": spot(r.frame),
            "spot_next": spot(r.frame + 1),
            "offset": float(abs(r.frame - centre)),
        }
    x = np.array([[r.features[name] for name in model.features] for r in rows])
    probabilities = model.probabilities(x)
    for r, p in zip(rows, probabilities):
        r.probability = round(float(p), 4)
    order = sorted(rows, key=lambda r: -r.probability)
    listed, total = [], 0.0
    for r in order:
        listed.append(r.frame)
        total += r.probability
        if total >= s.coverage or len(listed) >= s.max_candidates:
            break
    return Refinement(frames=rows, best=order[0].frame, candidates=listed,
                      contact_time=round(brk.tau, 2) if brk is not None else None, weak=len(weak),
                      model=model.provenance)


def feature_matrix(refinement: Refinement, names: tuple[str, ...] = FRAME_FEATURES) -> np.ndarray:
    return np.array([[r.features[n] for n in names] for r in refinement.frames])

"""Where the ball's path breaks: candidate contacts from its trajectory.

A touch changes the ball's velocity at once while its position stays
continuous: before the touch the ball moves (or rests) one way, after it
another, and the two paths meet at the contact point. So around each
moment ``tau`` the **detected** ball positions (never the tracker's
interpolated or predicted ones, and not its smoothed positions, which
blur the break) are fitted two ways, in the pixels of one frame with the
camera's motion taken out:

- **one path** through all of them: position quadratic in time (a lofted
  ball curves in the picture, and a rolling ball slows down);
- **a broken path**: quadratic before ``tau`` and after it, meeting at
  ``tau`` (continuous position, a jump in velocity).

A free quadratic would fit almost any break as a curve (a V is nearly a
parabola), so the curvature has a prior: about what gravity gives a ball
in flight, in pixels through the ball's apparent size
(``curvature_g`` g, 9.8 m/s^2 at the ball's distance), and every fit is
the most probable path under it, not the least-squares one.

The more the broken path explains (``gain``: the fall in squared error,
in units of the detection noise), the likelier a touch at ``tau``.
``tau`` is searched on a grid of half frames and refined to a tenth of a
frame at each peak, so the contact time can fall between two frames, and
the fit needs no detection near it: a ball hidden behind the kicker's foot
at contact is bridged by the paths on either side of the gap, which is
exactly where frame-by-frame tracking struggles.

Only the ball's own motion matters, so every position is first moved
into one frame's pixels through the camera's motion between frames
(``BallObservations.warps``, as ``tracking.gmc``); a cut starts a new shot
and no fit crosses one.

Speeds are also given in metres per second through the ball's apparent
size (a ball is 0.22 m across), which makes them comparable across zooms;
the size is noisy, so they are rough.

**Onsets.** A ball at rest or rolling slowly is often hidden by the
player about to kick it (and is hard to detect at their feet): its path
then starts, already fast, after a gap, with nothing before the touch to
fit. Where a run of detections starts after at least ``onset_gap``
undetected frames (also counting from the start of the shot, but not a
run seen from the shot's first frames, which was simply in another shot
before) moving at least ``onset_speed_px`` pixels a frame, an **onset**
event is made: its path is fitted forwards and its contact time is put
half a frame before the first detection, which ``interaction`` can move
back to where the path, extended backwards, meets a foot.

What the break was (a player's touch, a bounce, a deflection off the
post, a tracking error) is not decided here: ``interaction`` looks for a
foot or head at the contact point, and ``scoring`` weighs both.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, replace

import numpy as np

BALL_DIAMETER_M = 0.22


@dataclass(frozen=True)
class TrajectorySettings:
    #: Detected points used on each side of ``tau``: at most this many,
    #: at least ``min_points``, within ``max_span`` frames of it.
    max_points: int = 6
    min_points: int = 3
    max_span: float = 20.0
    #: Grid step and the refinement step at a peak (frames).
    step: float = 0.5
    refine_step: float = 0.1
    #: Peaks closer than this (frames) are one event (the larger kept).
    nms_frames: float = 4.0
    #: Peaks below this gain are not events at all.
    min_gain: float = 6.0
    #: A detection's position noise (pixels): the unit of the gain.
    noise_px: float = 2.5
    #: The moment of a break is found with this many points on each side
    #: (plus ``nms_frames``), on straight paths unless ``localize_curved``:
    #: curved paths can meet anywhere in a gap, straight ones only where
    #: they cross.
    localize_points: int = 4
    localize_curved: bool = False
    #: Paths may curve (else straight); the curvature's prior standard
    #: deviation, in g at the ball's distance, and the ball's apparent
    #: size assumed when it is unknown (pixels).
    quadratic: bool = True
    curvature_g: float = 1.0
    default_size_px: float = 10.0
    #: The contact frame is ``floor(tau + frame_offset)``.
    frame_offset: float = 0.5
    #: The tracker's kick rule counts when it fired this close to ``tau``.
    kick_window: float = 2.0
    #: Onsets: a run of detections after this many undetected frames,
    #: starting at least this fast (pixels per frame).
    onset_gap: int = 3
    onset_speed_px: float = 4.0

    def as_dict(self) -> dict:
        return asdict(self)


@dataclass
class BallObservations:
    """The ball in each frame of a run of consecutive frames (``k`` = 0 ..
    n-1): where it was detected (NaN where not), how big it looked, the
    camera's motion from the previous frame, cuts and the tracker's kicks."""

    positions: np.ndarray  # (n, 2), NaN where not detected
    sizes: np.ndarray  # (n,), apparent diameter (pixels), NaN where unknown
    warps: np.ndarray  # (n, 2, 3), previous frame -> this one; identity where unknown
    cuts: np.ndarray  # (n,) bool: the frame starts a new shot
    kicks: np.ndarray  # (n,) bool: the tracker's kick rule took this detection
    fps: float = 25.0

    @classmethod
    def empty(cls, n: int, fps: float = 25.0) -> BallObservations:
        warps = np.zeros((n, 2, 3))
        warps[:, 0, 0] = warps[:, 1, 1] = 1.0
        return cls(positions=np.full((n, 2), np.nan), sizes=np.full(n, np.nan), warps=warps,
                   cuts=np.zeros(n, bool), kicks=np.zeros(n, bool), fps=fps)

    def __len__(self) -> int:
        return len(self.positions)


@dataclass
class TrajectoryEvent:
    #: Contact time in frames (continuous: 12.3 is between frames 12 and 13).
    time: float
    #: The contact frame (``floor(time + frame_offset)``).
    frame: int
    #: Where the two paths meet, in the contact frame's pixels.
    point: tuple[float, float]
    #: Fall in squared error from one path to a broken one, in units of the
    #: detection noise; and the same relative to the broken path's own
    #: residual (an F statistic: high when the break fits well).
    gain: float
    f_stat: float
    #: Velocity just before and just after (pixels per frame, contact
    #: frame's pixels, camera's motion removed), the change, and the angle
    #: between them (degrees; 0 when the ball was still before).
    velocity_in: tuple[float, float]
    velocity_out: tuple[float, float]
    delta_v: float
    angle_deg: float
    #: The same speeds in metres per second through the ball's apparent
    #: size, when known.
    speed_in_ms: float | None
    speed_out_ms: float | None
    ball_size_px: float | None
    points_before: int
    points_after: int
    #: Frames from ``time`` to the nearest detection before and after it.
    gap_before: float
    gap_after: float
    #: RMS residual of the broken path (pixels).
    residual_px: float
    #: Whether the tracker's kick rule fired near ``time``.
    kick: bool
    shot: int
    #: An onset (see the module doc): no detections before the contact,
    #: so ``time`` is only an upper bound and ``velocity_in`` unknown (0).
    onset: bool = False

    @property
    def speed_in(self) -> float:
        return float(np.hypot(*self.velocity_in))

    @property
    def speed_out(self) -> float:
        return float(np.hypot(*self.velocity_out))

    def features(self) -> dict[str, float]:
        """Numbers for ``scoring``."""
        return {
            "gain": self.gain, "f_stat": self.f_stat, "delta_v": self.delta_v, "angle_deg": self.angle_deg,
            "speed_in": self.speed_in, "speed_out": self.speed_out,
            "speed_in_ms": self.speed_in_ms if self.speed_in_ms is not None else np.nan,
            "speed_out_ms": self.speed_out_ms if self.speed_out_ms is not None else np.nan,
            "points_before": float(self.points_before), "points_after": float(self.points_after),
            "gap_before": self.gap_before, "gap_after": self.gap_after, "residual_px": self.residual_px,
            "kick": float(self.kick),
            "onset": float(self.onset),
        }


# --- camera motion ------------------------------------------------------


def _h(warp: np.ndarray) -> np.ndarray:
    out = np.eye(3)
    out[:2] = warp
    return out


def shot_frames(observations: BallObservations) -> np.ndarray:
    """The shot each frame is on (a cut starts the next)."""
    return np.cumsum(observations.cuts.astype(int)) - int(observations.cuts[0]) if len(observations) else np.zeros(0, int)


def to_reference(observations: BallObservations) -> np.ndarray:
    """``(n, 3, 3)``: frame k's pixels to its shot's first frame's pixels."""
    n = len(observations)
    out = np.empty((n, 3, 3))
    for k in range(n):
        if k == 0 or observations.cuts[k]:
            out[k] = np.eye(3)
            continue
        try:
            inverse = np.linalg.inv(_h(observations.warps[k]))
        except np.linalg.LinAlgError:
            inverse = np.eye(3)
        out[k] = out[k - 1] @ inverse
    return out


def _apply(m: np.ndarray, p: np.ndarray) -> np.ndarray:
    return p @ m[:2, :2].T + m[:2, 2]


# --- fitting ------------------------------------------------------------


GRAVITY_M_S2 = 9.81


def _design_single(dt: np.ndarray, quadratic: bool) -> tuple[np.ndarray, list[int]]:
    cols = [np.ones_like(dt), dt]
    if quadratic:
        cols.append(dt ** 2)
    return np.stack(cols, axis=1), ([2] if quadratic else [])


def _design_broken(dt: np.ndarray, quadratic: bool) -> tuple[np.ndarray, list[int]]:
    before = np.minimum(dt, 0.0)
    after = np.maximum(dt, 0.0)
    cols = [np.ones_like(dt), before, after]
    if quadratic:
        cols += [before ** 2, after ** 2]
    return np.stack(cols, axis=1), ([3, 4] if quadratic else [])


def _fit(a: np.ndarray, curved: list[int], y: np.ndarray, prior_weight: float) -> tuple[np.ndarray, float]:
    """Most probable coefficients with a zero-mean prior on the curvature
    columns (``prior_weight``: noise / curvature std), and the objective:
    squared residuals plus the prior's term, in pixels squared."""
    rows = np.zeros((len(curved), a.shape[1]))
    for r, c in enumerate(curved):
        rows[r, c] = prior_weight
    aa = np.vstack([a, rows])
    yy = np.vstack([y, np.zeros((len(curved), y.shape[1]))])
    coef, *_ = np.linalg.lstsq(aa, yy, rcond=None)
    objective = float(((aa @ coef - yy) ** 2).sum())
    return coef, objective


@dataclass
class _Fit:
    tau: float
    gain: float
    f_stat: float
    coef: np.ndarray  # broken path (columns x, y)
    rss: float
    n: int
    params: int
    before: int
    after: int
    times: np.ndarray
    reference: int
    #: The broken path's objective (squared residuals and prior, px^2).
    objective: float = 0.0


def _window(times: np.ndarray, tau: float, s: TrajectorySettings, extra: float = 0.0) -> np.ndarray | None:
    """Indices into ``times`` (sorted) of the points used at ``tau``: at
    most ``max_points`` (plus ``extra``) on each side within ``max_span``
    (plus ``extra``) frames, at least ``min_points``."""
    count, span = s.max_points + int(np.ceil(extra)), s.max_span + extra
    split = int(np.searchsorted(times, tau, side="right"))
    lo = split
    while lo > 0 and split - lo < count and tau - times[lo - 1] <= span:
        lo -= 1
    hi = split
    while hi < len(times) and hi - split < count and times[hi] - tau <= span:
        hi += 1
    if split - lo < s.min_points or hi - split < s.min_points:
        return None
    return np.arange(lo, hi)


def _fit_at(tau: float, times: np.ndarray, points: np.ndarray, sizes: np.ndarray,
            s: TrajectorySettings, fps: float = 25.0) -> _Fit | None:
    """The two fits at ``tau`` over the points around it."""
    idx = _window(times, tau, s)
    return None if idx is None else _fit_on(idx, tau, times, points, sizes, s, fps)


def _fit_on(idx: np.ndarray, tau: float, times: np.ndarray, points: np.ndarray, sizes: np.ndarray,
            s: TrajectorySettings, fps: float) -> _Fit:
    before = int((times[idx] <= tau).sum())
    after = len(idx) - before
    dt = times[idx] - tau
    y = points[idx]
    known = sizes[idx][np.isfinite(sizes[idx])]
    size = float(np.median(known)) if len(known) else s.default_size_px
    # Position = c + v t + a t^2, so a is half the acceleration (px/frame^2).
    curvature_px = max(s.curvature_g * GRAVITY_M_S2 / fps ** 2 * size / BALL_DIAMETER_M / 2, 1e-3)
    weight = s.noise_px / curvature_px
    a0, curved0 = _design_single(dt, s.quadratic)
    _, obj0 = _fit(a0, curved0, y, weight)
    a1, curved1 = _design_broken(dt, s.quadratic)
    coef, obj1 = _fit(a1, curved1, y, weight)
    if not s.quadratic:
        coef = np.vstack([coef, np.zeros((2, 2))])
    rss1 = float(((a1 @ coef[:a1.shape[1]] - y) ** 2).sum())
    n = 2 * len(idx)
    gain = max(obj0 - obj1, 0.0) / s.noise_px ** 2
    dof = n - 2 * 3
    f_stat = (max(obj0 - obj1, 0.0) / 2) / max(rss1 / dof, s.noise_px ** 2 * 0.25) if dof > 0 else 0.0
    return _Fit(tau=tau, gain=gain, f_stat=float(f_stat), coef=coef, rss=rss1, n=len(idx), params=2 * a1.shape[1],
                before=before, after=after, times=times[idx], reference=0, objective=obj1)


def _localize(tau0: float, times: np.ndarray, points: np.ndarray, sizes: np.ndarray, s: TrajectorySettings,
              fps: float) -> _Fit | None:
    """The break near a peak: on one fixed set of points around it (the
    gain of different ``tau`` on different points is not comparable), the
    ``tau`` within ``nms_frames`` whose broken path fits best."""
    local = replace(s, max_points=s.localize_points, quadratic=s.quadratic and s.localize_curved)
    idx = _window(times, tau0, local, extra=s.nms_frames)
    if idx is None:
        return None
    best_tau, best_objective = None, np.inf
    for tau in np.arange(tau0 - s.nms_frames, tau0 + s.nms_frames + 1e-9, s.refine_step):
        sides = times[idx] <= tau
        if sides.sum() < 2 or (~sides).sum() < 2:
            continue
        fit = _fit_on(idx, float(tau), times, points, sizes, local, fps)
        if fit.objective < best_objective:
            best_tau, best_objective = float(tau), fit.objective
    if best_tau is None:
        return None
    # The break's numbers from the usual fit at that moment.
    return _fit_at(best_tau, times, points, sizes, s, fps) or _fit_on(idx, best_tau, times, points, sizes, s, fps)


def _peaks(taus: np.ndarray, gains: np.ndarray, s: TrajectorySettings) -> list[int]:
    order = np.argsort(-gains)
    kept: list[int] = []
    for i in order:
        if gains[i] < s.min_gain:
            break
        if all(abs(taus[i] - taus[j]) > s.nms_frames for j in kept):
            kept.append(int(i))
    return sorted(kept, key=lambda i: taus[i])


def detect_events(observations: BallObservations, settings: TrajectorySettings | None = None) -> list[TrajectoryEvent]:
    """Every break in the ball's detected path, in time order."""
    s = settings or TrajectorySettings()
    n = len(observations)
    if n == 0:
        return []
    shots = shot_frames(observations)
    reference = to_reference(observations)
    events: list[TrajectoryEvent] = []
    for shot in np.unique(shots):
        frames = np.flatnonzero((shots == shot) & np.isfinite(observations.positions[:, 0]))
        if len(frames) < 2 * s.min_points:
            continue
        # Every detection in the shot's first frame's pixels.
        points = np.array([_apply(reference[k], observations.positions[k]) for k in frames])
        # Sizes in the reference's pixels too (the camera may have zoomed).
        scale = np.sqrt(np.abs(np.linalg.det(reference[frames][:, :2, :2])))
        sizes = observations.sizes[frames] * scale
        times = frames.astype(float)
        taus = np.arange(times[0] + s.step, times[-1], s.step)
        fits = [_fit_at(t, times, points, sizes, s, observations.fps) for t in taus]
        gains = np.array([f.gain if f is not None else 0.0 for f in fits])
        found = []
        for i in _peaks(taus, gains, s):
            best = _localize(float(taus[i]), times, points, sizes, s, observations.fps) or fits[i]
            found.append(_event(best, observations, reference, int(shot), s))
        first_frame = int(np.flatnonzero(shots == shot)[0])
        for onset in _onsets(times, points, sizes, first_frame, observations, reference, int(shot), s):
            if all(abs(onset.time - e.time) > s.nms_frames for e in found):
                found.append(onset)
        events.extend(found)
    events.sort(key=lambda e: e.time)
    # Refinement can move two peaks together.
    out: list[TrajectoryEvent] = []
    for e in events:
        if out and e.shot == out[-1].shot and e.time - out[-1].time <= s.nms_frames:
            if e.gain > out[-1].gain:
                out[-1] = e
            continue
        out.append(e)
    return out


def _onsets(times: np.ndarray, points: np.ndarray, sizes: np.ndarray, first_frame: int,
            observations: BallObservations, reference: np.ndarray, shot: int,
            s: TrajectorySettings) -> list[TrajectoryEvent]:
    out = []
    starts = [i for i in range(len(times))
              if (i == 0 and times[0] - first_frame >= s.onset_gap)
              or (i > 0 and times[i] - times[i - 1] > s.onset_gap)]
    for i in starts:
        j = i
        while j < len(times) and j - i < s.max_points and times[j] - times[i] <= s.max_span and (
                j == i or times[j] - times[j - 1] <= s.onset_gap):
            j += 1
        if j - i < s.min_points:
            continue
        idx = np.arange(i, j)
        tau = float(times[i] - 0.5)
        dt = times[idx] - tau
        known = sizes[idx][np.isfinite(sizes[idx])]
        size = float(np.median(known)) if len(known) else s.default_size_px
        curvature_px = max(s.curvature_g * GRAVITY_M_S2 / observations.fps ** 2 * size / BALL_DIAMETER_M / 2, 1e-3)
        a, curved = _design_single(dt, s.quadratic)
        coef, objective = _fit(a, curved, points[idx], s.noise_px / curvature_px)
        if np.hypot(*coef[1]) < s.onset_speed_px:
            continue
        rss = float(((a @ coef - points[idx]) ** 2).sum())
        full = np.zeros((5, 2))
        full[0], full[2] = coef[0], coef[1]
        if s.quadratic:
            full[4] = coef[2]
        before = times[:i]
        fit = _Fit(tau=tau, gain=0.0, f_stat=0.0, coef=full, rss=rss, n=len(idx), params=a.shape[1] * 2, before=0,
                   after=len(idx), times=times[idx], reference=0, objective=objective)
        event = _event(fit, observations, reference, shot, s)
        event.onset = True
        event.gap_before = float(times[i] - before[-1]) if len(before) else float(times[i] - first_frame)
        out.append(event)
    return out


def _event(fit: _Fit, observations: BallObservations, reference: np.ndarray, shot: int,
           s: TrajectorySettings) -> TrajectoryEvent:
    n = len(observations)
    frame = int(np.clip(np.floor(fit.tau + s.frame_offset), 0, n - 1))
    # Shot reference -> the contact frame's pixels (linear part for velocities).
    to_frame = np.linalg.inv(reference[frame])
    c = fit.coef
    point = _apply(to_frame, c[0])
    m = to_frame[:2, :2]
    v_in = m @ c[1]
    v_out = m @ c[2]
    delta = float(np.hypot(*(v_out - v_in)))
    if np.hypot(*v_in) < 0.5 or np.hypot(*v_out) < 0.5:
        angle = 0.0
    else:
        cosine = float(np.dot(v_in, v_out) / (np.hypot(*v_in) * np.hypot(*v_out)))
        angle = float(np.degrees(np.arccos(np.clip(cosine, -1.0, 1.0))))
    near = np.abs(np.arange(n) - fit.tau) <= s.max_span
    sizes = observations.sizes[near & np.isfinite(observations.sizes)]
    size = float(np.median(sizes)) if len(sizes) else None
    to_ms = (BALL_DIAMETER_M / size * observations.fps) if size else None
    kicked = np.flatnonzero(observations.kicks)
    before_times = fit.times[fit.times <= fit.tau]
    after_times = fit.times[fit.times > fit.tau]
    rms = float(np.sqrt(fit.rss / max(fit.n, 1)))
    return TrajectoryEvent(
        time=round(float(fit.tau), 2), frame=frame, point=(round(float(point[0]), 1), round(float(point[1]), 1)),
        gain=round(float(fit.gain), 2), f_stat=round(float(fit.f_stat), 2),
        velocity_in=(round(float(v_in[0]), 2), round(float(v_in[1]), 2)),
        velocity_out=(round(float(v_out[0]), 2), round(float(v_out[1]), 2)),
        delta_v=round(delta, 2), angle_deg=round(angle, 1),
        speed_in_ms=round(float(np.hypot(*v_in)) * to_ms, 2) if to_ms else None,
        speed_out_ms=round(float(np.hypot(*v_out)) * to_ms, 2) if to_ms else None,
        ball_size_px=round(size, 2) if size else None,
        points_before=fit.before, points_after=fit.after,
        gap_before=round(float(fit.tau - before_times[-1]), 2) if len(before_times) else float(s.max_span),
        gap_after=round(float(after_times[0] - fit.tau), 2) if len(after_times) else float(s.max_span),
        residual_px=round(rms, 2),
        kick=bool(len(kicked) and np.min(np.abs(kicked - fit.tau)) <= s.kick_window),
        shot=shot,
    )

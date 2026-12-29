"""Who is in the air, from gravity: each track's jumps and how sure they are.

One camera sees a person who leaves the ground move *away* from it: a point
``h`` above the pitch is seen where the pitch is ``k h`` further off, ``k`` being
the camera's distance over its height (2.5 to 6 for a main camera). In a jump the
body's height follows gravity, so this apparent movement speeds up by ``k g``,
25 to 60 m/s^2: away, and back again. Nobody runs like that (a footballer's
hardest braking is under 10 m/s^2). That is the whole test, and it needs neither
foot to be seen well:

- **on the pitch**, a person's place along the view (``s``) changes as a runner's
  does (``ground_q``);
- **in a flight** of ``T`` seconds nothing pushes them sideways: ``s`` goes on at
  constant speed and the body is ``g/2 (t - t0) (t0 + T - t)`` up.

**What is seen.** Two points a frame, each put on the pitch as if it were at its
usual height: the *body* (hips and shoulders, over this person's own usual
heights) and the *lower foot*. The body's height wanders as a person crouches,
leans and strides (``wander_m``), so a jump must rise beyond that and with
gravity's shape. The foot tells a jump from someone straightening up: on the pitch
it stays down, in a flight it goes up at least as far as the body, more when the
legs are tucked.

**Someone else's points.** Where two people overlap, the pose network often gives
one of them the other's body for a few frames. Then the points are all off by the
same amount: they step there in one frame, stay, and step back. A flight starts and
ends gently. So this is a third explanation (``taken``), likely where people overlap
and hardly possible elsewhere.

**The camera.** When its calibration drifts for a moment, everyone in view moves
away and back. What most of the others do too is not a jump (``camera_moved``; a
free-kick wall is fewer).

**The comparison.** A Kalman filter gives the likelihood of a track's frames on
the pitch, of every flight (each moment as take-off, each duration from
``min_flight_s`` to ``max_flight_s``), and of every stretch taken from someone else,
each with ``settle_s`` after it, where the person must be where the track goes on.
They are compared over the same frames (``score``, a log likelihood ratio against
the pitch), with how rare each is.

**A probability, not a yes or no.** ``probability`` is each frame's chance of
being in the air, over every flight that covers it. A jump is called at a half;
what is left over is kept as doubt about where the person stands
(``track.locate_track``). ``slope`` and ``offset`` turn the score, which takes the
model at its word, into chances that hold (``evaluation airborne``).
"""

from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np

from .skeleton import INDEX

GRAVITY = 9.81


@dataclass(frozen=True)
class FlightSettings:
    #: Flights shorter than this lift nobody by more than 5 cm: a runner's step.
    min_flight_s: float = 0.24
    #: 1.1 m up: higher than anyone jumps.
    max_flight_s: float = 0.96
    #: Frames after landing that must fit too.
    settle_s: float = 0.4
    #: How a runner's speed changes: white acceleration, m^2/s^3 (3 m/s^2 held
    #: for 0.3 s), and in the air.
    ground_q: float = 5.5
    flight_q: float = 0.2
    #: The body's height about its usual one, by posture (m), and how long a
    #: posture lasts (s).
    wander_m: float = 0.07
    wander_s: float = 0.25
    #: The body's height in one frame (m), beyond ``pixel_share`` of the person's
    #: height in pixels.
    body_m: float = 0.03
    #: The lower foot, on the pitch: how high (m), its spread, and how far along
    #: the view it is from the body (a stride, m).
    foot_ground_m: float = 0.02
    foot_ground_sigma_m: float = 0.06
    stride_m: float = 0.2
    #: In a flight: how much further up than the body it is (legs tucked), and
    #: its spread.
    foot_tuck_m: float = 0.08
    foot_tuck_sigma_m: float = 0.13
    #: A point's error in the image, as a share of the person's height.
    pixel_share: float = 0.012
    #: A point someone nearer the camera covers: the network often puts it on
    #: them instead, this far off (m of height).
    hidden_m: float = 0.3
    #: A jump that this share of the others in view make too, at the same moment, is
    #: the camera's: its calibration moved. At least ``shared_people`` must be seen,
    #: and each must fit the jump better than the pitch by ``shared_gain``.
    shared: float = 0.4
    shared_people: int = 4
    shared_gain: float = 3.0
    #: Beyond this many sigmas a point is taken to be wrong rather than believed.
    outlier_sigmas: float = 3.0
    #: From the score to a chance: ``1 / (1 + exp(-(offset + slope * score)))``.
    slope: float = 1.0
    offset: float = 0.0
    #: Jumps per second of a person's play, for the prior.
    rate_hz: float = 0.01
    #: Stretches of someone else's points: how far off they are (m of height), how
    #: often they begin (per second) where people overlap and where nobody does.
    taken_m: float = 0.35
    taken_hz: float = 0.15
    taken_alone_hz: float = 0.003

    def info(self) -> dict:
        return asdict(self)


DEFAULT_FLIGHTS = FlightSettings()


@dataclass
class Seen:
    """One track as the test needs it: along the view, in metres on the pitch."""

    times: np.ndarray  # (n,)
    body: np.ndarray  # (n,) nan where not seen
    body_sigma: np.ndarray  # one frame's error, in metres of height
    foot: np.ndarray  # (n,) the lower foot
    foot_sigma: np.ndarray
    #: Metres along the pitch for a metre of height.
    slant: np.ndarray
    #: Whether their body is over someone else's in the picture.
    mixed: np.ndarray


@dataclass(frozen=True)
class Flight:
    """The best flight of a run of frames that are likely in the air."""

    first: int
    last: int
    #: Take-off and landing (s).
    take_off_s: float
    landing_s: float
    probability: float
    score: float

    @property
    def rise_m(self) -> float:
        return GRAVITY * (self.landing_s - self.take_off_s) ** 2 / 8


@dataclass
class Flights:
    #: Each frame's chance of being in the air.
    probability: np.ndarray
    found: list[Flight]
    #: The best flight covering each frame, whatever its chance: how high the
    #: body is in it (m; 0 where no flight was tried).
    lift: np.ndarray
    #: The best score of any flight in the track (benchmark).
    best_score: float = -np.inf


class _Filter:
    """Many Kalman filters of ``(place, speed, posture, offset)`` side by side; the
    offset is that of someone else's points (0 but in such a stretch)."""

    def __init__(self, count: int, s: FlightSettings) -> None:
        self.s = s
        self.x = np.zeros((count, 4))
        self.p = np.zeros((count, 4, 4))
        self.score = np.zeros(count)

    @classmethod
    def start(cls, count: int, place: float, s: FlightSettings) -> _Filter:
        f = cls(count, s)
        f.x[:, 0] = place
        f.p[:, 0, 0], f.p[:, 1, 1], f.p[:, 2, 2] = 2.0 ** 2, 4.0 ** 2, s.wander_m ** 2
        return f

    def predict(self, dt: np.ndarray, q: np.ndarray) -> None:
        keep = np.exp(-dt / self.s.wander_s)
        x, p = self.x, self.p
        x[:, 0] += dt * x[:, 1]
        x[:, 2] *= keep
        f = np.zeros_like(p)
        f[:, 0, 0] = f[:, 1, 1] = 1.0
        f[:, 3, 3] = 1.0
        f[:, 0, 1], f[:, 2, 2] = dt, keep
        p = f @ p @ f.transpose(0, 2, 1)
        p[:, 0, 0] += q * dt ** 3 / 3
        p[:, 0, 1] += q * dt ** 2 / 2
        p[:, 1, 0] += q * dt ** 2 / 2
        p[:, 1, 1] += q * dt
        p[:, 2, 2] += self.s.wander_m ** 2 * (1 - keep ** 2)
        self.p = p

    def update(self, h: np.ndarray, z: np.ndarray, r: np.ndarray, use: np.ndarray) -> None:
        """One measurement ``z = h x + e``, ``e`` of variance ``r``, where ``use``."""
        ph = np.einsum("nij,nj->ni", self.p, h)
        v = np.einsum("ni,ni->n", h, ph)
        miss = np.where(use, z - np.einsum("ni,ni->n", h, self.x), 0.0)
        # A point too far off is a wrong point: its error is taken to be as large
        # as it would have to be, so that it costs a fixed amount and moves little.
        limit = self.s.outlier_sigmas ** 2
        r = np.maximum(r, np.where(use, miss ** 2 / limit - v, 0.0))
        total = v + r
        gain = np.where(use, 1.0 / total, 0.0)
        self.score -= np.where(use, 0.5 * (miss ** 2 / total + np.log(total)), 0.0)
        self.x = self.x + ph * (gain * miss)[:, None]
        self.p = self.p - np.einsum("ni,nj->nij", ph, ph) * gain[:, None, None]

    def take(self, other: _Filter, rows: np.ndarray, into: np.ndarray) -> None:
        self.x[into], self.p[into] = other.x[rows], other.p[rows]


def _see(f: _Filter, seen: Seen, i: np.ndarray, use: np.ndarray, lift: np.ndarray, up: np.ndarray) -> None:
    """Frame ``i`` of each filter: the body ``lift`` up, the lower foot on the
    pitch or (``up``) lifted with it."""
    s, k = f.s, seen.slant[i]
    none = np.zeros(len(i))
    h = np.column_stack([np.ones(len(i)), none, k, k])
    f.update(h, seen.body[i] - k * lift, (k * seen.body_sigma[i]) ** 2, use & np.isfinite(seen.body[i]))
    h = np.column_stack([np.ones(len(i)), none, none, k])
    height = np.where(up, lift + s.foot_tuck_m * np.minimum(lift / 0.1, 1.0), s.foot_ground_m)
    spread = np.where(up, s.foot_tuck_sigma_m, s.foot_ground_sigma_m)
    r = k ** 2 * (spread ** 2 + seen.foot_sigma[i] ** 2) + s.stride_m ** 2
    f.update(h, seen.foot[i] - k * height, r, use & np.isfinite(seen.foot[i]))


def find_flights(seen: Seen, settings: FlightSettings = DEFAULT_FLIGHTS,
                 barred: tuple[tuple[float, float], ...] = ()) -> Flights:
    """Each frame's chance of being in the air, and the jumps found; none that
    overlaps a ``barred`` stretch (s)."""
    s, t = settings, np.asarray(seen.times, np.float64)
    n = len(t)
    nothing = Flights(np.zeros(n), [], np.zeros(n))
    some = np.isfinite(seen.body) | np.isfinite(seen.foot)
    if n < 8 or some.sum() < 8:
        return nothing
    step = float(np.median(np.diff(t)))
    if step <= 0:
        return nothing
    first = float(np.concatenate([seen.body[np.isfinite(seen.body)], seen.foot[np.isfinite(seen.foot)]])[0])
    # On the pitch all the way: the state after every frame, and the running score.
    states, running = _on_pitch(seen, first, s)
    # Every flight: off the pitch at ``t0``, back on it ``T`` later. In a stretch
    # with no frames (no camera, not tracked) people take off too.
    starts = np.concatenate([a + step * np.arange(max(1, round((b - a) / step))) for a, b in zip(t, t[1:])])

    def windows(shortest: int) -> tuple[np.ndarray, np.ndarray, int]:
        lengths = np.arange(shortest, round(s.max_flight_s / step) + 1)
        a, m = (x.ravel() for x in np.meshgrid(starts, lengths, indexing="ij"))
        keep = a + m * step <= t[-1] + 1e-9
        return a[keep], (a + m * step)[keep], len(lengths)

    count = np.concatenate([[0], np.cumsum(some)])

    def during(t0, end):
        """How many frames are seen in each window."""
        return count[np.searchsorted(t, end - 1e-9)] - count[np.searchsorted(t, t0 + 1e-9, side="right")]

    t0, land, lengths = windows(max(2, round(s.min_flight_s / step)))
    if not len(t0):
        return nothing
    gain = _gain(seen, states, running, t0, land, True, step, s)
    enough = during(t0, land) >= np.maximum(2, np.round((land - t0) / step) // 3)
    gain = np.where(enough, gain, -np.inf)
    odds = s.offset + s.slope * gain + np.log(s.rate_hz * step / lengths)
    for a, b in barred:
        odds = np.where((t0 < b) & (land > a), -np.inf, odds)
    # The same for someone else's points, from the second frame of a stretch on.
    a0, back, lengths = windows(2)
    overlaps = np.concatenate([[0], np.cumsum(seen.mixed)])
    near = overlaps[np.searchsorted(t, back + step, side="right")] > overlaps[np.searchsorted(t, a0 - step)]
    taken = _gain(seen, states, running, a0, back, False, step, s)
    taken = np.where(during(a0, back) >= 1, s.slope * taken, -np.inf)
    taken = taken + np.log(np.where(near, s.taken_hz, s.taken_alone_hz) * step / lengths)
    return _collect(t, t0, land, odds, gain, a0, back, taken, step)


def _on_pitch(seen: Seen, first: float, s: FlightSettings) -> tuple[_Filter, np.ndarray]:
    """The filter's state after every frame of a track that stays on the pitch, and
    its running score."""
    t, n = seen.times, len(seen.times)
    ground = _Filter.start(1, first, s)
    states, running = _Filter(n, s), np.zeros(n + 1)
    one, still = np.ones(1, bool), np.zeros(1)
    for i in range(n):
        if i:
            ground.predict(np.array([t[i] - t[i - 1]]), np.array([s.ground_q]))
        _see(ground, seen, np.array([i]), one, still, ~one)
        states.take(ground, np.zeros(1, int), np.array([i]))
        running[i + 1] = ground.score[0]
    return states, running


def camera_moved(flight: Flight, others: list[Seen], settings: FlightSettings = DEFAULT_FLIGHTS) -> bool:
    """Whether most of the others in view make this jump at the same moment."""
    s, gains = settings, []
    a, b = flight.take_off_s, flight.landing_s
    for seen in others:
        t = seen.times
        some = np.isfinite(seen.body)
        near = (t >= a - 1.0) & (t <= b + 1.0)
        if t[0] > a or t[-1] < b or np.count_nonzero(some & (t > a) & (t < b)) < 3 or np.count_nonzero(some & near) < 8:
            continue
        part = Seen(*(getattr(seen, f)[near] for f in ("times", "body", "body_sigma", "foot", "foot_sigma", "slant", "mixed")))
        if part.times[0] > a or part.times[-1] < b:
            continue
        states, running = _on_pitch(part, float(part.body[np.isfinite(part.body)][0]), s)
        step = float(np.median(np.diff(part.times)))
        # A drift need not lift everyone as high: this jump or a flatter one.
        gains.append(max(float(_gain(part, states, running, np.array([a + c]), np.array([b - c]), True, step, s)[0])
                         for c in (0.0, 0.15 * (b - a))))
    return len(gains) >= s.shared_people and float(np.mean(np.array(gains) > s.shared_gain)) >= s.shared


def _gain(seen: Seen, states: _Filter, running: np.ndarray, t0: np.ndarray, end: np.ndarray, flying: bool,
          step: float, s: FlightSettings) -> np.ndarray:
    """How much better each window explains the track than the pitch does (log
    likelihood): a flight from ``t0`` to ``end``, or someone else's points."""
    t = seen.times
    n = len(t)
    i0 = np.searchsorted(t, t0 + 1e-9, side="right") - 1
    until = np.searchsorted(t, end + s.settle_s + 1e-9, side="right") - 1
    f = _Filter(len(t0), s)
    f.take(states, i0, np.arange(len(t0)))
    if not flying:
        f.p[:, 3, 3] = s.taken_m ** 2
    for k in range(1, int((until - i0).max()) + 1):
        i = np.minimum(i0 + k, n - 1)
        use = i0 + k <= until
        dt = np.where(use, t[i] - t[np.maximum(i - 1, 0)], step)
        inside = (t[i] > t0 + 1e-9) & (t[i] < end - 1e-9)
        if flying:
            flown = np.clip(np.minimum(t[i], end) - np.maximum(t[i] - dt, t0), 0.0, dt) / np.maximum(dt, 1e-9)
            f.predict(dt, flown * s.flight_q + (1 - flown) * s.ground_q)
            _see(f, seen, i, use, np.where(inside, GRAVITY / 2 * (t[i] - t0) * (end - t[i]), 0.0), inside)
        else:
            f.predict(dt, np.full(len(t0), s.ground_q))
            over = ~inside
            f.x[over, 3] = 0.0
            f.p[over, 3, :] = f.p[over, :, 3] = 0.0
            _see(f, seen, i, use, np.zeros(len(t0)), np.zeros(len(t0), bool))
    return f.score - (running[until + 1] - running[i0 + 1])


def _collect(t: np.ndarray, t0: np.ndarray, land: np.ndarray, odds: np.ndarray, gain: np.ndarray, a0: np.ndarray,
             back: np.ndarray, taken: np.ndarray, step: float) -> Flights:
    n = len(t)
    top = max(float(odds.max()), float(taken.max(initial=-np.inf)), 0.0)
    w, v = np.exp(np.clip(odds - top, -700, 0)), np.exp(np.clip(taken - top, -700, 0))
    # A frame's chance is that of the flights over it, against everything else that
    # would explain the same stretch: the pitch, someone else's points, and flights
    # that start after it or end before. What happens elsewhere in the track says
    # nothing about it.
    inside = (t0[None] < t[:, None] - 1e-9) & (land[None] > t[:, None] + 1e-9)
    probability, lift = np.zeros(n), np.zeros(n)
    for i in range(n):
        if not inside[i].any():
            continue
        j = int(np.argmax(np.where(inside[i], odds, -np.inf)))
        same = (t0 < land[j]) & (land > t0[j])
        rival = (a0 < land[j]) & (back > t0[j])
        probability[i] = w[inside[i]].sum() / max(w[same].sum() + v[rival].sum() + np.exp(-top), 1e-300)
        lift[i] = GRAVITY / 2 * (t[i] - t0[j]) * (land[j] - t[i])
    lift[probability < 1e-3] = 0.0
    found, free = [], np.ones(len(t0), bool)
    order = np.argsort(-odds)
    for j in order:
        if odds[j] < -1.0 or len(found) > 20:
            break
        if not free[j]:
            continue
        frames = np.flatnonzero(inside[:, j])
        free &= ~((t0 < land[j] + step) & (land > t0[j] - step))
        if frames.size and probability[frames].max() >= 0.5:
            found.append(Flight(int(frames[0]), int(frames[-1]), float(t0[j]), float(land[j]),
                                float(probability[frames].max()), float(gain[j])))
    return Flights(probability, sorted(found, key=lambda x: x.first), lift, float(gain.max()))


def lower_foot(low: np.ndarray, lift: np.ndarray, foot_sigma: np.ndarray, s: FlightSettings = DEFAULT_FLIGHTS) -> np.ndarray:
    """How high the lower foot is in a flight (m): as seen (``low``), weighed with
    where the flight has it, so that a foot not seen or taken from someone else
    does not decide."""
    due = lift + s.foot_tuck_m * np.minimum(lift / 0.1, 1.0)
    seen, model = np.hypot(foot_sigma, s.foot_ground_sigma_m), s.foot_tuck_sigma_m
    off = np.abs(low - due) / np.hypot(seen, model)
    weight = np.where(np.isfinite(low) & (off <= s.outlier_sigmas), model ** 2 / (seen ** 2 + model ** 2), 0.0)
    return np.maximum(weight * np.nan_to_num(low) + (1 - weight) * due, 0.0)


#: Whole-body points that rise with the body, by height, and how high they usually
#: are on a player nothing is known about (m).
BODY = {"hips": ("L_Hip", "R_Hip"), "shoulders": ("L_Shoulder", "R_Shoulder")}
USUAL_M = {"hips": 0.85, "shoulders": 1.38}
#: Frames with both the feet and the body seen that a person's own usual heights
#: need before they count for more than those.
USUAL_FRAMES = 12
STATURE_M = 1.8
EDGE_PX = 3.0
#: ``jitter``: frames seen either side, and which of their distances stands for
#: them (70% of a Gaussian's are within 1.036 sigmas).
ROUGH_FRAMES = 5
ROUGH_QUANTILE, ROUGH_SIGMAS = 0.7, 1.036


def covered(boxes: np.ndarray, points: np.ndarray) -> np.ndarray:
    """Which of each person's points ``(N, K, 3)`` lie on someone nearer the
    camera: inside the box of a person whose own box ends lower in the image."""
    boxes = np.asarray(boxes, np.float64).reshape(-1, 4)
    out = np.zeros(points.shape[:2], bool)
    for i, box in enumerate(boxes):
        for j, other in enumerate(boxes):
            if j != i and other[3] > box[3] + 0.02 * (box[3] - box[1]):
                u, v = points[i, :, 0], points[i, :, 1]
                out[i] |= (u >= other[0]) & (u <= other[2]) & (v >= other[1]) & (v <= other[3])
    return out


def jitter(times: np.ndarray, along: np.ndarray, half: int = ROUGH_FRAMES) -> np.ndarray:
    """How much a point jumps about (m, one sigma, ``nan`` where not seen): its
    distance from the line between the frames seen before and after it, as most of
    the frames around have it. Smooth for a body on the pitch or in a jump (which
    bends that line by a few cm); metres where the network goes back and forth
    between two people."""
    out = np.full(len(along), np.nan)
    at = np.flatnonzero(np.isfinite(along))
    if len(at) < 3:
        return out
    t, z = times[at], along[at]
    share = (t[1:-1] - t[:-2]) / np.maximum(t[2:] - t[:-2], 1e-9)
    off = np.abs(z[1:-1] - ((1 - share) * z[:-2] + share * z[2:])) / np.sqrt(1 + share ** 2 + (1 - share) ** 2)
    off = np.concatenate([off[:1], off, off[-1:]])
    for k, i in enumerate(at):
        out[i] = np.quantile(off[max(0, k - half):k + half + 1], ROUGH_QUANTILE) / ROUGH_SIGMAS
    return out


def over_someone(boxes: np.ndarray, points: np.ndarray) -> np.ndarray:
    """Whether each person's hips or shoulders are inside anyone else's box: the
    network may take either of them for the other."""
    boxes = np.asarray(boxes, np.float64).reshape(-1, 4)
    p = points[:, [INDEX[n] for names in BODY.values() for n in names], :2]
    inside = ((p[:, None, :, 0] >= boxes[None, :, None, 0]) & (p[:, None, :, 0] <= boxes[None, :, None, 2])
              & (p[:, None, :, 1] >= boxes[None, :, None, 1]) & (p[:, None, :, 1] <= boxes[None, :, None, 3])).any(axis=2)
    inside[np.arange(len(boxes)), np.arange(len(boxes))] = False
    return inside.any(axis=1)


def _weighed(values: list[np.ndarray], sigmas: list[np.ndarray]) -> tuple[np.ndarray, np.ndarray]:
    """Readings of one thing, each with its error, as one."""
    v, s = np.array(values), np.array(sigmas)
    w = np.where(np.isfinite(v), 1.0 / s ** 2, 0.0)
    total = w.sum(axis=0)
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(total > 0, np.nansum(v * w, axis=0) / total, np.nan), np.where(total > 0, total ** -0.5, np.nan)


def seen_along(inputs, feet, path: np.ndarray, contact, settings: FlightSettings = DEFAULT_FLIGHTS) -> Seen:
    """What :func:`find_flights` needs of a track. ``feet`` are each frame's feet on
    the pitch as one frame takes them (``contact.FootEstimate``), ``path`` the
    ground path through them (``(n, 2)``, nan where none); every input has a full
    camera."""
    n = len(inputs)
    under = np.array([o.projector.camera_ground() for o in inputs])
    high = np.array([o.projector.camera.centre[1] for o in inputs])
    size = np.array([max(float(o.box[3] - o.box[1]), 1.0) for o in inputs])
    pixel = STATURE_M * (settings.pixel_share + 1.0 / size)

    # Cut off by the side of the picture, where the rest of them is is a guess.
    cut = np.array([o.box[0] <= EDGE_PX or o.box[2] >= o.projector.width - EDGE_PX for o in inputs])

    def hidden(i: int, idx) -> bool:
        return inputs[i].hidden is not None and bool(np.any(inputs[i].hidden[idx]))

    places, errors = [], []
    for name, points in BODY.items():
        idx = [INDEX[p] for p in points]
        uv, off = np.full((n, 2), np.nan), np.hypot(settings.body_m, pixel) * np.sqrt(2.0)
        for i, o in enumerate(inputs):
            if o.points is not None and not cut[i] and (o.points[idx, 2] >= contact.visible).all():
                uv[i] = o.points[idx, :2].mean(axis=0)
                if hidden(i, idx):
                    off[i] = np.hypot(off[i], settings.hidden_m)
        ok = np.isfinite(uv).all(axis=1) & np.isfinite(path).all(axis=1) & (off < settings.hidden_m)
        heights = np.array([inputs[i].projector.height_above(uv[i], path[i])[0] for i in np.flatnonzero(ok)])
        heights = heights[np.isfinite(heights)]
        usual = USUAL_M[name]
        if heights.size:
            usual = (USUAL_FRAMES * usual + heights.size * float(np.median(heights))) / (USUAL_FRAMES + heights.size)
        q = np.full(n, np.nan)
        for i in np.flatnonzero(np.isfinite(uv).all(axis=1)):
            q[i] = np.linalg.norm(inputs[i].projector.to_pitch(uv[i], usual)[0] - under[i])
        places.append(q)
        errors.append(off)
    body, body_sigma = _weighed(places, errors)
    foot, foot_sigma = np.full(n, np.nan), pixel.copy()
    for i, seen in enumerate(feet):
        if seen and not cut[i]:
            k = int(np.argmin([np.linalg.norm(f.pitch - under[i]) for f in seen]))
            foot[i] = np.linalg.norm(seen[k].pitch - under[i])
            if hidden(i, [INDEX[name] for name in seen[k].names]):
                foot_sigma[i] = np.hypot(foot_sigma[i], settings.hidden_m)
    away = np.where(np.isfinite(foot), foot, body)
    known = np.isfinite(away)
    if known.any():
        away = np.interp(np.arange(n), np.flatnonzero(known), away[known])
    times, slant = np.array([o.time_s for o in inputs]), away / high
    body_sigma = np.hypot(body_sigma, np.nan_to_num(jitter(times, body)) / slant)
    foot_sigma = np.hypot(foot_sigma, np.nan_to_num(jitter(times, foot)) / slant)
    return Seen(times=times, body=body, body_sigma=body_sigma, foot=foot, foot_sigma=foot_sigma, slant=slant,
                mixed=np.array([bool(o.mixed) for o in inputs]))

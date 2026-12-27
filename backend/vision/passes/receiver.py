"""Who a pass is meant for: each team-mate's chance of being the receiver.

The nearest team-mate is a poor guess (right for about one pass in three), so
the ball's flight is read instead. For every team-mate in view when the ball
is played:

- **direction**: the angle between the way the ball leaves and the way to
  them (``angle``, which stops counting beyond 30 degrees);
- **trajectory and movement**: how near the ball and they come to each other
  in the next two seconds, both going on as they do (``miss``). A run onto
  the ball counts here, not only standing in its way;
- **proximity**: how far the ball is from them when it was last seen
  (``now``). At the end of a flight that is **who the ball came to**: the
  subsequent interaction.

**Nobody in view** is one of the answers: about one receiver in twelve is
outside the picture when the ball is played.

Everything is measured in the image, with the camera's motion taken out, in
metres by the size of the people (a body height is about 1.8 m). That needs
no calibration, so the scan of a video can use it before any incident exists;
on labelled matches the pitch's own metres did no better
(docs/experiments/pass-receiver.md).

The flight is watched **to its end**: the next touch, a cut, or where the ball
is lost. Fewer frames give a less certain answer, not a different method. A
pass that an opponent cuts out still has someone it was meant for, and the
chances then say who lay beyond them.

A softmax over the team-mates (``ReceiverModel``) weighs the numbers. It is
fitted on passes that arrived: what a player intended is never known, only
who the ball came to. So the result is a suggestion.
"""

from __future__ import annotations

import json
from collections.abc import Hashable, Mapping, Sequence
from dataclasses import dataclass, field, replace
from datetime import datetime, timezone
from pathlib import Path
from typing import Literal

import numpy as np

from .trajectory import BallObservations, shot_frames, to_reference

MODEL_PATH = Path(__file__).with_name("receiver_model.json")
FEATURES = ("angle", "miss", "now")
#: The height a person's box is taken to be (m).
BODY_M = 1.8

Box = tuple[float, float, float, float]
Key = Hashable
#: Why the flight was watched no further: the next touch, a cut, the ball
#: not seen again, or the frames (or ``max_frames``) ran out.
FlightEnd = Literal["touch", "cut", "lost", "window"]


@dataclass(frozen=True)
class ReceiverSettings:
    #: Frames after the contact the flight is watched for at most.
    max_frames: int = 75
    #: The ball not detected for this many frames is lost.
    lost_frames: int = 15
    #: Detections (frames after the contact) the leaving direction is read
    #: from, and those the last one is.
    direction_frames: int = 8
    #: Fewest detections in the flight that say anything.
    min_points: int = 3
    #: How far ahead the ball and a player are taken to go on as they do (s).
    ahead_s: float = 2.0
    #: Beyond this the angle counts no more (degrees).
    max_angle: float = 30.0
    #: The person the ball ends at is within this of it (body heights).
    reach: float = 0.6


@dataclass(frozen=True)
class PersonPath:
    """Someone followed through the frames: frame -> box, in its pixels."""

    boxes: Mapping[int, Box]
    #: Their team (``None``: not known, so neither team-mate nor opponent).
    team: int | None = None


@dataclass(frozen=True)
class ReceiverCandidate:
    key: Key
    probability: float
    #: What it is from, in the units of the module's description: degrees and metres.
    angle_deg: float
    miss_m: float
    now_m: float


@dataclass(frozen=True)
class Flight:
    """The ball after a contact, as far as it was watched."""

    contact: int
    end: int
    ended: FlightEnd
    #: Frames with a detection, and the ball there (each frame's own pixels).
    frames: tuple[int, ...]
    points: tuple[tuple[float, float], ...]


@dataclass(frozen=True)
class ReceiverPrediction:
    flight: Flight
    #: Team-mates in view, likeliest first.
    candidates: tuple[ReceiverCandidate, ...]
    #: The chance that it was for nobody in view.
    nobody: float
    #: Whom the ball was at when the flight ended (``None``: nobody, or it
    #: was not seen to end): perhaps the passer again, or an opponent.
    reached: Key | None = None
    #: The ball was followed by faint sightings too (``passes.faint``).
    faint: bool = False


# --- the model -----------------------------------------------------------------


@dataclass
class ReceiverModel:
    """A softmax over the candidates and "nobody in view" (utility ``nobody``)."""

    features: tuple[str, ...]
    mean: np.ndarray
    scale: np.ndarray
    weights: np.ndarray
    nobody: float
    provenance: dict = field(default_factory=dict)

    def probabilities(self, x: np.ndarray) -> np.ndarray:
        """``(N + 1,)`` for ``(N, F)``: each candidate's, then nobody's."""
        x = np.asarray(x, float).reshape(-1, len(self.features))
        z = np.append(((x - self.mean) / self.scale) @ self.weights, self.nobody)
        p = np.exp(z - z.max())
        return p / p.sum()

    def to_json(self) -> dict:
        return {"features": list(self.features), "mean": self.mean.tolist(), "scale": self.scale.tolist(),
                "weights": self.weights.tolist(), "nobody": self.nobody, "provenance": self.provenance}

    @classmethod
    def from_json(cls, data: dict) -> ReceiverModel:
        return cls(tuple(data["features"]), np.array(data["mean"], float), np.array(data["scale"], float),
                   np.array(data["weights"], float), float(data["nobody"]), dict(data.get("provenance") or {}))


def fit_receiver_model(groups: Sequence[tuple[np.ndarray, int | None]], l2: float = 1.0,
                       provenance: dict | None = None) -> ReceiverModel:
    """``groups``: each pass's ``(N, F)`` features and the receiver's row
    (``None``: not in view). Newton's method, with the penalty on the weights."""
    rows = np.vstack([x for x, _ in groups])
    mean, scale = rows.mean(axis=0), rows.std(axis=0)
    scale[scale < 1e-9] = 1.0
    size = rows.shape[1]
    nobody = np.append(np.zeros(size), 1.0)
    designs = [np.vstack([np.column_stack([(x - mean) / scale, np.zeros(len(x))]), nobody]) for x, _ in groups]
    chosen = [len(x) if y is None else y for x, y in groups]
    penalty = np.diag(np.append(np.full(size, l2), 1e-6))
    w = np.zeros(size + 1)

    def loss(v: np.ndarray) -> float:
        total = 0.5 * float(v @ penalty @ v)
        for a, y in zip(designs, chosen):
            z = a @ v
            total += float(np.log(np.exp(z - z.max()).sum()) + z.max() - z[y])
        return total

    for _ in range(100):
        gradient, hessian = penalty @ w, penalty.copy()
        for a, y in zip(designs, chosen):
            z = a @ w
            p = np.exp(z - z.max())
            p /= p.sum()
            mu = p @ a
            gradient += mu - a[y]
            hessian += (a * p[:, None]).T @ a - np.outer(mu, mu)
        step = np.linalg.solve(hessian, gradient)
        size_of_step, here = 1.0, loss(w)
        while size_of_step > 1e-4 and loss(w - size_of_step * step) > here:
            size_of_step /= 2
        w = w - size_of_step * step
        if np.abs(step).max() < 1e-8:
            break
    return ReceiverModel(FEATURES, mean, scale, w[:-1], float(w[-1]), {
        **(provenance or {}), "fitted_at": datetime.now(timezone.utc).isoformat(), "samples": len(groups), "l2": l2})


_LOADED: dict[Path, ReceiverModel] = {}


def default_receiver_model(path: Path = MODEL_PATH) -> ReceiverModel:
    if path not in _LOADED:
        _LOADED[path] = ReceiverModel.from_json(json.loads(path.read_text(encoding="utf-8")))
    return _LOADED[path]


# --- the flight ------------------------------------------------------------------


def watch_flight(observations: BallObservations, contact: int, next_touch: int | None = None,
                 settings: ReceiverSettings = ReceiverSettings()) -> Flight:
    """The ball from ``contact`` to the next touch (``next_touch``, when one
    is known), a cut, or where it is lost. Frames index ``observations``."""
    n = len(observations)
    shots = shot_frames(observations)
    last, ended = min(contact + settings.max_frames, n - 1), "window"
    if next_touch is not None and contact < next_touch <= last:
        last, ended = next_touch, "touch"
    frames: list[int] = []
    seen = contact
    for f in range(contact + 1, last + 1):
        if shots[f] != shots[contact]:
            last, ended = f - 1, "cut"
            break
        if np.isfinite(observations.positions[f, 0]):
            frames.append(f)
            seen = f
        elif f - seen >= settings.lost_frames:
            last, ended = seen, "lost"
            break
    return Flight(contact, last, ended, tuple(frames),
                  tuple((float(x), float(y)) for x, y in observations.positions[frames]) if frames else ())


def _velocity(times: np.ndarray, points: np.ndarray) -> np.ndarray:
    """Per frame, by least squares (zero from fewer than two points)."""
    if len(times) < 2 or np.ptp(times) == 0:
        return np.zeros(2)
    t = times - times.mean()
    return (t @ (points - points.mean(axis=0))) / (t @ t)


def _feet(box: Box) -> tuple[float, float]:
    return (box[0] + box[2]) / 2, box[3]


def _moved(m: np.ndarray, p) -> np.ndarray:
    p = np.asarray(p, float).reshape(-1, 2)
    return p @ m[:2, :2].T + m[:2, 2]


def nearest_to(point: tuple[float, float], people: Mapping[Key, Box]) -> tuple[Key | None, float]:
    """Whose body is nearest a point of the image, and how far in their own
    body heights: from the upright line between their feet and their head,
    so that a header counts as a touch at the feet does."""
    best, best_d = None, float("inf")
    for key, (x0, y0, x1, y1) in people.items():
        height = max(y1 - y0, 1.0)
        dx = max(abs(point[0] - (x0 + x1) / 2) - (x1 - x0) / 4, 0.0)
        dy = max(y0 - point[1], point[1] - y1, 0.0)
        d = float(np.hypot(dx, dy)) / height
        if d < best_d:
            best, best_d = key, d
    return best, best_d


def candidate_features(flight: Flight, passer: Key, people: Mapping[Key, PersonPath], observations: BallObservations,
                       settings: ReceiverSettings = ReceiverSettings()) -> tuple[list[Key], np.ndarray] | None:
    """The team-mates in view at the contact, and ``(N, 3)`` angle (degrees),
    miss (m) and now (m) for each; ``None`` when the ball or the passer was
    not seen well enough."""
    s = settings
    here = {k: p.boxes[flight.contact] for k, p in people.items() if flight.contact in p.boxes}
    if passer not in here or len(flight.frames) < s.min_points or people[passer].team is None:
        return None
    mates = [k for k in here if k != passer and people[k].team == people[passer].team]
    if not mates:
        return None
    # Everything in the contact frame's pixels, then in metres by body heights.
    reference = to_reference(observations)
    back = np.linalg.inv(reference[flight.contact])
    metres = BODY_M / float(np.median([b[3] - b[1] for b in here.values()]))
    times = np.array(flight.frames, float)
    ball = np.array([_moved(back @ reference[f], p)[0] for f, p in zip(flight.frames, flight.points)]) * metres
    leaving = _velocity(times[:s.direction_frames], ball[:s.direction_frames])
    arriving = _velocity(times[-s.direction_frames:], ball[-s.direction_frames:])
    last, at = flight.frames[-1], ball[-1]
    origin = np.array(_feet(here[passer])) * metres
    ahead = np.linspace(0.0, s.ahead_s * observations.fps, 41)[:, None]
    rows = []
    for k in mates:
        seen = [f for f in range(flight.contact, last + 1) if f in people[k].boxes][-s.direction_frames:]
        path = np.array([_moved(back @ reference[f], _feet(people[k].boxes[f]))[0] for f in seen]) * metres
        run = _velocity(np.array(seen, float), path)
        to = np.array(_feet(here[k])) * metres - origin
        lengths = float(np.linalg.norm(to) * np.linalg.norm(leaving))
        angle = float(np.degrees(np.arccos(np.clip(to @ leaving / lengths, -1, 1)))) if lengths > 1e-9 else 90.0
        # Out of sight since: where they would be by now.
        gap = path[-1] + run * (last - seen[-1]) - at
        miss = float(np.linalg.norm(gap + ahead * (run - arriving), axis=1).min())
        rows.append((angle, miss, float(np.linalg.norm(gap))))
    return mates, np.array(rows)


def design(x: np.ndarray, settings: ReceiverSettings = ReceiverSettings()) -> np.ndarray:
    """``candidate_features`` as the model takes them."""
    x = np.asarray(x, float).reshape(-1, 3)
    return np.column_stack([np.minimum(x[:, 0], settings.max_angle) / settings.max_angle, np.log1p(x[:, 1]),
                            np.log1p(x[:, 2])])


def predict_receiver(contact: int, passer: Key, people: Mapping[Key, PersonPath], observations: BallObservations,
                     next_touch: int | None = None, model: ReceiverModel | None = None,
                     settings: ReceiverSettings = ReceiverSettings(),
                     faint: BallObservations | None = None) -> ReceiverPrediction | None:
    """Everyone's chance of being whom ``passer`` played the ball to at frame
    ``contact``. ``people``: everyone, the passer and opponents included, by
    any key. ``None`` when the flight says nothing. ``faint``: the ball where
    it was seen only faintly too (``passes.faint``), for a flight that cannot be
    followed without. It never says who the ball came to: at a player's feet it
    is too often the foot."""
    flight = watch_flight(observations, contact, next_touch, settings)
    found = candidate_features(flight, passer, people, observations, settings)
    if found is None:
        again = predict_receiver(contact, passer, people, faint, next_touch, model, settings) if faint is not None else None
        return None if again is None else replace(again, reached=None, faint=True)
    keys, x = found
    p = (model or default_receiver_model()).probabilities(design(x, settings))
    order = np.argsort(-p[:-1], kind="stable")
    reached = None
    if flight.ended == "touch":
        near = {k: path.boxes[f] for k, path in people.items()
                if (f := min(path.boxes, key=lambda g: abs(g - flight.end), default=None)) is not None
                and abs(f - flight.end) <= 2}
        reached, distance = nearest_to(flight.points[-1], near)
        if distance > settings.reach:
            reached = None
    return ReceiverPrediction(
        flight=flight, nobody=float(p[-1]), reached=reached,
        candidates=tuple(ReceiverCandidate(keys[i], float(p[i]), *(float(v) for v in x[i])) for i in order))

"""Whom a pass was for, on SoccerNet GSR (``evaluation pass-receiver``).

**The passes.** GSR has no pass annotations, but it has every player's track
and team, and the ball, in every frame. A player *has* the ball while it is at
their feet and it changes its way there (or stays); the ball leaving one
player and coming to the next one is a pass, when both are of one team
(``annotated_passes``). Against the hand-labelled contacts of three ``valid``
clips the short ones were right; past ``MAX_FLIGHT`` frames a touch in between
is often missed, so longer ones are left out. What this leaves out, and so is
not measured: long balls, headers, and passes that did not arrive (nobody
knows whom those were for).

**The question.** At the moment of the pass, with the first ``seen`` frames of
the ball's flight (all of it: up to the reception), how often is the model's
first choice the one who got the ball? The annotated boxes, teams and ball are
used, with the camera's motion from the annotated pitch positions, so this is
the receiver model alone; ``--pipeline`` measures the scan's own passes, from
the detector's people and ball (cached clips of ``valid``).

``--fit`` fits the model on ``train`` (three other matches) and saves it.
"""

from __future__ import annotations

import json
import sys
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np

from ..passes.receiver import (
    FEATURES,
    MODEL_PATH,
    PersonPath,
    ReceiverModel,
    ReceiverSettings,
    candidate_features,
    default_receiver_model,
    design,
    fit_receiver_model,
    watch_flight,
)
from ..passes.trajectory import BallObservations
from .soccernet_gsr import DEFAULT_GSR, SPLITS, GsrSplit, read_sequence

#: Frames of the flight seen (``None``: all of it).
SEEN = (5, 10, 20, None)
#: Frames from release to reception (at 25 fps).
MIN_FLIGHT, MAX_FLIGHT = 4, 60
#: At someone's feet: this near the lower fifth of their box (body heights).
AT_FEET = 0.12
#: A run at the feet of someone shorter than ``LONG_RUN`` frames counts when
#: the ball's velocity over the pitch changes by this much (m/s): otherwise
#: it only went by in front of them.
LONG_RUN, TURN_M_S = 8, 3.0
#: Frames the ball may be away from someone's feet and still be theirs.
RUN_GAP = 8


@dataclass(frozen=True)
class AnnotatedPass:
    clip: str
    passer: int
    receiver: int
    release: int
    reception: int


@dataclass
class AnnotatedClip:
    name: str
    observations: BallObservations
    people: dict[int, PersonPath]
    #: Every change of possession: the passes, and balls won by the others.
    passes: list[AnnotatedPass]


def _homography(image: np.ndarray, pitch: np.ndarray) -> np.ndarray:
    def scaled(p):
        centre = p.mean(axis=0)
        k = np.sqrt(2) / max(float(np.linalg.norm(p - centre, axis=1).mean()), 1e-9)
        return np.array([[k, 0, -k * centre[0]], [0, k, -k * centre[1]], [0, 0, 1]]), (p - centre) * k

    (ta, a), (tb, b) = scaled(image), scaled(pitch)
    rows = np.zeros((2 * len(a), 9))
    rows[0::2, 0:2], rows[0::2, 2], rows[0::2, 6:8], rows[0::2, 8] = a, 1, -b[:, :1] * a, -b[:, 0]
    rows[1::2, 3:5], rows[1::2, 5], rows[1::2, 6:8], rows[1::2, 8] = a, 1, -b[:, 1:] * a, -b[:, 1]
    h = np.linalg.svd(rows)[2][-1].reshape(3, 3)
    return np.linalg.inv(tb) @ h @ ta


def _mapped(h: np.ndarray, p) -> np.ndarray:
    q = np.column_stack([np.atleast_2d(p), np.ones(len(np.atleast_2d(p)))]) @ h.T
    return q[:, :2] / q[:, 2:]


def _affine(h: np.ndarray, width: int, height: int) -> np.ndarray:
    x, y = np.meshgrid(np.linspace(0, width, 6), np.linspace(height * 0.2, height, 5))
    p = np.column_stack([x.ravel(), y.ravel()])
    return np.linalg.lstsq(np.column_stack([p, np.ones(len(p))]), _mapped(h, p), rcond=None)[0].T


def _possession(frames, ball: np.ndarray) -> np.ndarray:
    owner = np.full(len(frames), -1)
    for f, people in enumerate(frames):
        if not np.isfinite(ball[f, 0]) or not people:
            continue
        b = np.array([p.as_list() for p in people])
        h = np.maximum(b[:, 3] - b[:, 1], 20)
        dx = np.maximum(np.maximum(b[:, 0] - ball[f, 0], ball[f, 0] - b[:, 2]), 0)
        dy = np.maximum(np.maximum(b[:, 1] + 0.8 * h - ball[f, 1], ball[f, 1] - b[:, 3] - 0.05 * h), 0)
        d = np.hypot(dx, dy) / h
        k = int(np.argmin(d))
        if d[k] < AT_FEET:
            owner[f] = people[k].track_id
    return owner


def _runs(owner: np.ndarray) -> list[tuple[int, int, int]]:
    out, f = [], 0
    while f < len(owner):
        if owner[f] < 0:
            f += 1
            continue
        g = last = f
        while g + 1 < len(owner) and (owner[g + 1] == owner[f] or (owner[g + 1] < 0 and g - last < RUN_GAP)):
            g += 1
            if owner[g] == owner[f]:
                last = g
        if last > f:
            out.append((int(owner[f]), f, last))
        f = last + 1
    return out


def read_clip(folder: Path) -> AnnotatedClip:
    sequence = read_sequence(folder)
    n = max(f.index for f in sequence) + 1
    observations = BallObservations.empty(n)
    players: list[list] = [[] for _ in range(n)]
    homographies: list[np.ndarray | None] = [None] * n
    boxes: dict[int, dict[int, tuple]] = {}
    votes: dict[int, list[str]] = {}
    for frame in sequence:
        f = frame.index
        placed = [b for b in frame.boxes if b.pitch is not None]
        if len(placed) >= 5:
            homographies[f] = _homography(np.array([((b.x_min + b.x_max) / 2, b.y_max) for b in placed]),
                                          np.array([b.pitch for b in placed]))
        for b in frame.boxes:
            if b.class_name == "ball":
                observations.positions[f] = (b.x_min + b.x_max) / 2, (b.y_min + b.y_max) / 2
                observations.sizes[f] = (b.x_max - b.x_min + b.y_max - b.y_min) / 2
            elif b.class_name in ("player", "goalkeeper") and b.track_id is not None:
                players[f].append(b)
                boxes.setdefault(b.track_id, {})[f] = tuple(b.as_list())
                votes.setdefault(b.track_id, []).append(b.team or "")
    width, height = sequence[0].width, sequence[0].height
    for f in range(1, n):
        if homographies[f] is not None and homographies[f - 1] is not None:
            observations.warps[f] = _affine(np.linalg.inv(homographies[f]) @ homographies[f - 1], width, height)
    teams = {k: {"left": 0, "right": 1}.get(max(set(v), key=v.count)) for k, v in votes.items()}
    people = {k: PersonPath(v, teams[k]) for k, v in boxes.items()}

    def velocity(first: int, last: int) -> np.ndarray | None:
        """The ball's over the pitch, taken as on the ground (m/s)."""
        t, p = [], []
        for f in range(max(first, 0), min(last, n - 1) + 1):
            if homographies[f] is not None and np.isfinite(observations.positions[f, 0]):
                t.append(f / observations.fps)
                p.append(_mapped(homographies[f], observations.positions[f] + [0, observations.sizes[f] / 2])[0])
        return np.polyfit(np.array(t) - np.mean(t), np.array(p), 1)[0] if len(t) >= 3 else None

    held: list[tuple[int, int, int]] = []
    for key, first, last in _runs(_possession(players, observations.positions)):
        before, after = velocity(first - 6, first), velocity(last, last + 6)
        if before is None and after is None:
            continue
        change = np.linalg.norm((after if after is not None else 0) - (before if before is not None else 0))
        if change < TURN_M_S and last - first < LONG_RUN:
            continue
        held.append((key, held.pop()[1] if held and held[-1][0] == key else first, last))
    passes = [AnnotatedPass(folder.name, a, b, left, came) for (a, _, left), (b, came, _) in zip(held, held[1:])
              if MIN_FLIGHT <= came - left <= MAX_FLIGHT]
    return AnnotatedClip(folder.name, observations, people, passes)


def read_split(split: str, root: Path = DEFAULT_GSR, workers: int = 4) -> list[AnnotatedClip]:
    with ProcessPoolExecutor(workers) as pool:
        return list(pool.map(read_clip, GsrSplit(root, split).sequences()))


def samples(clips: list[AnnotatedClip], seen: int | None, settings: ReceiverSettings = ReceiverSettings(),
            min_flight: int = 0) -> list[tuple[np.ndarray, int | None, np.ndarray]]:
    """For each pass between team-mates: ``(N, 3)`` raw features, the
    receiver's row (``None``: not in view), and each one's distance from the
    passer (body heights)."""
    out = []
    for clip in clips:
        for p in clip.passes:
            if clip.people[p.passer].team != clip.people[p.receiver].team or p.reception - p.release < min_flight:
                continue
            s = settings if seen is None else replace(settings, max_frames=min(seen, p.reception - p.release))
            flight = watch_flight(clip.observations, p.release, p.reception, s)
            found = candidate_features(flight, p.passer, clip.people, clip.observations, s)
            if found is None:
                continue
            keys, x = found
            feet = {k: np.array([(b[0] + b[2]) / 2, b[3]]) for k in (*keys, p.passer)
                    for b in (clip.people[k].boxes[p.release],)}
            away = np.array([np.linalg.norm(feet[k] - feet[p.passer]) for k in keys])
            out.append((x, keys.index(p.receiver) if p.receiver in keys else None, away))
    return out


def score(model: ReceiverModel, groups, settings: ReceiverSettings = ReceiverSettings()) -> dict:
    first, second, loss, sure, right = [], [], [], [], []
    base = {"nearest_to_passer": [], "nearest_to_direction": []}
    for x, y, away in groups:
        p = model.probabilities(design(x, settings))
        want = len(x) if y is None else y
        order = np.argsort(-p, kind="stable")
        first.append(order[0] == want)
        second.append(want in order[:2])
        loss.append(-np.log(p[want] + 1e-12))
        sure.append(p.max())
        base["nearest_to_passer"].append(int(np.argmin(away)) == want)
        base["nearest_to_direction"].append(int(np.argmin(x[:, 0])) == want)
    sure, right = np.array(sure), np.array(first)
    bins = []
    for low, high in ((0, 0.5), (0.5, 0.7), (0.7, 0.9), (0.9, 1.01)):
        inside = (sure >= low) & (sure < high)
        if inside.any():
            bins.append({"said": round(float(sure[inside].mean()), 3), "right": round(float(right[inside].mean()), 3),
                         "n": int(inside.sum())})
    return {"n": len(groups), "first": round(float(np.mean(first)), 3), "first_two": round(float(np.mean(second)), 3),
            "log_loss": round(float(np.mean(loss)), 3), "not_in_view": sum(y is None for _, y, _ in groups),
            **{k: round(float(np.mean(v)), 3) for k, v in base.items()}, "calibration": bins}


def add_arguments(parser) -> None:
    parser.add_argument("--split", choices=SPLITS, default="valid")
    parser.add_argument("--fit", action="store_true", help="Fit the model on train first, and save it.")
    parser.add_argument("--l2", type=float, default=1.0)
    parser.add_argument("--pipeline", action="store_true",
                        help="Measure the scan's own passes on the cached valid clips instead.")
    parser.add_argument("--report", type=Path, default=None)


def run(args) -> int:
    settings = ReceiverSettings()
    if args.pipeline:
        from .pass_pipeline_benchmark import measure

        report = measure()
    else:
        if args.fit:
            train = read_split("train")
            groups = [(design(x, settings), y) for seen in SEEN for x, y, _ in samples(train, seen, settings)]
            model = fit_receiver_model(groups, args.l2, {"dataset": "soccernet-gsr", "split": "train",
                                                         "seen": [s for s in SEEN], "passes": len(groups) // len(SEEN)})
            MODEL_PATH.write_bytes((json.dumps(model.to_json(), indent=1) + "\n").encode("utf-8"))
            print(f"Fitted: {dict(zip(FEATURES, model.weights.round(2)))}, nobody {model.nobody:.2f}", file=sys.stderr)
        model = default_receiver_model()
        clips = read_split(args.split)
        report = {"split": args.split, "seen": {}}
        for seen in SEEN:
            name = "all" if seen is None else str(seen)
            report["seen"][name] = score(model, samples(clips, seen, settings), settings)
            if seen is not None:
                report["seen"][f"{name}, flights of a second or more"] = score(
                    model, samples(clips, seen, settings, 25), settings)
    text = json.dumps(report, indent=1)
    if args.report is not None:
        args.report.parent.mkdir(parents=True, exist_ok=True)
        args.report.write_bytes(text.encode("utf-8"))
    print(text)
    return 0

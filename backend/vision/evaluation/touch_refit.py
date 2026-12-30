"""The touch model fitted on whole matches (``evaluation pass-reliability fit``).

The model says how likely a break in the ball's path is a player's touch
(``passes.scoring``). It was fitted on 96 breaks of three clips. SN-PCBAS-2026
labels every action on the ball of whole matches, so windows of its training
matches, searched once (``pass-reliability run --split train``), give many times
as many, from other competitions, teams and cameras.

**A break is a touch** when a labelled action pairs with it, one to one, within
``NEAR`` frames, and is none when the frame shows the live wide view and nothing
pairs with it. The dataset labels a dribble once, when it starts, not at every
touch of it, so the model learns to rate the touches in the middle of one low.
For finding passes that is what is wanted: they start none.

**What decides** is not how well single breaks are told apart but the passes that
come out, so each model is scored by them (``score_window``), decided anew from
what the networks saw (:func:`decide_again`), on matches it was not fitted on:
each training match by a model of the others. The validation matches are for the
end, once.
"""

from __future__ import annotations

import json
from collections import Counter
from collections.abc import Mapping, Sequence
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from ..passes.interaction import PersonPose
from ..passes.models import ScanChunk
from ..passes.pipeline import Evidence, ScanSettings, _search, observations_of
from ..passes.refine import FrameModel
from ..passes.scoring import (
    ALONE_FEATURES,
    MODEL_PATH,
    TouchModel,
    default_model,
    feature_vector,
    fit_model,
    model_key,
    model_names,
    spotter_features,
)
from ..passes.touches import find_touches
from .pass_reliability_benchmark import IN_VIEW, NEAR, Window, _paths, load_evidence, pair, score_window
from .pcbas import FPS, Match, read_match

FEATURES = model_names(True, True)


class _Kept:
    """What was seen of a stretch, given to the search in place of looking
    (``passes.eyes.Eyes``). A frame not looked at then has nobody in it."""

    player_detector = estimator = object()
    fps = FPS

    def __init__(self, evidence: Evidence) -> None:
        self.evidence = evidence
        self.source = self

    def pts(self, frame: int) -> int:
        return frame

    def time_s(self, frame: int) -> float:
        return frame / FPS

    def ball(self, *_: object):
        return self.evidence.track

    def people(self, frames: Sequence[int], *_: object) -> dict[int, list[PersonPose]]:
        first, kept = self.evidence.first_frame, self.evidence.people
        return {f: kept[f - first] for f in frames if f - first in kept}


def decide_again(evidence: Sequence[Evidence], first: int, last: int, model: TouchModel | None = None,
                 frame_model: FrameModel | None = None, settings: ScanSettings = ScanSettings()) -> ScanChunk:
    """What the scan would have made of all it saw with these models."""
    touches, passes = [], []
    for e in evidence:
        end = e.track.last_frame_index
        seen = None if e.spotter is None else e.spotter
        found = _search(_Kept(e), e.first_frame, end, (first, last), [], settings, model or default_model(True, with_spotter=True),
                        lambda *_: None, seen, frame_model)
        touches += found.touches
        passes += found.passes or []
    return ScanChunk(first_frame_index=first, last_frame_index=last, touches=touches, passes=passes)


@dataclass(frozen=True)
class Samples:
    """The features of every break of a window and whether it is a touch, and the
    same of every touch the spotter found alone."""

    x: np.ndarray
    y: np.ndarray
    alone_x: np.ndarray
    alone_y: np.ndarray


def samples_of(evidence: Sequence[Evidence], w: Window, match: Match) -> Samples:
    settings = ScanSettings()
    rows: list[tuple[int, bool, np.ndarray]] = []
    for e in evidence:
        observations = observations_of(e.track, e.track.first_frame_index, e.track.last_frame_index, FPS)
        posed = {k: e.people[k] for k in e.posed}
        for t in find_touches(observations, posed, settings.trajectory, settings.interaction, settings.rule,
                              spotter=e.spotter, spotter_alone_min=settings.spotter_alone_min):
            alone = t.event is None
            seen = spotter_features(t.spotter)
            rows.append((e.first_frame + t.frame, alone, np.array([seen[n] for n in ALONE_FEATURES]) if alone else
                         feature_vector(t.event, t.interaction, FEATURES, t.spotter)))
    paired = pair([f for f, _, _ in rows], [a.frame for a in match.between(w.first - NEAR, w.last + NEAR)])
    kept = [(alone, x, i in paired) for i, (f, alone, x) in enumerate(rows)
            if i in paired or len(match.people(f)) >= IN_VIEW]
    breaks, lone = [k for k in kept if not k[0]], [k for k in kept if k[0]]
    return Samples(np.array([x for _, x, _ in breaks]).reshape(-1, len(FEATURES)), np.array([y for *_, y in breaks], float),
                   np.array([x for _, x, _ in lone]).reshape(-1, len(ALONE_FEATURES)), np.array([y for *_, y in lone], float))


def fitted(samples: Sequence[Samples], l2: float, provenance: dict | None = None) -> TouchModel:
    join = lambda name: np.concatenate([getattr(s, name) for s in samples])  # noqa: E731
    model = fit_model(join("x"), join("y"), FEATURES, l2, provenance)
    model.alone = fit_model(join("alone_x"), join("alone_y"), ALONE_FEATURES, l2, provenance)
    return model


def loss_of(model: TouchModel, s: Samples) -> tuple[float, int]:
    """The log loss summed over a window's breaks and lone touches, and how many."""
    total = 0.0
    for m, x, y in ((model, s.x, s.y), (model.alone, s.alone_x, s.alone_y)):
        if len(y):
            p = m.probability(x).clip(1e-6, 1 - 1e-6)
            total -= float((y * np.log(p) + (1 - y) * np.log(1 - p)).sum())
    return total, len(s.y) + len(s.alone_y)


def _load(job: tuple[Path, Window, str]) -> Samples:
    cache, w, split = job
    return samples_of(load_evidence(_paths(cache, w)[1]), w, read_match(split, w.match, cache=cache))


#: A pass is shown from this confidence, and how far away counts against it
#: (``picked_of``): what is tried of each.
THRESHOLDS = (0.2, 0.25, 0.3, 0.35, 0.4, 0.45, 0.5)
PICKS = (0.01, 0.5, 0.75, 1.0, 1.5, 2.0, 3.0)


def _score(job: tuple[Path, Window, str, dict | None]) -> dict:
    """The window's score at every threshold and every way to pick."""
    cache, w, split, model = job
    chunk = decide_again(load_evidence(_paths(cache, w)[1]), w.first, w.last, TouchModel.from_json(model) if model else None)
    match = read_match(split, w.match, cache=cache)
    return {(t, p): score_window(w, shown_from(chunk, t), match, p)["counts"] for t in THRESHOLDS for p in PICKS}


def shown_from(chunk: ScanChunk, threshold: float) -> ScanChunk:
    return chunk.model_copy(update={"touches": [t.model_copy(update={
        "shown": t.confidence >= threshold, "likely_pass": (t.pass_confidence or 0.0) >= threshold}) for t in chunk.touches]})


def score_models(cache: Path, split: str, windows: Sequence[Window], models: Mapping[str, dict | None],
                 workers: int = 5) -> dict[tuple[float, float], Counter]:
    """Every window decided again by its match's model (``None``: the one in
    use), and scored."""
    out: dict[tuple[float, float], Counter] = {}
    with ProcessPoolExecutor(workers) as pool:
        for scored in pool.map(_score, [(cache, w, split, models[w.match]) for w in windows]):
            for key, counts in scored.items():
                out.setdefault(key, Counter()).update(counts)
    return out


def table(scored: Mapping[tuple[float, float], Counter]) -> str:
    lines = ["    shown from   found       made up     picked right, by the seconds distance is weighed with "
             + " ".join(f"{p:>5g}" for p in PICKS)]
    for t in THRESHOLDS:
        c = scored[t, PICKS[0]]
        lines.append(f"    {t:<12g} {c['found'] / c['labelled']:<11.0%} {c['shown: nothing labelled'] / max(c['shown'], 1):<11.0%} "
                     + " " * 57 + " ".join(f"{scored[t, p]['picked right'] / c['meant']:>5.0%}" for p in PICKS))
    return "\n".join(lines)


def fit(cache: Path, split: str, windows: Sequence[Window], l2: Sequence[float] = (1.0, 3.0, 10.0),
        workers: int = 5) -> tuple[TouchModel, dict]:
    """The model of all the windows, its strength chosen on matches held out,
    and what each did there."""
    windows = [w for w in windows if _paths(cache, w)[0].is_file()]
    with ProcessPoolExecutor(workers) as pool:
        data = list(pool.map(_load, [(cache, w, split) for w in windows]))
    names = sorted({w.match for w in windows})
    print(f"{len(windows)} windows of {len(names)} matches: {sum(len(s.y) for s in data)} breaks, {int(sum(s.y.sum() for s in data))} of them "
          f"touches; {sum(len(s.alone_y) for s in data)} seen by the spotter alone, {int(sum(s.alone_y.sum() for s in data))} of them touches", flush=True)
    before = score_models(cache, split, windows, {n: None for n in names}, workers)
    print("  the model in use:\n" + table(before), flush=True)
    losses, held = {}, {}
    for strength in l2:
        held[strength] = {n: fitted([s for w, s in zip(windows, data) if w.match != n], strength) for n in names}
        each = [loss_of(held[strength][w.match], s) for w, s in zip(windows, data)]
        losses[strength] = sum(v for v, _ in each) / sum(n for _, n in each)
    best = min(losses, key=losses.get)
    print(f"  loss on matches held out, by strength: { {k: round(v, 3) for k, v in losses.items()} }", flush=True)
    after = score_models(cache, split, windows, {n: m.to_json() for n, m in held[best].items()}, workers)
    print(f"  fitted, strength {best:g}, each match by a model of the others:\n" + table(after), flush=True)
    model = fitted(data, best, {"dataset": "SN-PCBAS-2026", "split": split, "matches": names, "windows": len(windows)})
    flat = lambda scored: [{"shown_from": t, "pick_s": p, **c} for (t, p), c in scored.items()]  # noqa: E731
    return model, {"strength": best, "losses": losses, "before": flat(before), "after": flat(after)}


def _again(job: tuple[Path, Window]) -> dict:
    cache, w = job
    return decide_again(load_evidence(_paths(cache, w)[1]), w.first, w.last).model_dump(mode="json")


def decide_all_again(cache: Path, windows: Sequence[Window], workers: int = 5) -> None:
    """Every searched window decided by the models now in use, and saved; what
    the search itself had found stays under ``before``."""
    windows = [w for w in windows if _paths(cache, w)[0].is_file()]
    with ProcessPoolExecutor(workers) as pool:
        for w, chunk in zip(windows, pool.map(_again, [(cache, w) for w in windows])):
            path = _paths(cache, w)[0]
            saved = json.loads(path.read_text(encoding="utf-8"))
            path.write_bytes(json.dumps({**saved, "before": saved.get("before", saved["chunk"]), "chunk": chunk}).encode("utf-8"))


def save(model: TouchModel, path: Path = MODEL_PATH) -> None:
    data = json.loads(path.read_text(encoding="utf-8"))
    data[model_key(True, True)] = model.to_json()
    path.write_bytes(json.dumps(data, indent=2).encode("utf-8"))

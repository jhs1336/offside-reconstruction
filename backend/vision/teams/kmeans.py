"""K-means clustering into two groups, with optional fixed members.

A plain, deterministic k-means (Lloyd's iterations from k-means++ starts,
the best of several restarts by weighted inertia), with two additions for
teams:

- **weights**: a point can count for more than one (a track seen in many
  frames, say);
- **fixed members**: points whose cluster is given (the user put that
  person in that team). They keep their cluster in every iteration and
  pull its centre towards their colours, so a correction also guides the
  people it did not name;
- **a start**: each point's earlier cluster, when redoing a clustering.
  Lloyd's iterations then start from those clusters (with the fixed
  members moved), once. Restarts would not do: with one person moved by
  hand, the best clustering is often the old one with the two cluster
  numbers swapped, which honours the correction but undoes it in effect.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class KMeansResult:
    #: ``(N,)`` cluster of each point, 0 to ``k - 1``.
    labels: np.ndarray
    #: ``(k, D)`` cluster centres (weighted means of their members).
    centres: np.ndarray
    #: Weighted sum of squared distances to the own centre.
    inertia: float
    iterations: int


def squared_distances(x: np.ndarray, centres: np.ndarray) -> np.ndarray:
    """``(N, k)`` squared Euclidean distances."""
    return np.clip(((x[:, None, :] - centres[None, :, :]) ** 2).sum(-1), 0.0, None)


def kmeans(x: np.ndarray, k: int = 2, weights: np.ndarray | None = None, fixed: np.ndarray | None = None,
           restarts: int = 8, seed: int = 0, max_iter: int = 100, start: np.ndarray | None = None) -> KMeansResult:
    """Cluster ``x`` (``N, D``) into ``k`` groups. ``fixed`` holds each
    point's given cluster, or -1 where it is free; ``start`` each point's
    earlier cluster, or -1. Needs at least ``k`` points; the result does
    not depend on anything but the inputs and ``seed``."""
    x = np.asarray(x, np.float64)
    n = len(x)
    if n < k:
        raise ValueError(f"Need at least {k} points to make {k} clusters, not {n}.")
    w = np.ones(n) if weights is None else np.asarray(weights, np.float64)
    fixed = np.full(n, -1, np.int64) if fixed is None else np.asarray(fixed, np.int64)
    if start is not None:
        begin = np.where(fixed >= 0, fixed, np.asarray(start, np.int64))
        if all((begin == c).any() for c in range(k)):
            centres = np.array([np.average(x[begin == c], axis=0, weights=w[begin == c]) for c in range(k)])
            return _lloyd(x, w, fixed, centres, max_iter)
    given = [c for c in range(k) if (fixed == c).any()]
    rng = np.random.default_rng(seed)
    # With every cluster given, its members decide the start; no restarts.
    tries = 1 if len(given) == k else max(1, restarts)
    best: KMeansResult | None = None
    for _ in range(tries):
        result = _lloyd(x, w, fixed, _start(x, w, fixed, k, rng), max_iter)
        if best is None or result.inertia < best.inertia - 1e-12:
            best = result
    assert best is not None
    return best


def _start(x: np.ndarray, w: np.ndarray, fixed: np.ndarray, k: int, rng: np.random.Generator) -> np.ndarray:
    """k-means++ starting centres; a cluster with given members starts at
    their mean."""
    centres: list[np.ndarray | None] = [None] * k
    for c in range(k):
        members = fixed == c
        if members.any():
            centres[c] = np.average(x[members], axis=0, weights=w[members])
    for c in range(k):
        if centres[c] is not None:
            continue
        chosen = [v for v in centres if v is not None]
        if not chosen:
            p = w / w.sum()
        else:
            d = squared_distances(x, np.array(chosen)).min(1) * w
            p = d / d.sum() if d.sum() > 0 else w / w.sum()
        centres[c] = x[rng.choice(len(x), p=p)]
    return np.array(centres)


def _lloyd(x: np.ndarray, w: np.ndarray, fixed: np.ndarray, centres: np.ndarray, max_iter: int) -> KMeansResult:
    k = len(centres)
    labels = np.full(len(x), -1, np.int64)
    pinned = fixed >= 0
    iterations = 0
    for iterations in range(1, max_iter + 1):
        new = np.where(pinned, fixed, squared_distances(x, centres).argmin(1))
        for c in range(k):
            if not (new == c).any() and not pinned.all():
                # An empty cluster restarts at the free point farthest from its centre.
                d = squared_distances(x, centres)[np.arange(len(x)), new]
                d[pinned] = -1
                new[int(np.argmax(d))] = c
        if np.array_equal(new, labels):
            break
        labels = new
        centres = np.array([np.average(x[labels == c], axis=0, weights=w[labels == c]) if (labels == c).any()
                            else centres[c] for c in range(k)])
    d = squared_distances(x, centres)[np.arange(len(x)), labels]
    return KMeansResult(labels, centres, float((d * w).sum()), iterations)

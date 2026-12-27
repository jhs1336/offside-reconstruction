"""Which team someone looks like, learnt from the clip itself.

Clothing colour (``colours``) tells most players' teams apart, but not
someone half hidden, small, or in another light than the rest of their
team. The tracker already has an appearance embedding of every person in
every other frame (``tracking.appearance``), which sees more than the
colours: the whole crop, its pattern and its shading.

The embedding was trained to tell people apart, not teams, and no two
matches have the same kits, so there is nothing to look a team up in.
Instead the clip teaches it: the observations whose colours are surest
(``own_examples``: the clearer half of each team's, nobody hidden) are the
examples, and a linear discriminant learns from them what the two teams
look like here (``appearance_lean``). It then judges everyone, also those the
colours were unsure of.

Nobody is judged by a classifier that has seen them: the tracks are split
into ``folds`` groups, and each group is judged by what the others taught.
Otherwise a player whose colours were taken wrongly all through would be
learnt by heart, and confirmed.

Measured in docs/experiments/team-classification.md.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class AppearanceSettings:
    #: The surest share of each team's clear observations are examples, if
    #: their colour lean (0 to 1) reaches ``min_lean``.
    share: float = 0.5
    min_lean: float = 0.3
    #: Examples are hidden at most this much behind another person.
    max_covered: float = 0.1
    folds: int = 5
    #: How far the covariance is drawn towards a round one.
    shrink: float = 0.2
    #: Fewer examples of a team than this: nothing is learnt.
    min_examples: int = 20
    #: A lean of 1 is a typical example of its team; more than this counts
    #: as this.
    max_lean: float = 2.0
    #: What a lean of 1 adds to the colours' lean.
    weight: float = 0.5


DEFAULT_APPEARANCE = AppearanceSettings()


def own_examples(lean: np.ndarray, clear: np.ndarray, settings: AppearanceSettings = DEFAULT_APPEARANCE) -> np.ndarray:
    """The team (0, 1, or -1 for none) of each observation that teaches.
    ``lean``: the colours', positive for team 0. ``clear``: a player, seen well."""
    out = np.full(len(lean), -1, np.int64)
    strength = np.abs(lean)
    usable = clear & (strength >= settings.min_lean)
    for team, side in ((0, lean > 0), (1, lean < 0)):
        rows = np.flatnonzero(usable & side)
        if len(rows):
            out[rows[strength[rows] >= np.quantile(strength[rows], 1 - settings.share)]] = team
    return out


def appearance_lean(embeddings: np.ndarray, known: np.ndarray, examples: np.ndarray, tracks: np.ndarray,
                    settings: AppearanceSettings = DEFAULT_APPEARANCE) -> np.ndarray:
    """How much each observation looks like team 0 (positive) or team 1:
    about 1 for a typical member, 0 where it cannot be said. ``known``: has
    an embedding; ``examples``: ``own_examples``; ``tracks``: track IDs."""
    out = np.zeros(len(embeddings))
    fold = np.asarray(tracks, np.int64) % settings.folds
    for k in range(settings.folds):
        judged = known & (fold == k)
        taught = known & (fold != k)
        a, b = taught & (examples == 0), taught & (examples == 1)
        if not judged.any() or min(a.sum(), b.sum()) < settings.min_examples:
            continue
        w, middle, reach = _discriminant(embeddings[a], embeddings[b], settings.shrink)
        out[judged] = np.clip((embeddings[judged] @ w - middle) / reach, -settings.max_lean, settings.max_lean)
    return out


def _discriminant(a: np.ndarray, b: np.ndarray, shrink: float) -> tuple[np.ndarray, float, float]:
    """Fisher's direction from ``b`` to ``a``, the point midway between the
    two on it, and half the distance between them."""
    ma, mb = a.mean(0, dtype=np.float64), b.mean(0, dtype=np.float64)
    within = np.concatenate([a - ma, b - mb])
    cov = within.T @ within / len(within)
    d = len(cov)
    cov = (1 - shrink) * cov + (shrink * np.trace(cov) / d + 1e-9) * np.eye(d)
    w = np.linalg.solve(cov, ma - mb)
    return w, float(w @ (ma + mb) / 2), max(float(w @ (ma - mb) / 2), 1e-9)

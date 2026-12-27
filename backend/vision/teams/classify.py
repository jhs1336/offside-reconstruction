"""Two teams from clothing colours: cluster, then give everyone a team.

``fit_teams`` takes one clothing-colour feature per person (or per track),
which people may shape the two kits (``usable``: confident players, not
hidden behind someone), which may be given a team from them
(``assignable``), and any teams given by hand (``fixed``). It clusters the
usable people into two groups with k-means (``kmeans``), the hand-given
members fixed in their team, then gives each assignable person the team
whose kit (cluster centre) is nearer.

Cluster numbers are arbitrary, so the teams are numbered:

- when redoing a classification (``previous`` teams given), k-means starts
  from the previous teams with the hand-given members moved, so team A
  stays team A and a correction moves only who it should;
- else by the hand-given members, when there are any (they are fixed in
  the team the user chose);
- else the larger group is team 0.

Each person's **margin** is ``(d_other - d_own) / (d_other + d_own)`` for
the distances (weighted Hellinger, ``colours``) to the two kits: 0 when
equally near both, 1 when on their own kit. A margin below
``uncertain_margin`` marks the team as uncertain, for the user to check.
When the two kits are closer than ``min_separation``, only one team is in
view (or both teams wear alike kits) and the split is not to be trusted;
``one_kit`` says so.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .kmeans import kmeans

#: ``fixed`` values: free, or put in no team by hand.
FREE = -1
NO_TEAM = -2


@dataclass(frozen=True)
class TeamSettings:
    restarts: int = 8
    seed: int = 0
    #: A team given with a margin below this is uncertain. Frame by frame on
    #: GSR ``train``, 4% of players are below 0.2, and half the errors.
    uncertain_margin: float = 0.2
    #: Kits closer than this (weighted Hellinger) are taken for one kit. On
    #: GSR ``train``, with one team in view the two clusters were at most
    #: 0.33 apart; with both teams, 95% of frames were at least 0.53.
    min_separation: float = 0.4
    #: A person farther than this from both kits gets no team (an official
    #: or goalkeeper taken for a player, or a crop of something else);
    #: ``None``: everyone assignable gets a team.
    max_distance: float | None = None


DEFAULT_TEAMS = TeamSettings()

#: Share of teams that were right in one frame, by their margin (GSR ``valid``
#: with the app's detections, without masks).
_CHANCE = ((0.0, 0.55), (0.075, 0.66), (0.15, 0.775), (0.25, 0.83), (0.4, 0.97), (0.6, 0.997))


def chance_by_margin(margin: float) -> float:
    """How likely one frame's team with this margin is right (measured)."""
    x, y = zip(*_CHANCE)
    return float(np.interp(margin, x, y))


@dataclass(frozen=True)
class TeamFit:
    #: ``(N,)`` team 0 or 1, or -1 for none.
    teams: np.ndarray
    #: ``(N, 2)`` distance (0 to 1) to each team's kit; ``nan`` without a
    #: feature or without kits.
    distances: np.ndarray
    #: ``(N,)`` see the module doc; ``nan`` without a team from the kits.
    margin: np.ndarray
    #: ``(N,)`` the team the kits alone give (nearest kit), whatever was
    #: fixed; -1 for none.
    nearest: np.ndarray
    #: ``(N,)`` whether the person shaped the kits.
    fitted: np.ndarray
    #: ``(2, D)`` the kits (cluster centres); ``None`` with too few people.
    centres: np.ndarray | None
    #: Distance between the two kits.
    separation: float | None
    one_kit: bool
    #: ``(N,)`` farther than ``max_distance`` from both kits.
    outlier: np.ndarray


def hellinger_to(features: np.ndarray, centre: np.ndarray) -> np.ndarray:
    return np.clip(np.sqrt(((features - centre) ** 2).sum(-1)) / np.sqrt(2), 0.0, 1.0)


def fit_teams(features: np.ndarray, valid: np.ndarray, usable: np.ndarray, assignable: np.ndarray,
              fixed: np.ndarray | None = None, previous: np.ndarray | None = None,
              weights: np.ndarray | None = None, settings: TeamSettings = DEFAULT_TEAMS) -> TeamFit:
    """See the module doc. ``fixed`` holds each person's team given by
    hand (0 or 1), ``NO_TEAM``, or ``FREE``; ``previous`` each person's
    earlier team (-1 for none)."""
    x = np.asarray(features, np.float64)
    n = len(x)
    valid = np.asarray(valid, bool)
    fixed = np.full(n, FREE, np.int64) if fixed is None else np.asarray(fixed, np.int64)
    w = np.ones(n) if weights is None else np.asarray(weights, np.float64)
    given = fixed >= 0
    fit = valid & ((np.asarray(usable, bool) & (fixed == FREE)) | given)
    teams = np.where(given, fixed, -1)
    nan2 = np.full((n, 2), np.nan)
    empty = np.full(n, np.nan)
    if fit.sum() < 2:
        return TeamFit(teams, nan2, empty, np.full(n, -1), fit, None, None, False, np.zeros(n, bool))

    idx = np.flatnonzero(fit)
    start = None if previous is None else np.asarray(previous, np.int64)[idx]
    result = kmeans(x[idx], 2, w[idx], np.where(given[idx], fixed[idx], -1), settings.restarts, settings.seed,
                    start=start)
    centres = result.centres
    if not given.any():
        if start is not None and (start >= 0).any():
            seen = start >= 0
            same = int((result.labels[seen] == start[seen]).sum())
            swap = int((1 - result.labels[seen] == start[seen]).sum())
            flip = swap > same
        else:
            flip = w[idx][result.labels == 1].sum() > w[idx][result.labels == 0].sum()
        if flip:
            centres = centres[::-1].copy()

    distances = np.stack([hellinger_to(x, centres[0]), hellinger_to(x, centres[1])], axis=1)
    distances[~valid] = np.nan
    nearest = np.where(valid, np.nanargmin(np.where(valid[:, None], distances, 0.0), axis=1), -1)
    separation = float(hellinger_to(centres[:1], centres[1])[0])
    both_given = (fixed == 0).any() and (fixed == 1).any()
    one_kit = separation < settings.min_separation and not both_given
    outlier = np.zeros(n, bool)
    if settings.max_distance is not None:
        outlier = valid & (np.nanmin(np.where(valid[:, None], distances, 9.0), axis=1) > settings.max_distance)
    auto = valid & np.asarray(assignable, bool) & (fixed == FREE) & ~outlier
    teams = np.where(auto, nearest, teams)
    own = np.take_along_axis(np.nan_to_num(distances, nan=0.0), np.clip(nearest, 0, 1)[:, None], 1)[:, 0]
    other = np.take_along_axis(np.nan_to_num(distances, nan=0.0), 1 - np.clip(nearest, 0, 1)[:, None], 1)[:, 0]
    with np.errstate(invalid="ignore", divide="ignore"):
        margin = np.where(valid, (other - own) / np.maximum(other + own, 1e-9), np.nan)
    return TeamFit(teams, distances, margin, nearest, fit, centres, separation, one_kit, outlier)

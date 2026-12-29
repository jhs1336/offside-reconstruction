"""From what is known of a result to a score between 0 and 1.

A score is meant to read as "how often is a result like this good enough to
rest on". Where that was measured on annotated footage, the measured share is
the score; the tables below say where each comes from
(docs/experiments/quality.md). For an error in metres there is no right or
wrong, so ``by_error`` says how much of it is too much for offside, which is a
choice, the same one everywhere.
"""

from __future__ import annotations

import numpy as np

Table = tuple[tuple[float, float], ...]


def _read(table: Table, x: float) -> float:
    xs, ys = zip(*table)
    return float(np.interp(x, xs, ys))


#: One sigma (m) along the pitch to a score. A tenth of a metre is as good as
#: one camera gets; at half a metre the 95% range is a metre either way, where
#: an answer stops telling the sides apart (``offside.doubts.COARSE_RANGE_M``).
_ERROR: Table = ((0.0, 1.0), (0.1, 0.95), (0.25, 0.8), (0.5, 0.5), (1.0, 0.25), (2.0, 0.0))

#: How often a player or goalkeeper the detector shows is one, by its score
#: (GSR valid, 15,400 detections; a box that is a little off still counts).
_DETECTED: Table = ((0.35, 0.70), (0.45, 0.75), (0.55, 0.92), (0.65, 0.975), (0.75, 0.998))
#: ... and by how much of them is hidden behind someone else.
_HIDDEN: Table = ((0.0, 0.98), (0.2, 0.97), (0.4, 0.955), (0.75, 0.88))

#: How often one of the last two opponents in view is found at all, by their
#: height as a share of the picture's (GSR valid, 2,834 of them).
_FOUND: Table = ((0.045, 0.76), (0.06, 0.967), (0.08, 0.984), (0.12, 0.99))

#: How often an automatic pitch was within 10 px everywhere (SoccerNet val and
#: test, 4,001 frames), by its own rating. A low one says little by itself: it
#: depends on the markings it was made from.
PITCH_RATED = {"high": 0.90, "medium": 0.77}
_PITCH_LOW: Table = ((2.0, 0.0), (3.5, 0.29), (6.0, 0.47), (8.0, 0.63))
#: ... and within 20 px. Beyond that it is not inexact but wrong, and the ±,
#: which is the fit's own, does not cover it.
PITCH_HOLDS = {"high": 0.95, "medium": 0.94}
_PITCH_LOW_HOLDS: Table = ((2.0, 0.03), (3.5, 0.35), (6.0, 0.60), (8.0, 0.83))
#: From the frames around it, when this one alone would not do: by the camera
#: fitted to all their lines, where those hold it ``firm`` and where they are
#: ``loose`` (GSR valid and test, 751 frames; docs/experiments/shot-lines.md);
#: and by this frame's own fit from there, as before that and with the user's
#: marks (``start``; docs/experiments/track-start.md).
PITCH_FROM_TRACK = {"firm": 0.90, "loose": 0.80, "start": 0.74}
PITCH_FROM_TRACK_HOLDS = {"firm": 0.97, "loose": 0.90, "start": 0.83}
#: One rated high or medium that the frames around it disagree with (GSR valid
#: and test, 108 frames; docs/experiments/second-opinion.md).
PITCH_APART = 0.56
PITCH_APART_HOLDS = 0.78
#: By its camera's rating.
CAMERA_RATED = {"good": 0.90, "usable": 0.77, "poor": 0.47}
#: A pitch from the user's own marks, by how they agree. Assumed.
PITCH_BY_HAND = {"good": 0.90, "fair": 0.75, "unchecked": 0.20, "poor": 0.15}
PITCH_BY_HAND_HOLDS = {"good": 0.97, "fair": 0.92, "unchecked": 0.40, "poor": 0.20}

#: A body's own quality (``reconstruction.confidence.quality``), whose grades
#: start at 0.45 and 0.7, on this scale. Assumed.
_BODY: Table = ((0.0, 0.0), (0.2, 0.25), (0.45, 0.5), (0.7, 0.75), (1.0, 1.0))
#: Measured where they stand: how far a body reaches from there is not known.
NO_BODY = 0.40
#: Someone's landmarks, by how clearly they are theirs. Assumed.
LANDMARKS = {"clear": 0.95, "crowded": 0.75, "sparse": 0.50, "doubtful": 0.30}
#: Where the visible pitch lands in the picture under a followed camera (one
#: sigma, px at 960 wide). Assumed.
_CAMERA_PX: Table = ((1.0, 0.95), (2.5, 0.85), (5.0, 0.7), (10.0, 0.5), (30.0, 0.1))

#: How much of what is wrong gets past a user who looked at it and said that it
#: is right. Assumed.
LOOK_MISSES = 0.1
#: A pitch that goes past lines or corners the user placed. Assumed.
PITCH_MISSES_MARKS = 0.40
#: From this chance on, nobody has to be asked about it.
SURE = 0.90
#: The best frame of a found pass is within one of the labelled contact 97% of
#: the time, and exactly it 65%: one frame is a few centimetres.
MOMENT_FOUND = 0.90
#: A frame chosen by hand that nothing confirms. Assumed.
MOMENT_BY_HAND = 0.60
#: How often no defending player but the goalkeeper was out of the picture and
#: nearer the goal than the line, by the share in view of the pitch behind it
#: (GSR valid and test, 8,895 frames). At least that often: only those the camera
#: showed within two seconds are known of.
_NONE_UNSEEN: Table = ((0.05, 0.56), (0.17, 0.665), (0.37, 0.85), (0.62, 0.974), (0.87, 0.988))
#: A body that does not fit the picture still has the part that counts about
#: where it is. Assumed.
BODY_MISFIT = 0.70


#: An attacker this far from the line (m) counts half as much as one on it.
HALF_AT_M = 2.0


def by_error(sigma_m: float) -> float:
    return _read(_ERROR, abs(sigma_m)) if np.isfinite(sigma_m) else 0.0


def detected(score: float) -> float:
    return _read(_DETECTED, score)


def in_view(hidden: float) -> float:
    return _read(_HIDDEN, hidden)


def body(quality: float) -> float:
    return _read(_BODY, quality)


def camera_px(sigma_px: float) -> float:
    return _read(_CAMERA_PX, sigma_px)


def found(height_share: float) -> float:
    return _read(_FOUND, height_share)


def pitch(rating: str, markings: int | None) -> tuple[float, float]:
    """How often an automatic pitch like this is exact, and how often it is
    the right pitch at all."""
    if rating in PITCH_RATED:
        return PITCH_RATED[rating], PITCH_HOLDS[rating]
    seen = 5.0 if markings is None else markings
    return _read(_PITCH_LOW, seen), _read(_PITCH_LOW_HOLDS, seen)


def none_unseen(share_in_view: float) -> float:
    return _read(_NONE_UNSEEN, share_in_view)


def looked(right: float, confirmed: bool) -> float:
    """The chance that something is right, once the user has said so."""
    return 1 - (1 - right) * LOOK_MISSES if confirmed else right


def nearness(margin_m: float) -> float:
    """How much an attacker this far from the line counts: 0.8 at a metre, a
    fifth at four, next to nothing at fifteen. How fast it falls is a choice."""
    return 1 / (1 + (margin_m / HALF_AT_M) ** 2)


def another_moment(chance: float) -> float:
    """A frame chosen by hand when the ball is touched at another one near it,
    with this chance."""
    return MOMENT_BY_HAND * (1 - chance) + 0.2 * chance

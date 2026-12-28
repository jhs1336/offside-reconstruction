"""The ball's path, chosen over the whole clip.

``tracker.BallTracker`` decides every frame as it comes, so a wrong choice at
a kick (a sock, a head, a line) is smoothed later but never taken back. Here
many paths are followed at once and the best one is chosen when all the
frames have been seen, so what comes after a kick decides what happened at it.

A path is a run of candidates joined by the motion filter (``kalman``: the
ball's own velocity, the camera's motion taken out). Its score adds up, frame
by frame:

- **a candidate**: ``score_weight`` times the logit of the detector's score
  (a strong candidate is worth having, a weak one costs), plus ``bias``, plus
  the log-likelihood of its place given the path so far. The place is judged
  twice, as the next step of the same motion and as a **kick** (the velocity
  may have changed by ``kick_velocity_std``; costs ``kick_cost``), and the
  better of the two is taken. One that **moves** gets ``moving_bonus`` more:
  what looks like a ball and is not (a sock, a head, a line) stays where it is
  or goes at a run, so a weak candidate that goes on with a fast, steady motion
  is very likely the ball. That is how a ball is seen just after it is kicked
  or headed: faintly, frame after frame;
- **no candidate**: ``miss_cost``. A weak candidate where the ball should be
  therefore beats a gap, and a gap beats a weak candidate far from it;
- **starting and ending** a path: ``start_cost`` and nothing. Between paths
  the ball is nowhere, which is free: a path has to earn its place.

This is multiple-hypothesis tracking for a single target: of the paths that
end on one candidate only the best ``per_candidate`` go on, and of all of them
the best ``beam``. The winning path is smoothed and labelled as the tracker's
is (**detected**, **interpolated**); a path ends at its last detection, so
nothing is **predicted**, and optical flow is not used.

A point is only **marked** as a kick when the ball went where no ordinary
change of its motion takes it (``KICK_CHI2``). The path uses the kick's freedom
for every bounce and wobble, but those who read the mark (the touches, the
ball's path in 3D) take the ball to have been played there.

Measured in docs/experiments/ball-tracking.md.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np

from .kalman import Gaussian, process_noise, smooth, transition
from .tracker import TrackedPoint


#: A kick is marked when the ball is outside the 99.9% gate, and this many
#: pixels, of a ball that may accelerate by ``KICK_ACCELERATION_PX`` a frame
#: (squared) and whose speed is known to ``KICK_SPEED_STD_PX`` a frame: the
#: frame-by-frame tracker's gate, from its settings.
KICK_CHI2 = 13.8
KICK_MIN_PX = 10.0
KICK_ACCELERATION_PX = 6.0
KICK_SPEED_STD_PX = 5.0


@dataclass(frozen=True)
class PathSettings:
    """Defaults chosen on the held-out ``valid`` clips, and among settings that
    did equally well there by the balls marked by hand in the saved incidents
    (docs/experiments/ball-tracking.md). The random acceleration is far below
    the tracker's: what it had to allow for at a kick is the kick's own here."""

    acceleration_px: float = 1.0
    initial_velocity_std: float = 20.0
    detection_std_px: float = 4.0
    score_weight: float = 3.0
    bias: float = 7.0
    miss_cost: float = 0.7
    kick_cost: float = 1.0
    kick_velocity_std: float = 50.0
    start_cost: float = 16.0
    #: In full from ``moving_sizes`` of the ball's own size per frame, nothing
    #: at a quarter of that.
    moving_bonus: float = 4.0
    moving_sizes: float = 1.0
    #: A path ends after this many frames in a row without a candidate.
    max_gap_frames: int = 8
    #: Candidates below this are not looked at.
    min_score: float = 0.03
    min_detections: int = 3
    beam: int = 20
    per_candidate: int = 3

    def as_dict(self) -> dict:
        return {"method": "path", **asdict(self)}


@dataclass
class _Frame:
    """The paths alive after one frame, best first."""

    mean: np.ndarray  # (H, 4) filtered
    cov: np.ndarray  # (H, 4, 4)
    prior_mean: np.ndarray
    prior_cov: np.ndarray
    score: np.ndarray  # (H,)
    parent: np.ndarray  # (H,) index in the previous frame; -1: starts here
    candidate: np.ndarray  # (H,) index in the frame's candidates; -1: none
    kick: np.ndarray  # (H,) bool
    gap: np.ndarray  # (H,) frames since the last candidate
    transition: np.ndarray  # (4, 4)
    #: The best score with no path running after this frame, and the path
    #: that ended to give it: (frame, index), or ``None``: none ended here.
    idle: float = 0.0
    ended: tuple[int, int] | None = None


def _logit(p: np.ndarray) -> np.ndarray:
    p = np.clip(p, 1e-3, 1 - 1e-3)
    return np.log(p / (1 - p))


def _inverse(cov: np.ndarray, noise: float | np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Of ``(..., 2, 2)`` covariances plus ``noise`` on the diagonal: the
    inverses and the determinants."""
    a, b, d = cov[..., 0, 0] + noise, cov[..., 0, 1], cov[..., 1, 1] + noise
    det = a * d - b * b
    return np.stack([np.stack([d, -b], -1), np.stack([-b, a], -1)], -2) / det[..., None, None], det


class PathTracker:
    """Feed frames in order with ``step``; ``finish`` returns the points, as
    ``tracker.BallTracker`` does."""

    def __init__(self, settings: PathSettings | None = None) -> None:
        self.settings = settings or PathSettings()
        self._q = process_noise(self.settings.acceleration_px)
        self._frames: list[_Frame] = []
        self._candidates: list[np.ndarray] = []

    def step(self, candidates: np.ndarray, warp: np.ndarray | None = None, cut: bool = False, image=None) -> None:
        """One frame: its ``(N, 5)`` candidates, the camera's motion from the
        previous frame (``None``: taken as still) and whether it starts a new
        shot. ``image`` is not used."""
        s = self.settings
        c = np.asarray(candidates, float).reshape(-1, 5)
        c = c[c[:, 4] >= s.min_score]
        n = len(c)
        k = len(self._frames)
        worth = s.score_weight * _logit(c[:, 4]) + s.bias
        last = self._frames[-1] if self._frames else None
        f, b = transition(warp)
        idle, ended = (last.idle, None) if last is not None else (0.0, None)
        if last is not None and len(last.score):
            best = int(np.argmax(last.score))
            # Frames missed since only cost, so the best path to end is one that ended on a candidate.
            if last.score[best] > idle:
                idle, ended = float(last.score[best]), (k - 1, best)
        parts: list[tuple] = []  # score, parent, candidate, kick, gap, mean, cov, prior mean, prior cov
        r = s.detection_std_px ** 2
        if last is not None and len(last.score) and not cut:
            means = last.mean @ f.T + b
            covs = f @ last.cov @ f.T + self._q
            if n:
                off = c[None, :, :2] - means[:, None, :2]
                priors = np.stack([covs, covs + f @ np.diag([0.0, 0.0, 1.0, 1.0]) @ f.T * s.kick_velocity_std ** 2])
                inverse, det = _inverse(priors[:, :, :2, :2], r)
                d2 = np.einsum("hni,bhij,hnj->bhn", off, inverse, off)
                value = -0.5 * (d2 + np.log(det)[..., None]) - np.log(2 * np.pi)
                value[1] -= s.kick_cost
                branch = np.argmax(value, axis=0)
                still = last.mean[:, :2] @ f[:2, :2].T + b[:2]
                step = np.hypot(*np.moveaxis(c[None, :, :2] - still[:, None], -1, 0)) / np.maximum(c[:, 2:4].mean(axis=1), 1.0)
                moving = np.clip((step / s.moving_sizes - 0.25) / 0.75, 0.0, 1.0)
                score = last.score[:, None] + value.max(axis=0) + worth[None] + s.moving_bonus * moving
                keep = min(s.per_candidate, len(means))
                h = np.argsort(-score, axis=0, kind="stable")[:keep].ravel()
                i = np.tile(np.arange(n), keep)
                kick = branch[h, i]
                prior = priors[kick, h]
                gain = prior[:, :, :2] @ inverse[kick, h]
                cov = prior - gain @ prior[:, :2]
                since = last.gap[h] + 1.0
                loose, _ = _inverse(covs[h][:, :2, :2], r + KICK_ACCELERATION_PX ** 2 * since ** 3 / 3
                                    + (KICK_SPEED_STD_PX * since) ** 2)
                away = np.einsum("ni,nij,nj->n", off[h, i], loose, off[h, i])
                kick = (kick == 1) & (away > KICK_CHI2) & (np.hypot(*off[h, i].T) > KICK_MIN_PX)
                parts.append((score[h, i], h, i, kick, np.zeros(len(h), int),
                              means[h] + np.einsum("nij,nj->ni", gain, off[h, i]), (cov + cov.transpose(0, 2, 1)) / 2,
                              means[h], prior))
            h = np.flatnonzero(last.gap < s.max_gap_frames)
            parts.append((last.score[h] - s.miss_cost, h, np.full(len(h), -1), np.zeros(len(h), bool), last.gap[h] + 1,
                          means[h], covs[h], means[h], covs[h]))
        mean = np.column_stack([c[:, :2], np.zeros((n, 2))])
        cov = np.tile(np.diag([r, r, s.initial_velocity_std ** 2, s.initial_velocity_std ** 2]), (n, 1, 1))
        parts.append((idle + worth - s.start_cost, np.full(n, -1), np.arange(n), np.zeros(n, bool), np.zeros(n, int),
                      mean, cov, mean, cov))
        rows = [np.concatenate(column) for column in zip(*parts)]
        best = np.argsort(-rows[0], kind="stable")[:s.beam]
        score, parent, candidate, kick, gap, mean, cov, prior_mean, prior_cov = (column[best] for column in rows)
        self._candidates.append(c)
        self._frames.append(_Frame(mean=mean, cov=cov, prior_mean=prior_mean, prior_cov=prior_cov, score=score,
                                   parent=parent, candidate=candidate, kick=kick, gap=gap, transition=f, idle=idle,
                                   ended=ended))

    def finish(self) -> list[TrackedPoint]:
        """The best path's points, smoothed, with their sources."""
        s = self.settings
        paths: list[list[tuple[int, int]]] = []
        if not self._frames:
            return []
        k, node = len(self._frames) - 1, None
        end = self._frames[-1]
        if len(end.score) and end.score.max() > end.idle:
            node = int(np.argmax(end.score))
        while k >= 0:
            if node is None:
                came = self._frames[k].ended
                k, node = (k - 1, None) if came is None else came
                continue
            path = [(k, node)]
            while (parent := int(self._frames[k].parent[node])) >= 0:
                k, node = k - 1, parent
                path.append((k, node))
            paths.append(path[::-1])
            # The path starts here from the idle state this frame began with.
            k, node = (k - 1, None) if self._frames[k].ended is None else self._frames[k].ended
        out: list[TrackedPoint] = []
        for path in reversed(paths):
            seen = [j for j, (k, i) in enumerate(path) if self._frames[k].candidate[i] >= 0]
            if len(seen) < s.min_detections:
                continue
            path = path[:seen[-1] + 1]
            out += self._points(path, seen, out[-1].segment + 1 if out else 0)
        return out

    def _points(self, path: list[tuple[int, int]], seen: list[int], segment: int) -> list[TrackedPoint]:
        frames = self._frames
        filtered = [Gaussian(frames[k].mean[i], frames[k].cov[i]) for k, i in path]
        predicted = [Gaussian(frames[k].prior_mean[i], frames[k].prior_cov[i]) for k, i in path]
        states = smooth(filtered, predicted, [frames[k].transition for k, _ in path])
        points, size, confidence = [], 12.0, 0.0
        for j, ((k, i), state) in enumerate(zip(path, states)):
            chosen = int(frames[k].candidate[i])
            c = self._candidates[k][chosen] if chosen >= 0 else None
            if c is not None:
                size, confidence = float((c[2] + c[3]) / 2), float(c[4])
            before = max((x for x in seen if x <= j), default=None)
            after = min((x for x in seen if x >= j), default=None)
            points.append(TrackedPoint(
                k=k, segment=segment, source="detected" if c is not None else "interpolated", state=state, candidate=c,
                size=size, confidence=confidence, kick=bool(frames[k].kick[i]),
                frames_since_detection=j - before if before is not None else 0,
                gap_distance=min(j - before, after - j) if before is not None and after is not None else 0))
        return points

"""Detection metrics: matching, average precision, and threshold choice.

A prediction is a true positive when it overlaps an unmatched annotation of
the same class with IoU at least ``iou`` (0.5 by default), matching in
order of score within each frame, as in COCO/PASCAL VOC. Average precision
is COCO's 101-point interpolated area under the precision-recall curve.

Besides each class, ``people`` scores every person regardless of role: any
person-class prediction against any person annotation. It compares a
detector that knows roles with one that does not, on finding people at all.
For predictions matched there, ``roles`` is the confusion between the
predicted class and the annotated role.

A display threshold per class is chosen on one split by maximising F1, and
precision and recall at that threshold are then measured on another.

``offside`` counts, per frame and at the display thresholds, the errors
that break an offside decision: an official (or another non-player)
shown as a player or goalkeeper, which could become the second-last
defender; a player or goalkeeper shown as an official or other person,
which removes a defender; and a person shown twice, which can make one
defender count as two. Shown people are matched to annotated people
class-blind (IoU 0.5, by score); a shown person that is unmatched but
overlaps an already matched annotation by IoU 0.5 is a duplicate.
"""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field

import numpy as np

from ..detection.classes import PERSON_CLASSES
from ..detection.masks import iou as box_iou

PEOPLE = "people"
#: Annotated roles that must never be counted as players, and the classes
#: that count as players, for the offside errors.
NOT_PLAYERS = frozenset({"referee", "other_person"})
PLAYERS = frozenset({"player", "goalkeeper"})
#: Box-height bands, as a fraction of the frame height, for recall by size.
SIZE_BANDS: tuple[tuple[str, float, float], ...] = (
    ("small (< 5% of frame height)", 0.0, 0.05),
    ("medium (5-10%)", 0.05, 0.10),
    ("large (>= 10%)", 0.10, 10.0),
)


@dataclass(frozen=True)
class Box:
    class_name: str
    x_min: float
    y_min: float
    x_max: float
    y_max: float
    score: float = 1.0

    def as_list(self) -> list[float]:
        return [self.x_min, self.y_min, self.x_max, self.y_max]


def _people(boxes: Iterable[Box]) -> list[Box]:
    return [Box(PEOPLE, b.x_min, b.y_min, b.x_max, b.y_max, b.score) for b in boxes if b.class_name in PERSON_CLASSES]


def match_frame(predictions: Sequence[Box], truths: Sequence[Box], iou: float = 0.5) -> list[int | None]:
    """For each prediction (any order), the index of the annotation it
    matches, or ``None``; greedy by descending score. Class-blind: filter
    both lists to one class first."""
    result: list[int | None] = [None] * len(predictions)
    if not predictions or not truths:
        return result
    overlap = box_iou(np.array([p.as_list() for p in predictions]), np.array([t.as_list() for t in truths]))
    taken = np.zeros(len(truths), bool)
    for i in sorted(range(len(predictions)), key=lambda k: -predictions[k].score):
        candidates = np.where(~taken, overlap[i], -1.0)
        j = int(np.argmax(candidates))
        if candidates[j] >= iou:
            taken[j] = True
            result[i] = j
    return result


@dataclass
class ClassTally:
    """Scores of every prediction (with whether it matched) and the
    annotations, with their size band and the score of their match."""

    scores: list[float] = field(default_factory=list)
    hits: list[bool] = field(default_factory=list)
    truths: int = 0
    #: Per annotation: (size band index, score of the matched prediction or None).
    truth_matches: list[tuple[int, float | None]] = field(default_factory=list)

    def add(self, predictions: Sequence[Box], truths: Sequence[Box], frame_height: int, iou: float) -> list[int | None]:
        matched = match_frame(predictions, truths, iou)
        best: dict[int, float] = {}
        for p, m in zip(predictions, matched):
            self.scores.append(p.score)
            self.hits.append(m is not None)
            if m is not None:
                best[m] = p.score
        self.truths += len(truths)
        for j, t in enumerate(truths):
            self.truth_matches.append((_band(t, frame_height), best.get(j)))
        return matched

    def curve(self) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Thresholds (descending scores), precision and recall there."""
        if not self.scores:
            return np.zeros(0), np.zeros(0), np.zeros(0)
        order = np.argsort(-np.asarray(self.scores), kind="stable")
        scores = np.asarray(self.scores)[order]
        hits = np.asarray(self.hits)[order]
        tp = np.cumsum(hits)
        fp = np.cumsum(~hits)
        precision = tp / np.maximum(tp + fp, 1)
        recall = tp / max(self.truths, 1)
        return scores, precision, recall

    def average_precision(self) -> float | None:
        if self.truths == 0:
            return None
        _, precision, recall = self.curve()
        if precision.size == 0:
            return 0.0
        # Precision envelope, then sample at 101 recall points.
        envelope = np.maximum.accumulate(precision[::-1])[::-1]
        points = np.linspace(0, 1, 101)
        idx = np.searchsorted(recall, points, side="left")
        sampled = np.where(idx < envelope.size, envelope[np.minimum(idx, envelope.size - 1)], 0.0)
        return float(sampled.mean())

    def at(self, threshold: float) -> dict:
        scores = np.asarray(self.scores)
        hits = np.asarray(self.hits, bool)
        kept = scores >= threshold
        tp = int((hits & kept).sum())
        fp = int((~hits & kept).sum())
        fn = self.truths - tp
        precision = tp / (tp + fp) if tp + fp else None
        recall = tp / self.truths if self.truths else None
        f1 = (2 * tp / (2 * tp + fp + fn)) if (2 * tp + fp + fn) else None
        by_size = {}
        for k, (name, _, _) in enumerate(SIZE_BANDS):
            band = [s for b, s in self.truth_matches if b == k]
            found = sum(1 for s in band if s is not None and s >= threshold)
            by_size[name] = {"annotations": len(band), "recall": found / len(band) if band else None}
        return {"threshold": threshold, "true_positives": tp, "false_positives": fp, "false_negatives": fn,
                "precision": precision, "recall": recall, "f1": f1, "recall_by_size": by_size}

    def best_f1_threshold(self, floor: float = 0.0) -> float | None:
        """The score threshold (at least ``floor``) with the highest F1."""
        scores, precision, recall = self.curve()
        if scores.size == 0 or self.truths == 0:
            return None
        f1 = 2 * precision * recall / np.maximum(precision + recall, 1e-12)
        # Only the last of a run of equal scores is a reachable cut.
        valid = np.append(scores[1:] != scores[:-1], True) & (scores >= floor)
        if not valid.any():
            return None
        f1 = np.where(valid, f1, -1)
        return float(scores[int(np.argmax(f1))])


def _band(box: Box, frame_height: int) -> int:
    h = (box.y_max - box.y_min) / max(frame_height, 1)
    for k, (_, lo, hi) in enumerate(SIZE_BANDS):
        if lo <= h < hi:
            return k
    return len(SIZE_BANDS) - 1


@dataclass
class DetectionTally:
    """Everything needed to score a detector over many frames."""

    iou: float = 0.5
    classes: dict[str, ClassTally] = field(default_factory=dict)
    #: (predicted class, annotated role, score) of each person prediction
    #: matched in ``people``.
    role_pairs: list[tuple[str, str, float]] = field(default_factory=list)
    frames: int = 0
    #: Per frame, the person predictions and annotations, for ``offside``.
    people_frames: list[tuple[list[Box], list[Box]]] = field(default_factory=list)

    def add(self, predictions: Sequence[Box], truths: Sequence[Box], frame_height: int) -> None:
        self.frames += 1
        names = {b.class_name for b in predictions} | {b.class_name for b in truths}
        for name in names:
            self.classes.setdefault(name, ClassTally()).add(
                [p for p in predictions if p.class_name == name], [t for t in truths if t.class_name == name],
                frame_height, self.iou)
        people_p = [p for p in predictions if p.class_name in PERSON_CLASSES]
        people_t = [t for t in truths if t.class_name in PERSON_CLASSES]
        matched = self.classes.setdefault(PEOPLE, ClassTally()).add(
            _people(people_p), _people(people_t), frame_height, self.iou)
        for p, m in zip(people_p, matched):
            if m is not None:
                self.role_pairs.append((p.class_name, people_t[m].class_name, p.score))
        self.people_frames.append((list(people_p), list(people_t)))

    def offside(self, thresholds: dict[str, float]) -> dict:
        """Frame-level errors that break an offside decision, with each
        prediction shown at its class's threshold (see the module notes)."""
        frames = official = lost = duplicated = either = 0
        counts = {"officials_as_players": 0, "players_lost": 0, "duplicates": 0}
        for predictions, truths in self.people_frames:
            frames += 1
            shown = [p for p in predictions if p.score >= thresholds.get(p.class_name, 0.0)]
            matched = match_frame(shown, truths, self.iou)
            a = b = c = 0
            for p, m in zip(shown, matched):
                if m is None:
                    continue
                truth = truths[m].class_name
                if truth in NOT_PLAYERS and p.class_name in PLAYERS:
                    a += 1
                if truth in PLAYERS and p.class_name in NOT_PLAYERS:
                    b += 1
            taken = {m for m in matched if m is not None}
            if taken:
                spare = [p for p, m in zip(shown, matched) if m is None]
                if spare:
                    overlap = box_iou(np.array([p.as_list() for p in spare]),
                                      np.array([truths[j].as_list() for j in sorted(taken)]))
                    c = int((overlap.max(1) >= self.iou).sum())
            counts["officials_as_players"] += a
            counts["players_lost"] += b
            counts["duplicates"] += c
            official += a > 0
            lost += b > 0
            duplicated += c > 0
            either += (a + b + c) > 0
        rate = (lambda k: k / frames) if frames else (lambda k: None)
        return {"frames": frames, **counts,
                "frames_official_as_player": official, "frames_player_lost": lost,
                "frames_duplicate": duplicated, "frames_any": either,
                "rate_official_as_player": rate(official), "rate_player_lost": rate(lost),
                "rate_duplicate": rate(duplicated), "rate_any": rate(either)}

    def summary(self, thresholds: dict[str, float] | None = None) -> dict:
        """AP per class, the best-F1 threshold, and the scores at
        ``thresholds`` (default: each class's own best-F1 threshold)."""
        out = {}
        chosen_by_class: dict[str, float] = {}
        for name, tally in sorted(self.classes.items()):
            best = tally.best_f1_threshold()
            chosen = (thresholds or {}).get(name, best)
            if chosen is not None:
                chosen_by_class[name] = chosen
            out[name] = {
                "annotations": tally.truths,
                "predictions": len(tally.scores),
                "ap50": tally.average_precision(),
                "best_f1_threshold": best,
                "at_threshold": tally.at(chosen) if chosen is not None else None,
            }
        # Role confusion among matched people, each prediction kept at its
        # own class's threshold: predicted class -> annotated role -> count.
        roles: dict[str, dict[str, int]] = {}
        for predicted, truth, score in self.role_pairs:
            if score >= chosen_by_class.get(predicted, 0.0):
                row = roles.setdefault(predicted, {})
                row[truth] = row.get(truth, 0) + 1
        return {"frames": self.frames, "iou": self.iou, "classes": out, "roles": roles,
                "offside": self.offside(chosen_by_class)}

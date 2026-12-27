"""Passes from touches: who played the ball, to whom, and the way it went.

A touch says that somebody played the ball. Whether it was a **pass** shows
at the next one (``find_passes``):

- the same player again: they kept it (a dribble, a first touch), no pass;
- a team-mate: a pass, and they received it;
- an opponent: it was cut out, tackled away, or cleared. Still a pass for
  offside, which is judged when the ball is played, whoever gets it. Whom it
  was for is then the prediction's (``receiver``);
- nobody seen: the ball left the picture or was lost. A pass when it was
  played hard enough (``Touch.kind``).

**Following people without tracks.** A scan looks at the people only in the
frames round each touch and every few frames of a flight, so they are followed
here from one such frame to the next (``follow_people``): each is taken to go
on as they did, the camera's motion taken out, and matched to the nearest
person whose clothes look the same.

**Teams** are the two kits of all the people looked at (``teams.classify``),
each person's averaged along their path. A goalkeeper wears neither kit, so is
in no team here: they can be who the ball came to, never the one a pass was
meant for.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import Literal

import numpy as np

from ..detection.roles import covered_share
from ..teams.classify import fit_teams, hellinger_to
from .interaction import PersonPose
from .receiver import Box, PersonPath, ReceiverModel, ReceiverPrediction, ReceiverSettings, predict_receiver
from .scoring import Touch
from .trajectory import BallObservations, to_reference

#: What came of a pass.
Outcome = Literal["received", "opponent", "unseen"]


@dataclass(frozen=True)
class LinkSettings:
    #: The touch model's confidence from which a touch can be a pass, and from
    #: which one ends the flight before it.
    start_confidence: float = 0.1
    end_confidence: float = 0.1
    #: A touch less sure than this, at which the ball went on as it was going
    #: (turned by less than ``passed_angle`` degrees, and between
    #: ``passed_speed`` and one over it times as fast), is somebody it passed by.
    passed_confidence: float = 0.5
    passed_angle: float = 10.0
    passed_speed: float = 0.7
    #: Two touches at most this far apart (frames) are of one contact.
    same_contact: int = 3
    #: Someone is the same person up to this far (body heights) from where
    #: they were going, and this much more for each frame not looked at.
    reach: float = 0.35
    reach_per_frame: float = 0.08
    max_reach: float = 1.2
    #: Someone not found for this many frames is not looked for again.
    lost_frames: int = 25
    #: What a wholly different kit adds to the distance (body heights).
    kit_weight: float = 0.6
    #: Fewest people whose clothes were seen for the kits to be told apart.
    min_kits: int = 6


@dataclass(frozen=True)
class Pass:
    #: Index into the touches it was found from.
    touch: int
    contact: int
    outcome: Outcome
    #: How likely this is a pass at all.
    confidence: float
    passer: int
    #: Everyone followed through the flight, by the keys used here.
    people: Mapping[int, PersonPath]
    #: The ball's flight and everyone's chance (``None``: it says nothing).
    prediction: ReceiverPrediction | None
    #: Who the ball came to; else whom it was most likely meant for.
    receiver: int | None
    receiver_probability: float | None


# --- following people ----------------------------------------------------------------


@dataclass
class _Path:
    key: int
    frames: list[int]
    boxes: list[Box]
    #: Feet in the reference pixels, and the height there.
    points: list[np.ndarray]
    height: float
    looks: list[np.ndarray]

    def expected(self, frame: int) -> np.ndarray:
        if len(self.frames) < 2:
            return self.points[-1]
        k = max(len(self.frames) - 5, 0)
        t = np.array(self.frames[k:], float)
        p = np.array(self.points[k:])
        t0 = t - t.mean()
        v = (t0 @ (p - p.mean(axis=0))) / max(float(t0 @ t0), 1e-9)
        return self.points[-1] + v * (frame - self.frames[-1])


def _feet(box) -> tuple[float, float]:
    return (float(box[0]) + float(box[2])) / 2, float(box[3])


def follow_people(people: Mapping[int, Sequence[PersonPose]], observations: BallObservations, first: int, last: int,
                  settings: LinkSettings = LinkSettings()) -> tuple[dict[int, dict[int, Box]], dict[int, list[np.ndarray]]]:
    """Everyone in the looked-at frames of ``first..last`` as paths: key ->
    frame -> box, and key -> the looks of their clothes seen on the way."""
    from scipy.optimize import linear_sum_assignment

    s = settings
    reference = to_reference(observations)
    paths: list[_Path] = []
    for f in range(first, last + 1):
        here = people.get(f)
        if not here:
            continue
        m = reference[f]
        scale = float(np.sqrt(abs(np.linalg.det(m[:2, :2]))))
        at = [m[:2, :2] @ np.array(_feet(p.box)) + m[:2, 2] for p in here]
        heights = [max(float(p.box[3] - p.box[1]), 1.0) * scale for p in here]
        active = [p for p in paths if f - p.frames[-1] <= s.lost_frames]
        taken = set()
        if active:
            cost = np.zeros((len(active), len(here)))
            for i, path in enumerate(active):
                expected = path.expected(f)
                reach = min(s.reach + s.reach_per_frame * (f - path.frames[-1]), s.max_reach)
                for j, person in enumerate(here):
                    d = float(np.linalg.norm(at[j] - expected)) / max(path.height, heights[j])
                    ratio = heights[j] / path.height
                    if d > reach or not 0.6 < ratio < 1.6:
                        cost[i, j] = 1e3
                        continue
                    kit = 0.0
                    if person.look is not None and path.looks:
                        kit = float(hellinger_to(person.look, path.looks[-1]))
                    cost[i, j] = d + s.kit_weight * kit
            for i, j in zip(*linear_sum_assignment(cost)):
                if cost[i, j] >= 1e3:
                    continue
                path, person = active[i], here[j]
                path.frames.append(f)
                path.boxes.append(tuple(float(v) for v in person.box))
                path.points.append(at[j])
                path.height = heights[j]
                if person.look is not None:
                    path.looks.append(person.look)
                taken.add(j)
        for j, person in enumerate(here):
            if j not in taken:
                paths.append(_Path(len(paths), [f], [tuple(float(v) for v in person.box)], [at[j]], heights[j],
                                   [person.look] if person.look is not None else []))
    return ({p.key: dict(zip(p.frames, p.boxes)) for p in paths}, {p.key: p.looks for p in paths})


def tracked_people(people: Mapping[int, Sequence[PersonPose]], first: int, last: int
                   ) -> tuple[dict[int, dict[int, Box]], dict[int, list[np.ndarray]]]:
    """The same for people who have tracks already."""
    boxes: dict[int, dict[int, Box]] = {}
    looks: dict[int, list[np.ndarray]] = {}
    for f in range(first, last + 1):
        for p in people.get(f, ()):
            if p.track_id is None:
                continue
            boxes.setdefault(p.track_id, {})[f] = tuple(float(v) for v in p.box)
            if p.look is not None:
                looks.setdefault(p.track_id, []).append(p.look)
    return boxes, looks


# --- teams -----------------------------------------------------------------------------


def two_kits(people: Mapping[int, Sequence[PersonPose]], settings: LinkSettings = LinkSettings()) -> np.ndarray | None:
    """The two teams' kits ``(2, D)`` among everyone looked at (``None``: they
    cannot be told apart)."""
    looks, usable = [], []
    for here in people.values():
        if not here:
            continue
        hidden = covered_share(np.array([p.box for p in here], float), np.ones(len(here), bool))
        for p, share in zip(here, hidden):
            if p.look is not None and p.class_name in ("player", "person"):
                looks.append(p.look)
                usable.append(p.score >= 0.3 and share <= 0.3)
    if sum(usable) < settings.min_kits:
        return None
    ok = np.ones(len(looks), bool)
    fit = fit_teams(np.array(looks), ok, np.array(usable), ok)
    return None if fit.centres is None or fit.one_kit else fit.centres


def team_of(looks: Sequence[np.ndarray], kits: np.ndarray | None) -> int | None:
    if kits is None or not looks:
        return None
    x = np.array(looks)
    return int(np.argmin([hellinger_to(x, kit).mean() for kit in kits]))


# --- passes ----------------------------------------------------------------------------


def passed_by(touch: Touch, settings: LinkSettings = LinkSettings()) -> bool:
    """Whether the ball only went past this person: a faint touch that
    changed neither its direction nor its speed."""
    e, s = touch.event, settings
    if e is None or e.onset or touch.confidence >= s.passed_confidence or min(e.speed_in, e.speed_out) <= 0:
        return False
    return e.angle_deg < s.passed_angle and s.passed_speed < e.speed_out / e.speed_in < 1 / s.passed_speed


def next_touches(touches: Sequence[Touch], settings: LinkSettings = LinkSettings()) -> list[tuple[int, int | None]]:
    """Each touch that can be a pass (its index) and the frame of the next one
    that ends its flight."""
    order = sorted(range(len(touches)), key=lambda i: touches[i].frame)
    ends = [touches[i].frame for i in order if touches[i].confidence >= settings.end_confidence
            and touches[i].box is not None and not passed_by(touches[i], settings)]
    return [(i, next((f for f in ends if f - touches[i].frame > settings.same_contact), None))
            for i in order if touches[i].confidence >= settings.start_confidence and not passed_by(touches[i], settings)]


def flight_frames(touches: Sequence[Touch], frames: int, step: int = 3, settings: LinkSettings = LinkSettings(),
                  receiver: ReceiverSettings = ReceiverSettings(),
                  only: Callable[[Touch], bool] | None = None) -> list[int]:
    """The frames whose people are needed to follow everyone through each
    touch's flight (``frames``: how many there are; ``only``: whose)."""
    wanted: set[int] = set()
    for i, following in next_touches(touches, settings):
        if only is not None and not only(touches[i]):
            continue
        start = touches[i].frame
        end = min(start + receiver.max_frames, frames - 1)
        end = end if following is None else min(end, following)
        wanted.update(range(start, end + 1, step))
        wanted.update((start, end))
    return sorted(f for f in wanted if 0 <= f < frames)


def _overlap(a, b) -> float:
    w = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    h = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    both = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - w * h
    return w * h / both if both > 0 else 0.0


def _who(box: Box, near: int, boxes: Mapping[int, Mapping[int, Box]]) -> int | None:
    """The person whose box this is, in a frame within two of ``near``."""
    best, best_iou = None, 0.4
    for key, path in boxes.items():
        for f in range(near - 2, near + 3):
            if f in path and (iou := _overlap(box, path[f])) > best_iou:
                best, best_iou = key, iou
    return best


#: A touch hard enough to be a pass, when nobody was seen to get the ball,
#: counts this much. A choice, not measured.
UNSEEN_WEIGHT = 0.6
#: A team-mate at the other end is evidence of the pass by itself, however
#: faint the touch it began with: worth this much of how sure that end is. On
#: 15 clips, passes from touches below 0.3 that were received had an annotated
#: pass as often as 0.8 of those from surer ones (5 of 15, and 22 of 54).
RECEIVED_WEIGHT = 0.6


def find_passes(touches: Sequence[Touch], observations: BallObservations, people: Mapping[int, Sequence[PersonPose]],
                tracked: bool = False, model: ReceiverModel | None = None,
                settings: LinkSettings = LinkSettings(), receiver: ReceiverSettings = ReceiverSettings(),
                only: Callable[[Touch], bool] | None = None, kits: np.ndarray | None = None,
                faint: BallObservations | None = None) -> list[Pass]:
    """The passes among ``touches`` (in time order), from the likely ones.
    ``people``: frame -> people looked at, with their clothes' looks;
    ``tracked``: their ``track_id`` says who is who; ``only``: the touches to
    make passes of (the others still end a flight); ``kits``: ``two_kits`` of
    these people, when known already; ``faint``: as ``predict_receiver`` takes it."""
    kits = two_kits(people, settings) if kits is None else kits
    order = sorted(range(len(touches)), key=lambda i: touches[i].frame)
    out: list[Pass] = []
    for i, following in next_touches(touches, settings):
        touch = touches[i]
        if touch.box is None or (only is not None and not only(touch)):
            continue
        end = min(following if following is not None else touch.frame + receiver.max_frames, len(observations) - 1)
        first = max(touch.frame - 5, 0)
        boxes, looks = (tracked_people(people, first, end + 2) if tracked
                        else follow_people(people, observations, first, end + 2, settings))
        seen_at = touch.interaction.frame if touch.interaction is not None and touch.interaction.frame is not None else touch.frame
        passer = _who(touch.box, seen_at, boxes)
        if passer is None:
            continue
        keepers = _of_class(people, boxes, "goalkeeper")
        paths = {k: PersonPath(_filled(path, touch.frame), None if k in keepers else team_of(looks.get(k, ()), kits))
                 for k, path in boxes.items()}
        prediction = predict_receiver(touch.frame, passer, paths, observations, following, model, receiver, faint)
        reached = prediction.reached if prediction is not None else None
        if reached is None and following is not None and following - touch.frame <= receiver.max_frames:
            reached = _toucher(touches, order, following, boxes)
        if reached == passer:
            continue
        team = paths[passer].team
        if reached is not None:
            theirs = paths[reached].team
            outcome: Outcome = "received" if team is not None and theirs == team else (
                "opponent" if team is not None and theirs is not None else "unseen")
        else:
            outcome = "unseen"
        if outcome == "unseen" and touch.kind != "pass":
            continue
        chance = {c.key: c.probability for c in prediction.candidates} if prediction is not None else {}
        meant = reached if outcome == "received" else None
        if meant is None and prediction is not None and prediction.candidates[0].probability > prediction.nobody:
            meant = prediction.candidates[0].key
        confidence = touch.confidence * (UNSEEN_WEIGHT if outcome == "unseen" else 1.0)
        if outcome == "received":
            end = max((t.confidence for t in touches if t.frame == following), default=0.0)
            confidence = max(confidence, RECEIVED_WEIGHT * end * chance.get(reached, 0.0))
        out.append(Pass(touch=i, contact=touch.frame, outcome=outcome, confidence=round(confidence, 4),
                        passer=passer, people=paths, prediction=prediction, receiver=meant,
                        receiver_probability=chance.get(meant) if meant is not None else None))
    return out


def _filled(path: Mapping[int, Box], contact: int) -> dict[int, Box]:
    """The path, with the contact frame's box from a frame beside it when
    they were not found in that very frame."""
    if contact in path:
        return dict(path)
    near = min((f for f in path if abs(f - contact) <= 2), key=lambda f: abs(f - contact), default=None)
    return dict(path) if near is None else {**path, contact: path[near]}


def _of_class(people, boxes, name: str) -> set[int]:
    """The followed people most of whose detections are of this class."""
    out = set()
    for key, path in boxes.items():
        votes = [p.class_name == name for f, box in path.items() for p in people.get(f, ())
                 if tuple(float(v) for v in p.box) == box]
        if votes and sum(votes) * 2 > len(votes):
            out.add(key)
    return out


def _toucher(touches, order, frame: int, boxes) -> int | None:
    """Who the touch at ``frame`` was found to be by."""
    touch = next((touches[i] for i in order if touches[i].frame == frame and touches[i].box is not None), None)
    if touch is None:
        return None
    at = touch.interaction.frame if touch.interaction is not None and touch.interaction.frame is not None else frame
    return _who(touch.box, at, boxes)

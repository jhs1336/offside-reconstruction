"""Whom the pass of an incident was for, from what was followed around it
(``backend.vision.passes.receiver``).

The passer is the selection's, and so are the teams: a correction of either is
followed. The people's boxes come from the player tracks and the ball from the
ball track (by faint sightings when it cannot be followed otherwise), both in the image, so neither the pitch nor the camera's track is
needed. The ball's flight ends at the next touch in its track, found as the
video scan finds touches (``passes.touches``), with the feet of the tracked
people where those were kept.

An incident made from a suggested pass knows whom the scan of the video thought it
was for (``CandidateRecord.receiver``). The scan follows the same ball and people on
its own, so where this names nobody, theirs is used (``from_the_scan``).

It is a suggestion. The user's own choice (``selection.json``) replaces it,
and what the system says is then kept beside it.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass

import numpy as np

from backend.vision.detection.masks import iou
from backend.vision.ground_positions.skeleton import KEYPOINTS
from backend.vision.passes.faint import add_faint
from backend.vision.passes.interaction import PersonPose
from backend.vision.passes.linking import LinkSettings, passed_by
from backend.vision.passes.pipeline import ball_candidates, observations_of
from backend.vision.passes.receiver import PersonPath, ReceiverPrediction, predict_receiver
from backend.vision.passes.touches import find_touches
from backend.vision.selection import OffsideSelection, ReceiverChance, ReceiverSuggestion

from .ball_tracking_models import BallTrackRecord
from .ground_position_models import TrackPoseRecord
from .incident_models import CandidateRecord
from .player_tracking_models import PlayerTrackRecord

#: Someone this likely is looked at first; below it, they are only said to be
#: possible. On the matches held out, 93% of those above it got the ball. That is
#: of passes that arrived: for one an opponent got, nobody knows whom it was for,
#: so how often this is right cannot be measured, and nobody is put first.
SURE = 0.7
#: Everyone with less than this chance is left out of the list.
WORTH_SAYING = 0.05
#: Someone in the frame is the scan's receiver from this overlap of their boxes on,
#: and the scan is used for a frame at most this many from its own.
SCAN_IOU, SCAN_FRAMES = 0.5, 2


@dataclass(frozen=True)
class PlacedPerson:
    """Someone added by hand who is on a track, with their box in the frame by the
    frames around. The one box there is another's (``other_track``, ``other_key``)."""

    track_id: int
    box: tuple[float, float, float, float]
    other_track: int | None = None
    other_key: str | None = None

_TOUCHED: dict[tuple, int | None] = {}


def _next_touch(key: tuple, contact: int, observations, people) -> int | None:
    """The frame of the first touch after the contact, once per track."""
    if key not in _TOUCHED:
        if len(_TOUCHED) > 64:
            _TOUCHED.clear()
        s = LinkSettings()
        _TOUCHED[key] = next((t.frame for t in find_touches(observations, people) if t.box is not None
                              and t.confidence >= s.end_confidence and not passed_by(t, s)
                              and t.frame > contact + s.same_contact), None)
    return _TOUCHED[key]


def _people(tracks: PlayerTrackRecord, poses: TrackPoseRecord | None, first: int, last: int) -> dict[int, list[PersonPose]]:
    found = {}
    if poses is not None and poses.tracks_created_at == tracks.created_at:
        found = {(p.frame_index, p.track_id): np.array(p.points, float) for p in poses.poses
                 if len(p.points) == len(KEYPOINTS)}
    out: dict[int, list[PersonPose]] = {}
    for o in tracks.result.observations:
        if first <= o.frame_index <= last:
            out.setdefault(o.frame_index - first, []).append(PersonPose(
                o.track_id, np.array(o.detection.box.as_list(), float), found.get((o.frame_index, o.track_id)),
                o.detection.class_name, o.detection.confidence))
    return out


def predict(selection: OffsideSelection, passer: str, tracks: PlayerTrackRecord, track_of: dict[int, str],
            ball: BallTrackRecord, poses: TrackPoseRecord | None,
            added: Mapping[str, PlacedPerson] = {}) -> ReceiverPrediction | None:
    """Everyone's chance, by the selection's keys. ``track_of``: track ID to key;
    ``added``: who was added by hand and is on a track, by key."""
    track_of = dict(track_of)
    for key, p in added.items():
        if p.other_track is not None and p.other_key is not None:
            track_of[p.other_track] = p.other_key
        track_of[p.track_id] = key
    track = ball.result
    first, last = track.first_frame_index, track.last_frame_index
    contact = ball.incident_frame_index - first
    observations = observations_of(track, first, last, track.fps)
    people = _people(tracks, poses, first, last)
    boxes: dict[object, dict[int, tuple]] = {}
    for f, here in people.items():
        for p in here:
            boxes.setdefault(track_of.get(p.track_id, p.track_id), {})[f] = tuple(p.box)
    for key, p in added.items():
        boxes.setdefault(key, {})[contact] = tuple(p.box)
    paths = {}
    for person in selection.people:
        if person.key not in boxes and person.box is not None:
            # On no track: where they are in this one frame is still something.
            boxes[person.key] = {contact: tuple(person.box.as_list())}
        if person.key in boxes:
            paths[person.key] = PersonPath({contact: tuple(person.box.as_list()), **boxes[person.key]}
                                           if person.box is not None else boxes[person.key], person.team)
    for key, path in boxes.items():
        paths.setdefault(key, PersonPath(path))
    following = _next_touch((ball.incident_id, ball.created_at, tracks.created_at,
                             poses.created_at if poses is not None else None, contact), contact, observations, people)
    return predict_receiver(contact, passer, paths, observations, following,
                            faint=add_faint(observations, ball_candidates(track, first, last)))


def _why(c, first: bool, outcome: str) -> str:
    if first and outcome == "received":
        return "had the ball next"
    turn = f"{c.angle_deg:.0f}° off the way the ball was played"
    return f"{turn}; it would pass about {c.miss_m:.0f} m from them" if c.miss_m >= 1 else f"{turn}, and it was going to them"


def suggestion(selection: OffsideSelection, prediction: ReceiverPrediction | None, seconds_per_frame: float,
               chosen: str | None) -> ReceiverSuggestion | None:
    """The suggestion as the selection carries it; ``chosen``: the user's."""
    if prediction is None:
        return None if chosen is None else ReceiverSuggestion(key=chosen, source="corrected")
    team = {p.key: p.team for p in selection.people}
    reached = prediction.reached
    if reached is None:
        outcome = "unseen"
    elif reached == selection.keys("passer")[0]:
        outcome = "kept"
    else:
        theirs = team.get(reached)
        outcome = "received" if theirs is not None and theirs == selection.attack.team else (
            "opponent" if theirs is not None else "unseen")
    ranked = list(prediction.candidates)
    if outcome == "received":  # seen, not predicted
        ranked.sort(key=lambda c: c.key != reached)
    best = ranked[0] if outcome != "kept" and (outcome == "received" or ranked[0].probability > prediction.nobody) else None
    chances = [ReceiverChance(key=c.key, probability=round(c.probability, 3), angle_deg=round(c.angle_deg, 1),
                              miss_m=round(c.miss_m, 1), reason=_why(c, i == 0, outcome))
               for i, c in enumerate(ranked) if outcome != "kept" and (c.probability >= WORTH_SAYING or c is best)]
    automatic = best.key if best is not None else None
    flight = prediction.flight
    return ReceiverSuggestion(
        key=chosen if chosen is not None else automatic, source="corrected" if chosen is not None else "automatic",
        automatic_key=automatic, probability=round(best.probability, 3) if best is not None else None,
        sure=best is not None and outcome != "opponent" and not prediction.faint and (outcome == "received" or best.probability >= SURE), chances=chances, nobody=round(prediction.nobody, 3),
        outcome=outcome, reached=reached if outcome in ("received", "opponent") else None,
        watched_s=round((flight.end - flight.contact) * seconds_per_frame, 2))


def from_the_scan(candidate: CandidateRecord, selection: OffsideSelection, own: ReceiverSuggestion | None,
                  added: Mapping[str, tuple[float, float, float, float]], can_receive: Callable[[str], bool]) -> ReceiverSuggestion | None:
    """``own``, or whom the scan had the pass for when that names nobody.
    ``added``: the boxes of those added by hand, where known."""
    told = candidate.receiver
    if told is None or abs(candidate.offset_frames) > SCAN_FRAMES or (own is not None and (own.key is not None or own.outcome == "kept")):
        return own
    boxes = {p.key: tuple(p.box.as_list()) if p.box is not None else added.get(p.key) for p in selection.people}
    keys = [k for k, box in boxes.items() if box is not None]
    if not keys:
        return own
    overlap = iou(np.array([told.box]), np.array([boxes[k] for k in keys]))[0]
    key = keys[int(overlap.argmax())]
    if overlap.max() < SCAN_IOU or not can_receive(key):
        return own
    chance = ReceiverChance(key=key, probability=told.probability, angle_deg=told.angle_deg, miss_m=told.miss_m,
                            reason="the search through the video had it going to them")
    out = own or ReceiverSuggestion(key=None)
    return out.model_copy(update={"key": key, "automatic_key": key, "probability": told.probability, "sure": False,
                                  "chances": [chance, *(c for c in out.chances if c.key != key)]})

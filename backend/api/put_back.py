"""Players the detector found and took for whoever they stand behind.

Two boxes that overlap much are merged as one person found twice
(``backend.vision.detection.duplicates``), and now and then the second one is
another player. The merged boxes are kept (``FrameDetections.merged``), and once
the people are tracked, the tracks say who was there
(``tracking.missing.find_merged``). A player comes back **by themselves** only
when all of this holds, as that is what never showed anyone twice on annotated
matches (docs/experiments/missed-players.md):

- the detector was as sure of them as of anyone it shows;
- their track has them again within ``SURE_GAP_S``;
- they stand on the pitch;
- the user has not said that everyone is there, or that nobody is, and has not
  put someone there by hand.

Somebody the user added there because the tracks showed them (``api.missing``) had
only a place. The box is theirs, so they are **replaced** by the detection, which
keeps the team, the part and the name they were given (``take_over``).

Anyone else the tracks have a merged box for is suggested (``api.missing``), and
comes in when the user says so. Either way they are a detection like any other,
with a box, mostly a mask of what is seen of them, landmarks and a body.

It happens when tracking ends (``after_tracking``), or, with tracks there
already, when the people are found again (``after_detecting``). Where it is clear
which of the two is on which track, the tracks' own sighting in the incident's
frame is put right too, so that the team, the place and the pass that rest on
the track are the right player's. Where it is not, the tracks say nothing about
the one put back.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from datetime import datetime

import numpy as np

from backend.vision.detection import BoundingBox, Detection, FrameDetections
from backend.vision.detection.classes import PERSON_CLASSES
from backend.vision.detection.masks import decode, iou
from backend.vision.detection.overlay import png
from backend.vision.teams import TeamMember
from backend.vision.tracking import PlayerTracking
from backend.vision.tracking.corrections import assignment, rebuild
from backend.vision.tracking.missing import CLEAR_MARGIN, PLAYERS, SURE_GAP_S, Merged, find_merged, sightings
from backend.vision.tracking.models import FrameDetection

from .detection_corrections import DEFAULT_THRESHOLD, is_shown
from .incident_store import IncidentNotFoundError, IncidentStore, now_utc
from .missing import OUTSIDE_M, SAME_BOX, SAME_FEET, _at_the_bottom, _fps, _outside
from .player_tracking_models import PlayerTrackRecord
from .selection_models import AddedPerson

#: The tracker's box of someone and the detector's are of one sighting.
SAME_SIGHTING = 0.9


@dataclass(frozen=True)
class Found:
    """A merged box that is a person, and the one it was merged into."""

    person: Detection
    into: Detection
    merged: Merged

    @property
    def sure(self) -> bool:
        return self.merged.gap_s <= SURE_GAP_S and self.person.class_name in PLAYERS

    @property
    def clear(self) -> bool:
        return self.merged.margin >= CLEAR_MARGIN


_CACHE: dict[tuple, list[Found]] = {}


def suggested(result: FrameDetections, tracks: PlayerTrackRecord) -> list[Found]:
    """``merged_people`` of the saved tracks, kept while they and the people are
    the same: the selection is made again on every request."""
    key = (tracks.incident_id, tracks.created_at, tracks.corrected_at, tracks.incident_frame_index,
           str([(d.id, d.class_name, d.source, d.box.as_list()) for d in (*result.detections, *result.merged)]))
    if key not in _CACHE:
        if len(_CACHE) > 32:
            _CACHE.clear()
        _CACHE[key] = merged_people(result, tracks.result, tracks.incident_frame_index)
    return _CACHE[key]


def _get(read, incident_id: str):
    try:
        return read(incident_id)
    except (IncidentNotFoundError, ValueError):
        return None


def merged_people(result: FrameDetections, tracking: PlayerTracking, frame_index: int,
                  also: Sequence[Detection] = ()) -> list[Found]:
    """Who of the frame's merged boxes the tracks have a person for. ``also``:
    people shown besides the detections."""
    if not result.merged:
        return []
    shown = [*(d for d in result.detections if d.class_name in PERSON_CLASSES
               and is_shown(d, result.detector.thresholds)), *also]
    found = find_merged(sightings(tracking), frame_index, np.array([d.box.as_list() for d in shown]),
                        np.array([d.box.as_list() for d in result.merged]), result.image.width, result.image.height,
                        _fps(tracking))
    return [Found(result.merged[m.box], shown[m.shown], m) for m in found]


# --- the two of them ------------------------------------------------------------------


def _mask_box(d: Detection) -> list[float] | None:
    mask = decode(d.mask) if d.mask is not None else None
    if mask is None or not mask.any():
        return None
    rows, columns = np.flatnonzero(mask.any(axis=1)), np.flatnonzero(mask.any(axis=0))
    return [float(columns[0]), float(rows[0]), float(columns[-1] + 1), float(rows[-1] + 1)]


def own_masks(person: Detection, into: Detection, into_box: Sequence[float] | None) -> tuple[Detection, Detection]:
    """The two with their masks the other way round when those fit better so. The
    shown one's box may be drawn round both of them, and so get either's mask;
    ``into_box`` is where the tracks have them alone. One mask alone stays where it
    is: it is mostly drawn over both, and says nothing about the one behind."""
    theirs, mine = _mask_box(into), _mask_box(person)
    if theirs is None or mine is None or into_box is None:
        return person, into

    def fit(mask: list[float], box) -> float:
        return float(iou(np.array([mask]), np.array([box]))[0, 0])

    own = person.box.as_list()
    if fit(theirs, own) + fit(mine, into_box) <= fit(theirs, into_box) + fit(mine, own):
        return person, into
    names = ("mask", "mask_source", "mask_match_iou")
    return (person.model_copy(update={n: getattr(into, n) for n in names}),
            into.model_copy(update={n: getattr(person, n) for n in names}))


def join(result: FrameDetections, found: Found) -> FrameDetections:
    """``result`` with them among its detections."""
    person, into = own_masks(found.person, found.into, found.merged.other_box)
    person = person.model_copy(update={"put_back": "tracks"})
    return result.model_copy(update={
        "detections": [*(into if d.id == into.id else d for d in result.detections), person],
        "merged": [d for d in result.merged if d.id != person.id]})


def on_tracks(tracking: PlayerTracking, frame_index: int, found: Sequence[Found]) -> PlayerTracking:
    """``tracking`` with both of each two on their own track in the frame, where
    it is clear which is whose. Whoever was put back before is put back anew."""
    when = next((o for o in (*tracking.observations, *tracking.untracked) if o.frame_index == frame_index), None)
    if when is None:
        return tracking
    kept = tracking.model_copy(update={
        "observations": [o for o in tracking.observations if o.frame_index != frame_index or o.detection.put_back is None],
        "untracked": [u for u in tracking.untracked if u.frame_index != frame_index or u.detection.put_back is None]})
    assign = assignment(kept)
    here = [x.detection for x in (*kept.observations, *kept.untracked) if x.frame_index == frame_index]
    added: list[FrameDetection] = []
    for f in found:
        if not f.clear or any(d.id == f.person.id for d in here):
            continue
        person = f.person.model_copy(update={"put_back": f.person.put_back or "tracks", "mask": None, "mask_source": None,
                                             "mask_match_iou": None})
        overlap = iou(np.array([f.into.box.as_list()]), np.array([d.box.as_list() for d in here]))[0] if here else np.zeros(1)
        if f.merged.other_id is not None:
            if overlap.max() < SAME_SIGHTING:
                continue
            assign[(frame_index, here[int(overlap.argmax())].id)] = f.merged.other_id
        assign[(frame_index, person.id)] = f.merged.track_id
        added.append(FrameDetection(frame_index=frame_index, pts=when.pts, time_s=when.time_s, detection=person))
    if not added and len(kept.observations) == len(tracking.observations):
        return tracking
    return rebuild(kept.model_copy(update={"untracked": [*kept.untracked, *added]}), assign)


# --- by themselves --------------------------------------------------------------------


#: Whom the user had added by hand, and the detection that is them.
Instead = list[tuple[AddedPerson, Detection]]


def _bring_back(store: IncidentStore, incident_id: str, result: FrameDetections, found: list[Found],
                made_at: datetime | None = None) -> tuple[FrameDetections, Instead]:
    """``result`` with everyone who comes back, and whom they are instead of."""
    selection = _get(store.get_selection, incident_id)
    instead: Instead = []
    for f in found:
        x, y = f.person.box.bottom_centre
        p = next((p for p in (selection.people if selection is not None else ())
                  if p.uncertainty_m is not None and np.hypot(p.image[0] - x, p.image[1] - y) < SAME_FEET * f.person.box.height), None)
        if p is not None and f.person.class_name in PLAYERS and all(p.key != q.key for q, _ in instead):
            result = join(result, f)
            said = {"put_back": "user", "source": "corrected", "automatic_class": f.person.class_name}
            result = result.model_copy(update={"detections": [
                d.model_copy(update=said) if d.id == f.person.id else d for d in result.detections]})
            instead.append((p, f.person))
    theirs = {d.id for _, d in instead}
    for f in _welcome(store, incident_id, result, [f for f in found if f.person.id not in theirs], made_at):
        result = join(result, f)
    return result, instead


def take_over(store: IncidentStore, incident_id: str, instead: Instead) -> dict[str, str]:
    """The detections in place of those the user had added: what the user said of
    them is said of the detection. Returns the new key of each."""
    selection, teams = _get(store.get_selection, incident_id), _get(store.get_frame_teams, incident_id)
    if not instead or selection is None:
        return {}
    now = {p.key: d for p, d in instead}

    def of(c):
        return c if c is None or c.key not in now else c.model_copy(update={"key": now[c.key].id, "box": now[c.key].box})

    store.save_selection(selection.model_copy(update={
        "people": [p for p in selection.people if p.key not in now], "updated_at": now_utc(),
        **{name: [of(c) for c in getattr(selection, name)] for name in ("roles", "parts", "counted", "confirmed")},
        **{name: of(getattr(selection, name)) for name in ("second_last", "receiver")}}))
    if teams is not None:
        # Theirs by hand: the teams of the new detections are made from these.
        members = [TeamMember(key=d.id, class_name=d.class_name, team=p.team, source="corrected", box=d.box)
                   for p, d in instead if p.team is not None]
        gone = {m.key for m in members}
        store.save_frame_teams(teams.model_copy(update={"corrected_at": teams.corrected_at or now_utc(), "result": teams.result.model_copy(
            update={"members": [*(m for m in teams.result.members if m.key not in gone), *members]})}))
    return {p.key: d.id for p, d in instead}


def _welcome(store: IncidentStore, incident_id: str, result: FrameDetections, found: list[Found],
             made_at: datetime | None = None) -> list[Found]:
    """Those who come back without asking. ``made_at``: of the detections the
    user may have said are everyone; ``None``: they are new."""
    selection, calibration = (_get(read, incident_id) for read in (store.get_selection, store.get_calibration))
    thresholds = result.detector.thresholds or {}
    out = [f for f in found if f.sure and f.person.confidence >= thresholds.get(f.person.class_name, DEFAULT_THRESHOLD)]
    if selection is not None:
        if made_at is not None and any(c.what == "everyone" and c.of == made_at for c in selection.confirmed):
            return []
        denied = np.array([n.box.as_list() for n in selection.not_there]).reshape(-1, 4)

        def settled(box: BoundingBox) -> bool:
            x, y = box.bottom_centre
            return (bool(len(denied)) and iou(np.array([box.as_list()]), denied).max() >= SAME_BOX) or any(
                np.hypot(p.image[0] - x, p.image[1] - y) < SAME_FEET * box.height for p in selection.people)

        out = [f for f in out if not settled(f.person.box)]
    if calibration is not None and out:
        from .ground_positions import projector_of

        projector = projector_of(calibration)
        places = [_at_the_bottom(tuple(f.person.box.as_list()), projector) for f in out]
        out = [f for f, at in zip(out, places)
               if at is not None and _outside(at[1], calibration.dimensions) <= OUTSIDE_M + min(at[2], OUTSIDE_M)]
    return out


def after_tracking(store: IncidentStore, incident_id: str, tracking: PlayerTracking, frame_index: int) -> PlayerTracking:
    """The players the new tracks show among the saved detections, which are
    saved with them; returns the tracks with both on their own."""
    record = _get(store.get_detections, incident_id)
    if record is None or record.frame.frame_index != frame_index:
        return tracking
    result, instead = _bring_back(store, incident_id, record.result, merged_people(record.result, tracking, frame_index),
                                  record.created_at)
    # Who came back earlier belongs on these tracks too.
    back = [d for d in result.detections if d.put_back is not None]
    if len(result.detections) > len(record.result.detections):
        from . import verdict
        from .automatic_calibration import read_frame
        from .workspace import follow_people

        store.save_detections(record.model_copy(update={
            "result": result, "created_at": now_utc(), "corrected_at": now_utc() if instead else record.corrected_at}),
            png(read_frame(store.frame_path(incident_id)), result))
        moved = take_over(store, incident_id, instead)
        follow_people(store, incident_id, moved)
        verdict.follow_people(store, incident_id, moved)
    return on_tracks(tracking, frame_index, who_is_who(result, tracking, frame_index)) if back else tracking


def after_detecting(store: IncidentStore, incident_id: str, frame_index: int, result: FrameDetections
                    ) -> tuple[FrameDetections, Instead]:
    """The new detections with the players the saved tracks show among them, and
    whom the user had added in their place (``take_over`` once they are saved)."""
    tracks = _get(store.get_player_tracks, incident_id)
    if tracks is None or tracks.incident_frame_index != frame_index:
        return result, []
    return _bring_back(store, incident_id, result, merged_people(result, tracks.result, frame_index))


def who_is_who(result: FrameDetections, tracking: PlayerTracking, frame_index: int) -> list[Found]:
    """Everyone put back in ``result``, matched with the tracks as if they were
    still merged into the other one."""
    back = [d for d in result.detections if d.put_back is not None]
    before = result.model_copy(update={"detections": [d for d in result.detections if d.put_back is None], "merged": back})
    return merged_people(before, tracking, frame_index)


def follow_on_tracks(store: IncidentStore, incident_id: str) -> None:
    """The saved tracks put right for the saved detections: after someone was
    put back, or taken out again."""
    from .track_corrections import _LOCK, _follow

    with _LOCK:
        record, detections = _get(store.get_player_tracks, incident_id), _get(store.get_detections, incident_id)
        if record is None or detections is None or detections.frame.frame_index != record.incident_frame_index:
            return
        old, frame = record.result, record.incident_frame_index
        new = on_tracks(old, frame, who_is_who(detections.result, old, frame))
        if assignment(new) == assignment(old):
            if any(o.detection.put_back is not None for o in old.observations):
                _places_again(store, incident_id)
            return
        saved = store.save_player_tracks(record.model_copy(update={
            "result": new, "corrected_at": now_utc(), "tracker_assignment": _original(record, new, frame)}))
        _follow(store, saved, old)


def _places_again(store: IncidentStore, incident_id: str) -> None:
    """Where everyone ran, worked out as it is now: incidents from before the feet of
    whoever is in front were left out have the one behind them on those."""
    from .ground_positions import compute_track_positions

    try:
        compute_track_positions(store, incident_id)
    except LookupError:
        pass  # no camera track yet: worked out when asked for


def _original(record: PlayerTrackRecord, new: PlayerTracking, frame_index: int) -> list[tuple[int, str, int]] | None:
    """What undoing the user's track corrections goes back to: the tracker's
    own tracks, with the incident frame's people as they are now."""
    if record.tracker_assignment is None:
        return None
    now = [(f, d, t) for (f, d), t in assignment(new).items() if f == frame_index]
    return sorted([*(row for row in record.tracker_assignment if row[0] != frame_index), *now])

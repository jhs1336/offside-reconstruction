"""Which track a detection belongs to, set by hand.

The tracker's commonest mistakes where players overlap are an **ID swap**
(two tracks exchange people) and a **jump** (a track moves to another
person, who loses their own track), both from one frame on
(docs/experiments/tracking-occlusion.md). The user fixes them by picking a
detection in one frame and saying which track it belongs to:

- ``assign`` to an existing track. With ``scope="forward"`` the rest of
  both tracks is exchanged from that frame on: the detection's track
  continues as the chosen track, and the chosen track's own detections
  from that frame on go to the detection's old track. One correction
  therefore undoes a whole swap. With ``scope="frame"`` only this one
  detection and the chosen track's detection in the same frame (if any)
  change places. An untracked detection (``PlayerTracking.untracked``)
  goes on the chosen track in its frame only; the chosen track's
  detection there, if any, becomes untracked.
- ``new``: a track of its own (``forward``: with the rest of its track).
- ``remove``: on no track (``forward``: with the rest of its track).

A tracking result's whole assignment is a map from ``(frame index,
detection ID)`` to track ID (``assignment``); a correction changes that
map (``apply``) and the result is built again from it (``rebuild``). The
detections themselves never change.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from typing import Literal

from .models import FrameDetection, FrameTime, PlayerTracking, TrackObservation
from .pipeline import summarise

Action = Literal["assign", "new", "remove"]
Scope = Literal["frame", "forward"]
Key = tuple[int, str]


class CorrectionError(ValueError):
    """The correction cannot be made (unknown detection or track)."""


def assignment(tracking: PlayerTracking) -> dict[Key, int]:
    """``(frame index, detection ID)`` to track ID, for every observation."""
    return {(o.frame_index, o.detection.id): o.track_id for o in tracking.observations}


def detections(tracking: PlayerTracking) -> dict[Key, tuple[FrameTime, object]]:
    """Every person detection of the result, tracked or not, by key."""
    out = {}
    for o in tracking.observations:
        out[(o.frame_index, o.detection.id)] = (FrameTime(frame_index=o.frame_index, pts=o.pts, time_s=o.time_s),
                                                o.detection)
    for u in tracking.untracked:
        out[(u.frame_index, u.detection.id)] = (FrameTime(frame_index=u.frame_index, pts=u.pts, time_s=u.time_s),
                                                u.detection)
    return out


def next_track_id(*ids: Iterable[int]) -> int:
    """One more than the highest of all ``ids`` (0 without any)."""
    return max((i for group in ids for i in group), default=-1) + 1


def apply(assign: Mapping[Key, int], key: Key, action: Action, track_id: int | None = None,
          scope: Scope = "forward") -> dict[Key, int]:
    """``assign`` with the detection ``key`` corrected (see the module doc).
    ``track_id``: the track to ``assign`` to, or the ID of the ``new``
    track (unused for ``remove``). A correction that changes nothing
    returns an equal map."""
    out = dict(assign)
    source = out.get(key)
    frame = key[0]
    if action == "assign":
        if track_id is None or track_id not in set(out.values()):
            raise CorrectionError(f"There is no track {track_id}.")
        if track_id == source:
            return out
        if scope == "forward" and source is not None:
            mine = [k for k, t in out.items() if t == source and k[0] >= frame]
            theirs = [k for k, t in out.items() if t == track_id and k[0] >= frame]
            for k in mine:
                out[k] = track_id
            for k in theirs:
                out[k] = source
        else:
            for k in [k for k, t in out.items() if t == track_id and k[0] == frame]:
                if source is None:
                    del out[k]
                else:
                    out[k] = source
            out[key] = track_id
    elif action == "new":
        if track_id is None or track_id in set(out.values()):
            raise CorrectionError(f"Track {track_id} already exists.")
        if scope == "forward" and source is not None:
            for k in [k for k, t in out.items() if t == source and k[0] >= frame]:
                out[k] = track_id
        else:
            out[key] = track_id
    elif action == "remove":
        if source is None:
            return out
        if scope == "forward":
            for k in [k for k, t in out.items() if t == source and k[0] >= frame]:
                del out[k]
        else:
            del out[key]
    else:
        raise CorrectionError(f"Unknown correction {action!r}.")
    return out


def rebuild(tracking: PlayerTracking, assign: Mapping[Key, int]) -> PlayerTracking:
    """``tracking`` with its detections on the tracks ``assign`` gives
    (the rest untracked): observations, track summaries, untracked people
    and each frame's tracked count made again."""
    found = detections(tracking)
    missing = [k for k in assign if k not in found]
    if missing:
        raise CorrectionError(f"No detection {missing[0][1]} in frame {missing[0][0]}.")
    position = {f.frame_index: k for k, f in enumerate(tracking.frames)}
    observations = []
    for (frame, detection_id), track_id in assign.items():
        when, detection = found[(frame, detection_id)]
        observations.append(TrackObservation(track_id=track_id, frame_index=frame, pts=when.pts,
                                             time_s=when.time_s, detection=detection))
    observations.sort(key=lambda o: (o.frame_index, o.track_id))
    by_track: dict[int, list[TrackObservation]] = {}
    for o in observations:
        by_track.setdefault(o.track_id, []).append(o)
    tracks = []
    for track_id in sorted(by_track):
        rows = by_track[track_id]
        span = position.get(rows[-1].frame_index, 0) - position.get(rows[0].frame_index, 0) + 1
        tracks.append(summarise(track_id, rows, span))
    untracked = [FrameDetection(frame_index=k[0], pts=when.pts, time_s=when.time_s, detection=d)
                 for k, (when, d) in found.items() if k not in assign]
    untracked.sort(key=lambda u: (u.frame_index, u.detection.id))
    counts: dict[int, int] = {}
    for o in observations:
        counts[o.frame_index] = counts.get(o.frame_index, 0) + 1
    frames = [f.model_copy(update={"tracked": counts.get(f.frame_index, 0)}) for f in tracking.frames]
    return tracking.model_copy(update={"observations": observations, "tracks": tracks, "untracked": untracked,
                                       "frames": frames})

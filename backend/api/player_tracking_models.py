"""Request and stored-record models for tracking the people through the
frames around an incident (``backend.vision.tracking``).

The tracks belong to one stored incident, are computed in the background
from the incident's source video, and are saved next to the incident as
``player_tracks.json``. Every observation is a track ID, a frame (video
frame index, PTS and seconds, as in the incident record) and the detection
in that frame's source pixels.

The user can put a detection on another track by hand
(``TrackCorrection``, ``backend.vision.tracking.corrections``); the
record's ``result`` is then the corrected tracks, and the tracker's own
assignment is kept (``tracker_assignment``) so the corrections can be
undone and carried over to a new run.
"""

from __future__ import annotations

from datetime import datetime
from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field

from backend.vision.detection import BoundingBox
from backend.vision.tracking import PlayerTrack, PlayerTracking, TrackObservation

from .model_use import ModelUse

PLAYER_TRACKS_SCHEMA_VERSION = 1


class _Model(BaseModel):
    model_config = ConfigDict(extra="forbid")


class PlayerTrackRequest(_Model):
    #: The incident's source video, opened (``POST /api/incidents/{id}/open``)
    #: and probed.
    video_id: Annotated[str, Field(min_length=1, max_length=64)]
    #: Seconds tracked before and after the incident frame.
    before_s: Annotated[float, Field(ge=0, le=15)] = 4.0
    after_s: Annotated[float, Field(ge=0, le=15)] = 4.0
    #: BoT-SORT by default: it kept identities better than ByteTrack on
    #: SoccerNet GSR (docs/experiments/player-tracking.md).
    tracker: Literal["botsort", "bytetrack"] = "botsort"


class TrackCorrectionRequest(_Model):
    """Put the detection ``detection_id`` of frame ``frame_index`` on a
    track (``backend.vision.tracking.corrections``): ``assign`` to
    ``track_id``, a ``new`` track, or ``remove`` from its track;
    ``forward``: with the rest of its track from this frame on."""

    frame_index: int
    detection_id: Annotated[str, Field(min_length=1, max_length=64)]
    action: Literal["assign", "new", "remove"]
    track_id: int | None = None
    scope: Literal["frame", "forward"] = "forward"


class TrackCorrection(_Model):
    """A correction as made, in order, so it can be undone or made again."""

    frame_index: int
    detection_id: str
    #: The detection's box, to find it again after tracking again.
    box: BoundingBox
    action: Literal["assign", "new", "remove"]
    #: ``assign``: the track it was put on; ``new``: the track made for it.
    track_id: int | None = None
    scope: Literal["frame", "forward"] = "forward"
    #: The track the detection was on before (``None``: on none).
    from_track_id: int | None = None
    created_at: datetime


class PlayerTrackRecord(_Model):
    schema_version: Literal[1] = PLAYER_TRACKS_SCHEMA_VERSION
    incident_id: str
    created_at: datetime
    video_id: str
    request: PlayerTrackRequest
    #: The incident frame's index in the video.
    incident_frame_index: int
    #: First frames of new shots inside the window, where tracking started
    #: afresh, taken from the incident's camera track (``None``: there was
    #: no camera track, so cuts were not known in advance).
    cuts: list[int] | None = None
    #: The tracks, with ``corrections`` made.
    result: PlayerTracking
    #: Hand corrections of which track a detection is on, oldest first.
    corrections: list[TrackCorrection] = []
    #: When the tracks were last corrected or a correction undone.
    corrected_at: datetime | None = None
    #: The tracker's own ``(frame index, detection ID, track ID)`` per
    #: observation, kept from the first correction on (``None``: ``result``
    #: is the tracker's own).
    tracker_assignment: list[tuple[int, str, int]] | None = None
    #: Which models had a part in it, where the result does not say
    #: (``model_versions``); ``None``: from before this was kept.
    models: list[ModelUse] | None = None


class PlayerTrackProgress(_Model):
    done: int
    total: int


class PlayerTrackStatus(_Model):
    """``none``: never tracked. ``running``: tracking now (``progress``).
    ``done``: ``record`` holds the tracks. ``failed``: ``error`` says why
    (``record`` keeps any earlier tracks). While a job runs ``record`` is
    left out, so polling stays cheap (the saved tracks, if any, are still at
    ``GET .../player-tracks/record``)."""

    state: Literal["none", "running", "done", "failed"]
    progress: PlayerTrackProgress | None = None
    error: str | None = None
    record: PlayerTrackRecord | None = None


class TrackedFrameObservations(_Model):
    """The tracked people in one frame, with each one's whole track summary."""

    frame_index: int
    pts: int
    time_s: float
    observations: list[TrackObservation]
    tracks: list[PlayerTrack]

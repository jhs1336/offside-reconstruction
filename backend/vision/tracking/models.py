"""Tracking results: every observation of every tracked person.

An **observation** is one person seen in one frame: the track's ID, the
frame's timestamp (video frame index, PTS and seconds) and the detection
itself (box, role, scores) exactly as the detector gave it, in that frame's
source pixels. A **track** is the list of one person's observations, under
one ID, from the frame the tracker first saw them to the last. IDs are
unique within one result only. People detected but on no track (seen too
briefly to start one, or never matched) are kept too (``untracked``), so a
user can put them on a track by hand (``corrections``).
"""

from __future__ import annotations

from datetime import datetime
from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field

from ..detection.classes import DetectionClass
from ..detection.models import Detection, DetectorInfo

SCHEMA_VERSION = 1


class _Model(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")


class FrameTime(_Model):
    """When a frame is: its index in the video (presentation order), its
    presentation timestamp and its time in seconds from the video's start."""

    frame_index: int
    pts: int
    time_s: float


class TrackObservation(_Model):
    track_id: int
    frame_index: int
    pts: int
    time_s: float
    detection: Detection


class FrameDetection(_Model):
    """A detected person on no track, in one frame."""

    frame_index: int
    pts: int
    time_s: float
    detection: Detection


class PlayerTrack(_Model):
    track_id: int
    #: The role most of the track's detections give, weighted by their
    #: scores: the sum over observations of each role's score, highest
    #: first (``class_votes``). One frame's role can be wrong; the track's
    #: is more reliable, but it is not a correction of any detection.
    class_name: DetectionClass
    class_votes: dict[DetectionClass, float]
    first_frame_index: int
    last_frame_index: int
    first_time_s: float
    last_time_s: float
    observations: int
    #: Frames between the first and the last in which the tracker did not
    #: see this person (occluded, missed, or briefly out of the picture).
    missing_frames: int
    mean_confidence: float


class TrackerInfo(_Model):
    name: Literal["bytetrack", "botsort"]
    #: Every setting of the tracker (``trackers.TrackerSettings``).
    settings: dict
    #: The settings of the second pass over the tracks (``refine``) and
    #: the appearance used; ``None`` when the tracks were not refined.
    refine: dict | None = None


class TrackedFrame(_Model):
    frame_index: int
    pts: int
    time_s: float
    #: People the detector found in this frame (above its keep threshold).
    detections: int
    #: Observations (tracked people) in this frame.
    tracked: int
    #: Whether the camera's motion from the previous frame was measured
    #: (``gmc``); false for the first frame.
    camera_motion: bool
    #: The tracker started afresh here (a cut to another camera).
    reset: bool = False


class PlayerTracking(_Model):
    schema_version: Literal[1] = SCHEMA_VERSION
    created_at: datetime
    tracker: TrackerInfo
    detector: DetectorInfo
    width: int
    height: int
    frames: list[TrackedFrame]
    tracks: list[PlayerTrack]
    #: Every observation, ordered by frame and then by track ID.
    observations: list[TrackObservation]
    #: Detected people on no track, ordered by frame and then by detection
    #: ID (empty in results made before they were kept).
    untracked: list[FrameDetection] = []
    warnings: list[str] = []
    elapsed_s: Annotated[float, Field(ge=0)]

    def track(self, track_id: int) -> list[TrackObservation]:
        return [o for o in self.observations if o.track_id == track_id]

    def at(self, frame_index: int) -> list[TrackObservation]:
        return [o for o in self.observations if o.frame_index == frame_index]

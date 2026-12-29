"""Stored ground positions of an incident (``backend.vision.ground_positions``).

Three files, each beside the incident:

- ``ground_positions.json``: the incident frame's detected people, from
  their keypoints (and masks) and the frame's calibration, tied to the
  detections and calibration they were made from, so that a result of
  older ones is known to be stale;
- ``player_track_poses.json``: the keypoints of every tracked person, made
  by the tracking job while each frame was at hand;
- ``player_track_positions.json``: the tracked people's ground positions,
  from those keypoints and the camera track (one camera per frame), with
  hidden feet filled in and jumps found along each track.
"""

from __future__ import annotations

from datetime import datetime
from typing import Literal

from pydantic import BaseModel, ConfigDict

from backend.vision.ground_positions.models import FrameGroundPositions, PoseModelInfo, TrackGroundPositions

GROUND_SCHEMA_VERSION = 1


class _Model(BaseModel):
    model_config = ConfigDict(extra="forbid")


class FrameGroundRecord(_Model):
    schema_version: Literal[1] = GROUND_SCHEMA_VERSION
    incident_id: str
    created_at: datetime
    #: The detections used: their record's ``created_at`` and
    #: ``corrected_at``, and the frame's pixel hash.
    detections_created_at: datetime
    detections_corrected_at: datetime | None = None
    pixel_sha256: str
    #: The calibration used (its ``updated_at``).
    calibration_updated_at: datetime
    result: FrameGroundPositions


class FrameGroundStatus(_Model):
    """``none``: never estimated. ``current``: ``record`` matches the saved
    detections and calibration. ``stale``: either changed since; estimate
    again."""

    state: Literal["none", "current", "stale"]
    record: FrameGroundRecord | None = None


class DetectionPose(_Model):
    """Keypoints of a detected person on no track."""

    frame_index: int
    detection_id: str
    points: list[tuple[float, float, float]]


class TrackPose(_Model):
    track_id: int
    frame_index: int
    #: The detection the keypoints are of, so they follow it when a track
    #: is corrected (``None`` in records made before it was kept).
    detection_id: str | None = None
    #: ``(u, v, confidence)`` per keypoint (``TrackPoseRecord.pose_model.keypoints``).
    points: list[tuple[float, float, float]]


class TrackPoseRecord(_Model):
    schema_version: Literal[1] = GROUND_SCHEMA_VERSION
    incident_id: str
    created_at: datetime
    #: The tracking run the poses belong to (``PlayerTrackRecord.created_at``).
    tracks_created_at: datetime
    pose_model: PoseModelInfo
    #: Every Nth tracked frame was given poses.
    every: int
    poses: list[TrackPose]
    #: The keypoints of detected people on no track, in case one is put
    #: on a track by hand.
    untracked: list[DetectionPose] = []


class TrackGroundRecord(_Model):
    schema_version: Literal[1] = GROUND_SCHEMA_VERSION
    incident_id: str
    created_at: datetime
    tracks_created_at: datetime
    #: The camera track used (``CameraTrackRecord.created_at``).
    camera_track_created_at: datetime
    result: TrackGroundPositions

    @property
    def jumps_by_gravity(self) -> bool:
        """Whether who is in the air was read from gravity (``flights``). Older
        records read it from the feet alone, and missed about four in ten."""
        return "flights" in (self.result.settings.values.get("temporal") or {})


class TrackGroundStatus(_Model):
    """``none``: never estimated. ``current``: of the saved tracks and camera
    track. ``stale``: either changed since. ``unavailable``: ``reason`` says
    what is missing (tracks with poses, a camera track)."""

    state: Literal["none", "current", "stale", "unavailable"]
    reason: str | None = None
    record: TrackGroundRecord | None = None

"""Multi-object tracking of the people on the pitch.

Detection (``backend.vision.detection``) finds the people in one frame;
tracking decides which detections in successive frames are the same
person, and gives each person one ID for as long as they can be followed.

- ``trackers``: ByteTrack and BoT-SORT (``Tracker`` with ``BYTETRACK`` or
  ``BOTSORT`` settings), fed one frame of detections at a time;
- ``kalman``: their constant-velocity box filters; ``matching``: costs and
  the assignment; ``gmc``: the camera's motion between frames (BoT-SORT);
- ``pipeline``: detector and tracker over a run of video frames, giving a
  ``PlayerTracking`` (``models``): every observation's track ID, frame
  timestamp and detection;
- ``appearance`` and ``reid_head``: appearance embeddings of people;
  ``refine``: the second pass over finished tracks that joins the pieces of
  one person by them;
- ``corrections``: which track a detection is on, set by hand;
- ``overlay``: tracks drawn over a frame.

The comparison of the two trackers is in docs/experiments/player-tracking.md,
tracking through occlusion in docs/experiments/tracking-occlusion.md.

Command line: ``python -m backend.vision.tracking VIDEO --start S --seconds S``.
"""

from .gmc import GmcResult, GmcSettings, SparseFlowGmc
from .kalman import XyahKalman, XywhKalman
from .models import FrameTime, PlayerTrack, PlayerTracking, TrackedFrame, TrackerInfo, TrackObservation
from .pipeline import source_frames, track_frames
from .trackers import (
    BOTSORT,
    BOTSORT_TUNED,
    BYTETRACK,
    BYTETRACK_TUNED,
    TRACKERS,
    Track,
    Tracker,
    TrackerSettings,
    settings_for,
)

__all__ = [
    "BOTSORT",
    "BOTSORT_TUNED",
    "BYTETRACK",
    "BYTETRACK_TUNED",
    "TRACKERS",
    "FrameTime",
    "GmcResult",
    "GmcSettings",
    "PlayerTrack",
    "PlayerTracking",
    "SparseFlowGmc",
    "Track",
    "TrackObservation",
    "TrackedFrame",
    "Tracker",
    "TrackerInfo",
    "TrackerSettings",
    "XyahKalman",
    "XywhKalman",
    "settings_for",
    "source_frames",
    "track_frames",
]

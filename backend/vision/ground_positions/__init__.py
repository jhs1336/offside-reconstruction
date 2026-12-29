"""Where each person stands on the pitch: from their feet, not their box.

The bottom of a person's box is not where they stand: it is the lowest
pixel of either foot (or of a leg stretched towards the camera), and boxes
are loose by a few pixels, which at broadcast distance is tens of
centimetres along the view. Instead:

1. ``pose``: 2D body keypoints of each detected person (SynthPose,
   ViTPose-B with foot markers: heels, toes, malleoli);
2. ``skeleton``: which of them are feet, and how high each sits above the
   pitch when the foot is flat;
3. ``contact``: the feet seen clearly, each put on the pitch through the
   calibration at its height, and the person midway between them; when
   the feet are hidden, the hips, the lowest band of the segmentation mask
   or the box, whichever is predicted surest, each with its measured,
   larger error;
4. ``projection``: image points to the pitch at a height (the full camera
   when the calibration has one, the homography and image scale when not);
5. ``models``: the stored result, with each position's covariance;
6. ``temporal`` and ``track``: along a track, hidden feet filled from the
   frames around them, and lifted feet found and measured;
7. ``flights``: jumps, from the whole body's movement under gravity, with the
   chance of each: while airborne the horizontal ground projection is kept apart
   from the feet, which are above it.

Measured on SoccerNet GSR in docs/experiments/ground-positions.md.

Command line: ``python -m backend.vision.ground_positions IMAGE --calibration CAL.json``.
"""

from .contact import DEFAULT_CONTACT, FALLBACKS, MEASURED_ERRORS, ContactSettings, MethodError, frame_position
from .flights import DEFAULT_FLIGHTS, FlightSettings, covered, over_someone
from .frame import locate_frame, people_of, pose_models
from .models import (
    AirborneSpan,
    FootPosition,
    FrameGroundPositions,
    GroundMethod,
    GroundPosition,
    PersonPose,
    PoseModelInfo,
    ProjectionInfo,
    TrackGroundPosition,
    TrackGroundPositions,
)
from .networks import DEFAULT_NETWORK, NETWORKS, contact_for, pose_network, temporal_for
from .pose import PoseEstimator, PoseSettings
from .projection import GroundProjector
from .temporal import DEFAULT_TEMPORAL, TemporalSettings
from .track import TrackInput, TrackResult, crowding, locate_track, locate_tracks, to_models

__all__ = [
    "DEFAULT_CONTACT",
    "DEFAULT_FLIGHTS",
    "DEFAULT_NETWORK",
    "DEFAULT_TEMPORAL",
    "FALLBACKS",
    "MEASURED_ERRORS",
    "NETWORKS",
    "AirborneSpan",
    "ContactSettings",
    "FlightSettings",
    "FootPosition",
    "FrameGroundPositions",
    "GroundMethod",
    "GroundPosition",
    "GroundProjector",
    "MethodError",
    "PersonPose",
    "PoseEstimator",
    "PoseModelInfo",
    "PoseSettings",
    "ProjectionInfo",
    "TemporalSettings",
    "TrackGroundPosition",
    "TrackGroundPositions",
    "TrackInput",
    "TrackResult",
    "contact_for",
    "covered",
    "crowding",
    "frame_position",
    "locate_frame",
    "locate_track",
    "locate_tracks",
    "over_someone",
    "people_of",
    "pose_models",
    "pose_network",
    "temporal_for",
    "to_models",
]

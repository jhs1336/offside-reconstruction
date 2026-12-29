"""Following a moving broadcast camera through a shot.

One calibrated frame is not enough once the camera pans, tilts or zooms:
the incident frame's calibration says nothing about the frame a second
later. This package gives every frame of the shot around the incident its
own camera:

- **shot-cut detection** (``shots``): where the broadcast changes shot. The
  camera is never carried across a change; each shot is calibrated afresh.
  For now the analysis keeps to the one continuous shot around the
  incident; following the camera across shot changes, and more complex
  transitions, are planned;
- **broadcast graphics** (``graphics``): the score and logos, which stay
  still on screen and would otherwise pass for a still camera;
- **optical-flow feature tracking** (``flow``): how the picture moves from
  each frame to the next;
- **camera movement detection** (``motion``): whether the camera pans,
  tilts, zooms or stays still;
- **camera pose estimation at selected frames** (``keyframes``): the
  hybrid automatic calibration, at intervals, where the picture has moved
  or zoomed far, and where tracking was lost; the incident's saved
  calibration first;
- **one fit for the shot** (``solve``): a fixed camera centre and, per
  frame, rotation, focal length (the zoom) and lens, through the keyframes
  and the flow, with smooth interpolation where the features are lost
  (``interpolate``);
- **the painted lines of the whole shot** (``shot_lines``): the same camera
  fitted to the line pixels of all keyframes at once, those too weak to be
  calibrated alone included.

:func:`track_incident` runs it (``pipeline``); the result is a
:class:`~.models.CameraTrack`, and :func:`~.models.camera_at` or
:func:`~.interpolate.camera_at_time` gives the camera of any frame or
instant. The keyframe calibrator is passed in
(``keyframes.HybridKeyframes`` wraps the hybrid calibrator), so tests and
experiments can supply their own.
"""

from .flow import FlowSettings, FlowTracker, PairMotion
from .graphics import GraphicsSettings, graphics_mask
from .interpolate import camera_at_time, interpolate_poses
from .keyframes import (
    HybridKeyframes,
    KeyframeCalibration,
    KeyframeCalibrator,
    KeyframeSettings,
    keyframe_from_hybrid,
    keyframe_from_mapping,
    select_keyframes,
)
from .models import (
    CameraTrack,
    FrameMotion,
    MovementSummary,
    Shot,
    ShotBoundary,
    TrackedFrame,
    TrackKeyframe,
    camera_at,
    ground_start,
    holds_firmly,
)
from .motion import MovementSettings, classify, image_motion, is_static
from .pipeline import TrackingSettings, scan, track_clip, track_incident, track_shot, window
from .shots import ShotSettings, detect_boundaries, split_shots
from .solve import SolveSettings, solve_shot
from .source import ArrayFrames, FrameSource, ReaderFrames

__all__ = [
    "ArrayFrames",
    "CameraTrack",
    "FlowSettings",
    "FlowTracker",
    "FrameMotion",
    "FrameSource",
    "GraphicsSettings",
    "HybridKeyframes",
    "KeyframeCalibration",
    "KeyframeCalibrator",
    "KeyframeSettings",
    "MovementSettings",
    "MovementSummary",
    "PairMotion",
    "ReaderFrames",
    "Shot",
    "ShotBoundary",
    "ShotSettings",
    "SolveSettings",
    "TrackKeyframe",
    "TrackedFrame",
    "TrackingSettings",
    "camera_at",
    "camera_at_time",
    "classify",
    "detect_boundaries",
    "graphics_mask",
    "ground_start",
    "holds_firmly",
    "image_motion",
    "interpolate_poses",
    "is_static",
    "keyframe_from_hybrid",
    "keyframe_from_mapping",
    "scan",
    "select_keyframes",
    "solve_shot",
    "split_shots",
    "track_clip",
    "track_incident",
    "track_shot",
    "window",
]

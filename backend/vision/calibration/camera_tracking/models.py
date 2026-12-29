"""The camera through a shot, as the API returns and stores it.

World axes are the camera model's (``camera_model.camera``): ``X`` along the
pitch from the left goal line, ``Y`` up, ``Z`` across from the top
touchline, metres. Image pixels are the source video's, from the top-left
corner. Frames are named by their video frame index (presentation order)
and PTS.

A broadcast camera turns and zooms on a fixed mount, so one shot has one
camera centre (:attr:`CameraTrack.position_m`) and, per frame, a rotation,
a focal length and a lens coefficient (:class:`TrackedFrame`).
:func:`camera_at` rebuilds the :class:`~..camera_model.camera.Camera` of
any frame, and :func:`~.interpolate.camera_at_time` of any instant between
two frames.
"""

from __future__ import annotations

from typing import Literal

import numpy as np
from pydantic import BaseModel, ConfigDict, Field

from ..camera_model.camera import Camera
from ..models import Matrix3, PitchDimensions

Vector3 = tuple[float, float, float]
MotionKind = Literal["pan", "tilt", "zoom_in", "zoom_out"]
FrameSource = Literal["keyframe", "tracked", "extrapolated", "interpolated"]


class _Model(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")


class ShotBoundary(_Model):
    """Where one shot ends and the next begins.

    ``cut``: the picture changes from one frame to the next.
    ``transition``: it changes over several frames (a dissolve, or a
    graphic wiping across); the frames strictly between ``last_frame`` and
    ``first_frame`` belong to neither shot."""

    kind: Literal["cut", "transition"]
    #: Last frame of the earlier shot and first frame of the later one.
    last_frame: int
    first_frame: int
    #: Colour-histogram distance across the boundary (0 same, 1 disjoint).
    histogram_distance: float


class Shot(_Model):
    first_frame: int
    last_frame: int
    #: The shot holds the incident frame.
    contains_incident: bool = False
    #: The camera was tracked through this shot.
    analysed: bool = False


class FrameMotion(_Model):
    """How the picture moved from the previous frame to this one, from the
    tracked features alone (before any calibration)."""

    #: The features could be followed from the previous frame.
    tracked: bool
    #: Features that moved with the camera, and all features followed.
    inliers: int
    features: int
    #: Where the frame centre moved (source px) and how much the picture
    #: grew (1 = no zoom) and turned (degrees, clockwise positive).
    shift_px: tuple[float, float] = (0.0, 0.0)
    scale: float = 1.0
    rotation_deg: float = 0.0
    #: Above the movement thresholds (see ``motion``), after smoothing.
    moving: bool = False
    kinds: list[MotionKind] = []


class FrameUncertainty(_Model):
    """One-sigma uncertainties of a tracked frame's camera."""

    #: Of the focal length, as a fraction of it.
    focal_relative: float
    #: Of the rotation about the camera's own axes: tilt (image x), pan
    #: (image y) and roll (optical axis), degrees.
    rotation_deg: Vector3
    #: Where the visible pitch lands in the image (90th percentile over it,
    #: px): the frame's rotation and focal length and the shot's camera
    #: centre together, with their correlations.
    image_px: float


class TrackedFrame(_Model):
    index: int
    pts: int
    time_s: float
    #: ``keyframe``: calibrated directly, and consistent with the track.
    #: ``tracked``: followed by optical flow from keyframes on both sides.
    #: ``extrapolated``: followed from keyframes on one side only.
    #: ``interpolated``: the features were lost, so the camera is a smooth
    #: interpolation between the frames around it.
    source: FrameSource
    focal_px: float
    fov_deg: tuple[float, float]
    #: World to camera axes (OpenCV: x right, y down, z forward).
    rotation_world_to_camera: Matrix3
    lens_k: float
    pan_deg: float
    tilt_deg: float
    roll_deg: float
    #: Rates of change, from the solved cameras: degrees per second, and the
    #: zoom as the relative change of the focal length per second.
    pan_rate_deg_s: float = 0.0
    tilt_rate_deg_s: float = 0.0
    zoom_rate_s: float = 0.0
    motion: FrameMotion | None = None
    uncertainty: FrameUncertainty | None = None


class TrackKeyframe(_Model):
    """A frame calibrated directly, and what the track made of it."""

    index: int
    pts: int
    #: ``saved``: the incident's stored calibration (checked by the user).
    #: ``automatic``: the hybrid automatic calibration of this frame.
    source: Literal["saved", "automatic"]
    #: ``used``: part of the track. ``rejected``: disagreed with the rest
    #: of the shot. ``unreliable``: rated too low to use. ``failed``: no
    #: calibration was found.
    status: Literal["used", "rejected", "unreliable", "failed"]
    #: Why it was chosen: ``incident``, ``interval``, ``motion`` (the
    #: picture moved or zoomed a lot since the last keyframe),
    #: ``shot_end``, ``after_lost_tracking`` or ``retry`` (a neighbour of a
    #: keyframe that failed).
    reason: str
    confidence: str | None = None
    camera_rating: str | None = None
    #: How far the track's view of the pitch is from this calibration's
    #: (90th percentile over the visible pitch, px).
    disagreement_px: float | None = None
    note: str | None = None


class MovementSummary(_Model):
    """Whether and how the camera moved through the shot."""

    #: ``static``: the picture did not move; ``moving`` otherwise.
    label: Literal["static", "moving"]
    #: Share of frames whose picture moved.
    moving_share: float
    #: Ranges of the solved camera over the shot.
    pan_range_deg: float
    tilt_range_deg: float
    #: Longest over shortest focal length (1 = no zoom).
    zoom_ratio: float
    fov_range_deg: tuple[float, float]
    max_pan_rate_deg_s: float
    max_zoom_rate_s: float
    #: Frames whose picture panned, tilted, or zoomed in or out.
    kinds: dict[str, int] = {}


class LineFrame(_Model):
    """How one frame's painted lines agree with the shot's camera."""

    index: int
    #: Line pixels lying on their named marking, out of those the network
    #: named; on how many markings; and their RMS distance (px at 960 wide).
    points: int
    named: int
    markings: int
    rms_px: float | None = None


class TrackLines(_Model):
    """The camera was fitted to the painted lines of these frames together
    (``shot_lines``)."""

    frames: list[LineFrame]
    #: No frame could be calibrated reliably alone: the shot rests on their
    #: lines taken together.
    rescued: bool = False


class CameraTrack(_Model):
    status: Literal["ok", "failed"]
    image_width: int
    image_height: int
    frame_rate: float | None = None
    #: The frames that were examined (video frame indices), and the
    #: incident frame among them.
    window: tuple[int, int]
    incident_frame: int | None = None
    shots: list[Shot] = []
    boundaries: list[ShotBoundary] = []
    #: The shot the camera was tracked through.
    shot: Shot | None = None
    dimensions: PitchDimensions | None = None
    #: The camera centre, shared by every frame of the shot (world m), and
    #: its one-sigma uncertainty.
    position_m: Vector3 | None = None
    position_sigma_m: Vector3 | None = None
    movement: MovementSummary | None = None
    keyframes: list[TrackKeyframe] = []
    frames: list[TrackedFrame] = []
    #: ``None``: the track rests on the keyframes' own calibrations alone.
    lines: TrackLines | None = None
    #: Where the frames around it alone put the pitch in the incident frame,
    #: against its saved automatic calibration: the distance of the worst
    #: marking in view (px at 960 wide). ``None``: not worked out.
    saved_apart_px: float | None = None
    #: Frames the source repeats (identical to the one before), which
    #: show no new instant.
    repeated_frames: list[int] = []
    warnings: list[str] = []
    timings_ms: dict[str, float] = Field(default_factory=dict)

    def frame(self, index: int) -> TrackedFrame | None:
        """The tracked frame with this video frame index, if any."""
        if not self.frames:
            return None
        i = index - self.frames[0].index
        if 0 <= i < len(self.frames) and self.frames[i].index == index:
            return self.frames[i]
        return next((f for f in self.frames if f.index == index), None)


def camera_at(track: CameraTrack, frame: TrackedFrame) -> Camera:
    """The camera of one tracked frame."""
    if track.position_m is None:
        raise ValueError("The track has no camera.")
    return Camera(frame.focal_px, np.array(frame.rotation_world_to_camera), np.array(track.position_m),
                  track.image_width, track.image_height, frame.lens_k)


#: The share of the named paint that must lie on its marking, over the shot and
#: in the frame itself, for the shot's camera to be relied on in a frame that
#: cannot be calibrated alone (chosen in docs/experiments/shot-lines.md).
FIRM_SHOT = 0.95
FIRM_FRAME = 0.9


def holds_firmly(track: CameraTrack, frame: TrackedFrame) -> bool:
    """Whether the paint of the whole shot, and of ``frame``, lies where the
    shot's camera puts the markings. Not said of a rescued shot: the experiment
    held too few of them."""
    if track.lines is None or track.lines.rescued:
        return False
    own = next((f for f in track.lines.frames if f.index == frame.index), None)
    named = sum(f.named for f in track.lines.frames)
    return (own is not None and own.named > 0 and own.points >= FIRM_FRAME * own.named
            and sum(f.points for f in track.lines.frames) >= FIRM_SHOT * named)


def ground_start(track: CameraTrack, frame: TrackedFrame, dims: PitchDimensions) -> np.ndarray:
    """Where the track puts the pitch in this frame, as a homography from
    pitch ``(x, z, 1)`` for ``dims`` to the undistorted image: a start for
    calibrating the frame on its own. A pitch of another size than the
    track's is scaled to the track's, so its corners land where the track
    puts the track's corners."""
    h = camera_at(track, frame).ground_homography()
    if track.dimensions is None:
        return h
    scale = np.diag([track.dimensions.length / dims.length, track.dimensions.width / dims.width, 1.0])
    return h @ scale

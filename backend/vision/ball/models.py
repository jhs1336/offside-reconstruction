"""Ball detections and the ball's track.

Every coordinate is in the source pixels of the analysed frame (top-left
origin, as ``detection.models``).

A **detection** is one candidate the ball detector found in one frame: its
centre, its size (box width and height), the detector's confidence and the
frame's timestamp. A frame can have several candidates (the ball, and
things that look like it: a head, a sock, a white line, the penalty spot);
the tracker picks among them.

A **track point** is where the ball tracker puts the ball in one frame, and
how it knows. ``source`` is one of:

- **detected**: a detection was associated in that frame;
- **flow**: no detection, but the ball's last appearance was followed into
  this frame by optical flow;
- **interpolated**: neither, but the ball was detected again later on the
  same segment, so the smoother bridged the gap from both ends;
- **predicted**: neither, after the segment's last detection: the motion
  model's extrapolation, which grows less certain every frame.

The app's tracker (``path``) gives detected and interpolated points only; the
other two are in older tracks and from the frame-by-frame ``tracker``.

Only a detected point is the ball seen in that frame; the others must
never be used as if they were. ``uncertainty_px`` is the standard
deviation of the position the filter gives it, and ``reliability`` a 0-1
summary for display (lower for every kind of point that was not detected).
"""

from __future__ import annotations

from datetime import datetime
from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field

SCHEMA_VERSION = 1

Finite = Annotated[float, Field(allow_inf_nan=False)]


class _Model(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")


class BallDetection(_Model):
    #: The ball's centre, in source pixels.
    x: Finite
    y: Finite
    #: Its box width and height (pixels): its apparent size.
    width: Annotated[float, Field(ge=0, allow_inf_nan=False)]
    height: Annotated[float, Field(ge=0, allow_inf_nan=False)]
    #: The detector's score, 0 to 1. Not a probability: compare it only
    #: with thresholds measured for the same detector.
    confidence: Annotated[float, Field(ge=0, le=1)]
    #: When: the frame's index in the video, its PTS and its time (s).
    frame_index: int
    pts: int | None = None
    time_s: float | None = None

    @property
    def size(self) -> float:
        """Apparent diameter: the mean of the box's sides."""
        return (self.width + self.height) / 2


class BallDetectorInfo(_Model):
    name: str
    #: Weights file and its training, for provenance.
    weights: str | None = None
    trained_on: str | None = None
    device: str | None = None
    #: Candidates scoring below this are not kept at all.
    keep_threshold: float
    #: The measured display threshold (best top-1 F1 on validation clips).
    threshold: float | None = None
    settings: dict = {}


class BallFrameDetections(_Model):
    frame_index: int
    pts: int | None = None
    time_s: float | None = None
    image_size: tuple[int, int]  # (width, height)
    #: Candidates, most confident first.
    detections: list[BallDetection]
    elapsed_s: float | None = None
    #: The camera's motion from the previous frame to this one (a 2x3
    #: affine ``M | t`` as six numbers, row by row; ``None``: unknown or a
    #: cut), so that the ball's path can be followed with the camera's
    #: motion taken out.
    camera: tuple[float, float, float, float, float, float] | None = None
    #: Whether this frame starts a new shot (a cut).
    cut: bool = False


BallSource = Literal["detected", "flow", "interpolated", "predicted"]


class BallTrackPoint(_Model):
    frame_index: int
    pts: int | None = None
    time_s: float | None = None
    #: The tracker's position of the ball's centre (smoothed when the
    #: track was smoothed), in source pixels.
    x: Finite
    y: Finite
    source: BallSource
    #: Standard deviation of the position (pixels): the filter's, scaled so
    #: that two of them covered 86.5% of the errors on validation clips.
    uncertainty_px: Annotated[float, Field(ge=0, allow_inf_nan=False)]
    #: How often a point like this one (same kind; for a detection, a
    #: similar score; otherwise as many frames from a detection) was within
    #: 10 px of the ball on validation clips: 0.73-0.99 for detections,
    #: 0.17-0.54 for predictions.
    reliability: Annotated[float, Field(ge=0, le=1)]
    #: Velocity (pixels per frame) in the image, the camera's motion
    #: removed: the ball's own motion.
    velocity: tuple[Finite, Finite] = (0.0, 0.0)
    #: Apparent diameter (pixels): from the detection, else carried.
    size: float | None = None
    #: The associated detection (``detected`` points only).
    detection: BallDetection | None = None
    #: Frames since the last detection (0 for a detected point); for an
    #: interpolated point, frames to the nearer detection on either side.
    frames_since_detection: int = 0
    #: Which of the track's segments it is on (a segment ends where the
    #: ball was lost, or at a cut).
    segment: int = 0
    #: Whether the tracker's kick rule took this detection: the ball left
    #: its predicted path (kicked, deflected, or a wrong association).
    kick: bool = False


class BallTrackSegment(_Model):
    segment: int
    first_frame_index: int
    last_frame_index: int
    detected: int
    flow: int
    interpolated: int
    predicted: int


class BallTrack(_Model):
    schema_version: Literal[1] = SCHEMA_VERSION
    created_at: datetime
    detector: BallDetectorInfo
    #: Every setting of the tracker (``tracker.BallTrackerSettings``).
    tracker: dict
    first_frame_index: int
    last_frame_index: int
    fps: float
    #: One point per frame where the tracker has the ball; frames where it
    #: has lost it (or never found it) have none.
    points: list[BallTrackPoint]
    segments: list[BallTrackSegment]
    #: Every frame's raw candidates, so the user can see what the tracker
    #: chose from (and what it rejected).
    frames: list[BallFrameDetections]
    warnings: list[str] = []
    elapsed_s: float | None = None

    def at(self, frame_index: int) -> BallTrackPoint | None:
        for p in self.points:
            if p.frame_index == frame_index:
                return p
        return None

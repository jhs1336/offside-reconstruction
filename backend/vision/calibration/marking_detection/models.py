"""Settings and results for classical pitch-marking detection.

Coordinates in results are source-image pixels ``(u, v)``: origin at the
top-left corner of the frame, ``u`` to the right, ``v`` down. Detection runs
on a copy resized to ``working_width``; every pixel-valued setting below is
measured at that working size, so the detector behaves the same on 720p and
1080p frames.
"""

from __future__ import annotations

from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field

Positive = Annotated[float, Field(gt=0)]


class _Model(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")


class DetectionSettings(_Model):
    """Tunable parameters. Defaults were chosen on the SoccerNet calibration
    dev split; see ``docs/experiments`` for the comparison behind them."""

    #: Width the frame is resized to before detection.
    working_width: Annotated[int, Field(ge=320, le=4096)] = 960

    # Field (grass) mask.
    #: OpenCV hue range (0-179) counted as grass. Wide on purpose: grass in
    #: shade is much bluer than grass in sun within the same frame.
    grass_hue: tuple[int, int] = (28, 95)
    grass_min_saturation: Annotated[int, Field(ge=0, le=255)] = 30
    grass_min_value: Annotated[int, Field(ge=0, le=255)] = 25
    #: Grass regions smaller than this fraction of the largest one are dropped.
    field_keep_fraction: Annotated[float, Field(ge=0, le=1)] = 0.15
    #: Growth of the field mask, as a fraction of the width, so touchlines on
    #: the edge of the grass stay inside it.
    field_dilate_fraction: Annotated[float, Field(ge=0, le=0.1)] = 0.01
    #: Below this share of the frame the grass mask is not trusted and the
    #: whole frame is searched instead.
    field_min_fraction: Annotated[float, Field(ge=0, le=1)] = 0.15

    # Ridge (thin bright line) detection.
    ridge_sigmas: tuple[Positive, ...] = (1.0, 1.6, 2.6)
    #: Hysteresis thresholds on the scale-normalised ridge strength: pixels
    #: above ``ridge_low`` are kept when connected to one above ``ridge_high``.
    ridge_low: Positive = 4.0
    ridge_high: Positive = 8.0
    #: A line pixel must be this many grey levels brighter than the median
    #: of the ``background_window`` square around it. Paint is brighter than
    #: the grass; the sunlit gap between two shadows is a ridge too, but is
    #: only as bright as the grass.
    min_contrast: Annotated[float, Field(ge=0)] = 8.0
    background_window: Annotated[int, Field(ge=3)] = 31

    # Texture suppression.
    #: Side of the square window, in pixels.
    texture_window: Annotated[int, Field(ge=5)] = 35
    #: A window holding more than this many lines' worth of centreline
    #: pixels, after discounting pixels that share one orientation, is
    #: texture (crowd, net, text) rather than isolated markings.
    texture_max_lines: Positive = 1.5
    #: Centreline fragments spanning fewer pixels than this are dropped.
    min_fragment_px: Annotated[int, Field(ge=1)] = 6

    # Straight segments.
    hough_threshold: Annotated[int, Field(ge=1)] = 15
    hough_min_length_px: Annotated[int, Field(ge=2)] = 20
    hough_max_gap_px: Annotated[int, Field(ge=0)] = 6
    merge_angle_deg: Positive = 2.0
    merge_distance_px: Positive = 2.5
    merge_gap_px: Annotated[float, Field(ge=0)] = 25.0
    #: Centreline points within this distance of a segment are used to refit it.
    refit_band_px: Positive = 1.5
    min_segment_length_px: Positive = 25.0

    # Junctions.
    junction_min_angle_deg: Annotated[float, Field(gt=0, lt=90)] = 15.0
    #: How far beyond a segment's end a junction may lie and still count.
    junction_reach_px: Annotated[float, Field(ge=0)] = 15.0
    #: Junctions closer than this are merged into one.
    junction_merge_px: Annotated[float, Field(ge=0)] = 4.0


DEFAULT_SETTINGS = DetectionSettings()


class LineSegment(_Model):
    """A straight piece of a detected marking. Curved markings (circles,
    arcs) come out as chains of short segments."""

    id: int
    u1: float
    v1: float
    u2: float
    v2: float
    length_px: float
    #: Direction in degrees, in [0, 180), measured from the +u axis towards +v.
    angle_deg: float
    #: Share of the segment's length backed by detected centreline pixels.
    support: Annotated[float, Field(ge=0, le=1)]


class Junction(_Model):
    """Where two detected segments meet or cross: a candidate landmark.

    ``kind`` says where the crossing lies on each segment: ``L`` at an end
    of both (a corner), ``T`` at an end of one and inside the other, ``X``
    inside both.
    """

    u: float
    v: float
    kind: Literal["L", "T", "X"]
    segment_ids: tuple[int, int]
    #: Angle between the two segments in the image, in (0, 90] degrees.
    angle_deg: float


class MarkingDetection(_Model):
    method: Literal["classical_ridge"] = "classical_ridge"
    image_width: int
    image_height: int
    #: Source pixels per working pixel.
    scale: float
    #: Share of the frame classed as playing field.
    field_fraction: float
    #: True when too little grass was found and the whole frame was searched.
    field_fallback: bool
    segments: list[LineSegment]
    junctions: list[Junction]
    warnings: list[str] = []
    settings: DetectionSettings

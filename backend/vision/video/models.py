"""Data models for video inspection results.

Timing convention
-----------------
Every timestamp is stored as an integer presentation timestamp (PTS) in the
units of its stream's ``time_base`` (a rational number of seconds per tick).
Seconds values are derived from ``pts * time_base`` for convenience only.
No timestamp in this module is derived from ``frame_index / frame_rate``.
"""

from __future__ import annotations

from fractions import Fraction

from pydantic import BaseModel, ConfigDict


class _Frozen(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")


class Rational(_Frozen):
    """An exact rational number, e.g. a time base of 1/90000 s per tick."""

    numerator: int
    denominator: int

    @classmethod
    def from_fraction(cls, value: Fraction) -> Rational:
        return cls(numerator=value.numerator, denominator=value.denominator)

    def to_fraction(self) -> Fraction:
        return Fraction(self.numerator, self.denominator)

    def __float__(self) -> float:
        return self.numerator / self.denominator


class SourceFile(_Frozen):
    path: str
    size_bytes: int


class ProbeTool(_Frozen):
    """Library versions that produced this probe, for reproducibility."""

    pyav_version: str
    libavformat_version: str
    libavcodec_version: str


class ContainerInfo(_Frozen):
    format_name: str
    format_long_name: str | None
    #: Container-level duration across all streams, if declared.
    duration_s: float | None
    #: Container-level start time across all streams, if declared.
    start_time_s: float | None
    bit_rate: int | None


class VideoStreamInfo(_Frozen):
    """Declared metadata for the analysed video stream (from headers)."""

    index: int
    codec_name: str
    codec_long_name: str | None
    profile: str | None
    pixel_format: str | None
    width: int
    height: int
    sample_aspect_ratio: Rational | None
    display_aspect_ratio: Rational | None
    #: Clockwise display rotation in degrees from the display matrix, if any.
    rotation_degrees: int | None
    time_base: Rational
    start_pts: int | None
    start_time_s: float | None
    duration_pts: int | None
    duration_s: float | None
    #: Frame count declared in the container; None when not declared.
    declared_frame_count: int | None
    #: FFmpeg ``avg_frame_rate``: declared average rate, nominal only.
    average_frame_rate: Rational | None
    #: FFmpeg ``r_frame_rate``: lowest rate that represents all timestamps.
    base_frame_rate: Rational | None
    #: FFmpeg's best guess at the rate; nominal only.
    guessed_frame_rate: Rational | None
    bit_rate: int | None


class AudioStreamInfo(_Frozen):
    index: int
    codec_name: str
    codec_long_name: str | None
    sample_rate: int | None
    channels: int | None
    channel_layout: str | None
    sample_format: str | None
    time_base: Rational
    start_time_s: float | None
    duration_s: float | None
    bit_rate: int | None


class FrameTiming(_Frozen):
    """Measured timing of every decoded frame of the video stream.

    Built from the decoder's output, so it reflects the frames a later
    extraction step will actually see, in presentation order.
    """

    time_base: Rational
    #: PTS of each decoded frame in decoder output order. None where the
    #: decoder reported no timestamp; such frames are never given an
    #: invented one.
    pts: list[int | None]
    frame_count: int
    frames_missing_pts: int
    earliest_pts: int | None
    latest_pts: int | None
    earliest_time_s: float | None
    latest_time_s: float | None
    #: latest - earliest + duration of the last frame.
    presented_duration_s: float | None
    #: Where the last frame's duration came from: the frame itself, or the
    #: median frame interval when the frame did not carry a duration.
    last_frame_duration_source: str | None
    min_frame_interval_s: float | None
    median_frame_interval_s: float | None
    max_frame_interval_s: float | None
    #: Frames per second measured from PTS, not from header metadata.
    measured_frame_rate: float | None
    #: True when frame intervals vary by more than one time-base tick.
    is_variable_frame_rate: bool
    #: Consecutive frames whose PTS did not increase (duplicate or backwards).
    non_increasing_pts_count: int


class VideoProbe(_Frozen):
    """Everything known about an imported video before any processing."""

    schema_version: int = 1
    source: SourceFile
    tool: ProbeTool
    container: ContainerInfo
    video: VideoStreamInfo
    audio: list[AudioStreamInfo]
    frame_timing: FrameTiming
    #: Human-readable notes on anything irregular (VFR, offsets, mismatches).
    warnings: list[str]

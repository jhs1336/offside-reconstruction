"""Inspect a video file with PyAV and measure real frame timing.

Header metadata (codec, size, declared frame rate) comes from the container.
Frame timing comes from decoding every frame of the video stream and reading
each frame's PTS. Decoding the whole stream costs time on long files, but it
is the only way to see the timestamps a later extraction step will see.
"""

from __future__ import annotations

from fractions import Fraction
from pathlib import Path

import av
from av.error import FFmpegError

from .models import (
    AudioStreamInfo,
    ContainerInfo,
    FrameTiming,
    ProbeTool,
    Rational,
    SourceFile,
    VideoProbe,
    VideoStreamInfo,
)
from .timing import pts_to_seconds, summarize_frame_timing

# Container-level start_time and duration are in AV_TIME_BASE units (µs).
_AV_TIME_BASE = Fraction(1, av.time_base)


class VideoProbeError(RuntimeError):
    """The file could not be inspected as a video."""


def _rational(value: Fraction | None) -> Rational | None:
    if value is None or value == 0:
        return None
    return Rational.from_fraction(Fraction(value))


def _seconds(ticks: int | None, time_base: Fraction) -> float | None:
    return None if ticks is None else pts_to_seconds(ticks, time_base)


def _version(lib: str) -> str:
    version = av.library_versions.get(lib)
    return ".".join(str(part) for part in version) if version else "unknown"


def _select_video_stream(container, index: int | None):
    videos = list(container.streams.video)
    if not videos:
        raise VideoProbeError("File has no video stream.")
    if index is not None:
        for stream in videos:
            if stream.index == index:
                return stream
        raise VideoProbeError(f"No video stream with index {index}.")
    # Skip embedded cover art, then prefer the stream flagged as default.
    candidates = [s for s in videos if not s.disposition & av.stream.Disposition.attached_pic]
    candidates = candidates or videos
    for stream in candidates:
        if stream.disposition & av.stream.Disposition.default:
            return stream
    return candidates[0]


def _video_info(stream, rotation: int | None) -> VideoStreamInfo:
    ctx = stream.codec_context
    tb = Fraction(stream.time_base)
    pix_fmt = getattr(ctx, "pix_fmt", None) or (ctx.format.name if ctx.format else None)
    return VideoStreamInfo(
        index=stream.index,
        codec_name=ctx.name,
        codec_long_name=ctx.codec.long_name if ctx.codec else None,
        profile=ctx.profile or None,
        pixel_format=pix_fmt,
        width=ctx.width,
        height=ctx.height,
        sample_aspect_ratio=_rational(stream.sample_aspect_ratio),
        display_aspect_ratio=_rational(stream.display_aspect_ratio),
        rotation_degrees=rotation,
        time_base=Rational.from_fraction(tb),
        start_pts=stream.start_time,
        start_time_s=_seconds(stream.start_time, tb),
        duration_pts=stream.duration,
        duration_s=_seconds(stream.duration, tb),
        declared_frame_count=stream.frames or None,
        average_frame_rate=_rational(stream.average_rate),
        base_frame_rate=_rational(stream.base_rate),
        guessed_frame_rate=_rational(stream.guessed_rate),
        bit_rate=ctx.bit_rate or None,
    )


def _audio_info(stream) -> AudioStreamInfo:
    ctx = stream.codec_context
    tb = Fraction(stream.time_base)
    layout = getattr(ctx, "layout", None)
    return AudioStreamInfo(
        index=stream.index,
        codec_name=ctx.name,
        codec_long_name=ctx.codec.long_name if ctx.codec else None,
        sample_rate=ctx.sample_rate or None,
        channels=(layout.nb_channels if layout else None) or None,
        channel_layout=layout.name if layout else None,
        sample_format=ctx.format.name if ctx.format else None,
        time_base=Rational.from_fraction(tb),
        start_time_s=_seconds(stream.start_time, tb),
        duration_s=_seconds(stream.duration, tb),
        bit_rate=ctx.bit_rate or None,
    )


def _decode_timing(container, stream) -> tuple[list[int | None], int | None, int | None]:
    """Decode every frame; return (pts list, last frame duration, rotation)."""
    stream.codec_context.thread_type = "AUTO"
    stream_tb = Fraction(stream.time_base)
    pts: list[int | None] = []
    last_duration: int | None = None
    rotation: int | None = None
    try:
        for frame in container.decode(stream):
            frame_tb = Fraction(frame.time_base) if frame.time_base else stream_tb
            if frame.pts is None:
                # Recorded as missing. Never filled in from frame_index / fps.
                pts.append(None)
            elif frame_tb == stream_tb:
                pts.append(frame.pts)
            else:
                # Defensive: express every PTS in the stream's time base.
                pts.append(round(frame.pts * frame_tb / stream_tb))
            last_duration = frame.duration or None
            if rotation is None:
                rotation = int(frame.rotation) if frame.rotation else 0
    except FFmpegError as exc:
        raise VideoProbeError(f"Decoding failed after {len(pts)} frames: {exc}") from exc
    if not pts:
        raise VideoProbeError("Video stream decoded to zero frames.")
    return pts, last_duration, rotation


def _warnings(video: VideoStreamInfo, timing: FrameTiming, container: ContainerInfo) -> list[str]:
    notes: list[str] = []
    if timing.earliest_time_s is not None and abs(timing.earliest_time_s) > 1e-9:
        notes.append(
            f"First frame is presented at {timing.earliest_time_s:.6f} s, not 0. "
            "Timestamps are kept as-is."
        )
    if timing.is_variable_frame_rate:
        notes.append(
            "Variable frame rate: frame intervals range from "
            f"{timing.min_frame_interval_s:.6f} s to {timing.max_frame_interval_s:.6f} s."
        )
    if video.average_frame_rate and timing.measured_frame_rate:
        declared = float(video.average_frame_rate)
        if abs(declared - timing.measured_frame_rate) / declared > 0.01:
            notes.append(
                f"Declared average frame rate {declared:.3f} fps differs from the "
                f"rate measured from PTS ({timing.measured_frame_rate:.3f} fps)."
            )
    if video.declared_frame_count and video.declared_frame_count != timing.frame_count:
        notes.append(
            f"Container declares {video.declared_frame_count} frames; "
            f"{timing.frame_count} were decoded."
        )
    if timing.frames_missing_pts:
        notes.append(f"{timing.frames_missing_pts} decoded frames have no PTS.")
    if timing.non_increasing_pts_count:
        notes.append(
            f"{timing.non_increasing_pts_count} frames have a PTS that does not "
            "increase over the previous frame."
        )
    if video.rotation_degrees:
        notes.append(
            f"Display rotation of {video.rotation_degrees} degrees. Decoded frames "
            "are not rotated; width and height are the stored (unrotated) size."
        )
    sar = video.sample_aspect_ratio
    if sar and sar.numerator != sar.denominator:
        notes.append(f"Non-square pixels (sample aspect ratio {sar.numerator}:{sar.denominator}).")
    if (
        container.duration_s is not None
        and timing.presented_duration_s is not None
        and timing.median_frame_interval_s
        and abs(container.duration_s - timing.presented_duration_s)
        > 2 * timing.median_frame_interval_s
    ):
        notes.append(
            f"Container duration ({container.duration_s:.3f} s) differs from the "
            f"duration covered by decoded frames ({timing.presented_duration_s:.3f} s)."
        )
    return notes


def probe_video(path: str | Path, *, video_stream_index: int | None = None) -> VideoProbe:
    """Inspect ``path`` and measure the PTS of every video frame.

    Raises :class:`VideoProbeError` if the file is missing, unreadable, has
    no video stream, or decodes to no frames.
    """
    source = Path(path)
    if not source.is_file():
        raise VideoProbeError(f"Not a file: {source}")

    try:
        container = av.open(str(source), mode="r")
    except FFmpegError as exc:
        raise VideoProbeError(f"Could not open {source.name}: {exc}") from exc

    with container:
        stream = _select_video_stream(container, video_stream_index)
        audio = [_audio_info(s) for s in container.streams.audio]
        container_info = ContainerInfo(
            format_name=container.format.name,
            format_long_name=container.format.long_name,
            duration_s=_seconds(container.duration, _AV_TIME_BASE),
            start_time_s=_seconds(container.start_time, _AV_TIME_BASE),
            bit_rate=container.bit_rate or None,
        )
        pts, last_duration, rotation = _decode_timing(container, stream)
        video = _video_info(stream, rotation)

    timing = summarize_frame_timing(pts, video.time_base.to_fraction(), last_duration)

    return VideoProbe(
        source=SourceFile(path=str(source.resolve()), size_bytes=source.stat().st_size),
        tool=ProbeTool(
            pyav_version=av.__version__,
            libavformat_version=_version("libavformat"),
            libavcodec_version=_version("libavcodec"),
        ),
        container=container_info,
        video=video,
        audio=audio,
        frame_timing=timing,
        warnings=_warnings(video, timing, container_info),
    )

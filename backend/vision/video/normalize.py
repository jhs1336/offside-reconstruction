"""Decide whether an input needs normalizing, and remux it with FFmpeg.

Normalization here means a lossless remux (stream copy) into a container
that seeks reliably (MP4, or Matroska for codecs MP4 cannot hold). It keeps
the original timestamps (``-copyts``) and never re-encodes, resamples the
frame rate, or modifies the source file. The output is re-probed and its
frame timestamps are checked against the source before it is returned.

Files whose frames lack PTS, or whose PTS go backwards, are reported as
unsupported: fixing them would mean inventing timestamps.
"""

from __future__ import annotations

import os
import shutil
import subprocess
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict

from .models import VideoProbe
from .probe import probe_video

NormalizationAction = Literal["none", "remux", "unsupported"]

#: Container format names (as reported by FFmpeg) that seek reliably.
SEEKABLE_FORMATS = frozenset({"mov,mp4,m4a,3gp,3g2,mj2", "matroska,webm"})

#: Codecs the MP4 muxer accepts by stream copy. Anything else goes to MKV.
MP4_VIDEO_CODECS = frozenset({"h264", "hevc", "av1", "mpeg4", "mpeg2video", "vp9", "mjpeg"})
MP4_AUDIO_CODECS = frozenset({"aac", "mp3", "ac3", "eac3", "opus", "alac", "flac"})


class NormalizationError(RuntimeError):
    """FFmpeg failed, or its output did not preserve the source timing."""


class _Frozen(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")


class NormalizationAssessment(_Frozen):
    action: NormalizationAction
    reasons: list[str]
    #: File extension the remux would produce, when action == "remux".
    target_extension: str | None


class NormalizationResult(_Frozen):
    source_path: str
    output_path: str
    action: Literal["remux"]
    ffmpeg_command: list[str]
    output_probe: VideoProbe
    #: Largest per-frame difference between source and output PTS, seconds.
    max_timestamp_difference_s: float


def assess_normalization(probe: VideoProbe) -> NormalizationAssessment:
    timing = probe.frame_timing
    if timing.frames_missing_pts or timing.non_increasing_pts_count:
        return NormalizationAssessment(
            action="unsupported",
            reasons=[
                "Frame timestamps are missing or out of order; remuxing would "
                "require generating new timestamps, which this project does not do."
            ],
            target_extension=None,
        )

    if probe.container.format_name in SEEKABLE_FORMATS:
        return NormalizationAssessment(
            action="none",
            reasons=[
                f"The '{probe.container.format_name}' container already seeks reliably "
                "and its timestamps are intact, so the original file can be used as-is."
            ],
            target_extension=None,
        )

    mp4_ok = probe.video.codec_name in MP4_VIDEO_CODECS and all(
        a.codec_name in MP4_AUDIO_CODECS for a in probe.audio
    )
    return NormalizationAssessment(
        action="remux",
        reasons=[
            f"Container '{probe.container.format_name}' does not seek reliably; "
            "remux into a seekable container without re-encoding."
        ],
        target_extension=".mp4" if mp4_ok else ".mkv",
    )


def _ffmpeg_binary() -> str:
    binary = os.environ.get("FFMPEG_BINARY") or shutil.which("ffmpeg")
    if not binary:
        raise NormalizationError("ffmpeg not found on PATH (or set FFMPEG_BINARY).")
    return binary


def _max_timestamp_difference(source: VideoProbe, output: VideoProbe) -> float:
    src_tb = source.frame_timing.time_base.to_fraction()
    out_tb = output.frame_timing.time_base.to_fraction()
    src = [p * src_tb for p in source.frame_timing.pts if p is not None]
    out = [p * out_tb for p in output.frame_timing.pts if p is not None]
    if len(src) != len(out):
        raise NormalizationError(
            f"Remux changed the frame count: {len(src)} frames in, {len(out)} out."
        )
    worst = max((abs(a - b) for a, b in zip(src, out)), default=0)
    # Each container may round to its own tick; allow one tick of either.
    tolerance = max(src_tb, out_tb)
    if worst > tolerance:
        raise NormalizationError(
            f"Remux shifted frame timestamps by up to {float(worst):.6f} s "
            f"(tolerance {float(tolerance):.6f} s)."
        )
    return float(worst)


def normalize_video(probe: VideoProbe, output_path: str | Path) -> NormalizationResult:
    """Remux the probed file to ``output_path``. Never overwrites a file."""
    assessment = assess_normalization(probe)
    if assessment.action == "none":
        raise NormalizationError("No normalization needed. " + " ".join(assessment.reasons))
    if assessment.action == "unsupported":
        raise NormalizationError("Cannot normalize. " + " ".join(assessment.reasons))

    source = Path(probe.source.path)
    output = Path(output_path)
    if output.suffix.lower() != assessment.target_extension:
        raise NormalizationError(
            f"Output must use the {assessment.target_extension} extension for this input."
        )
    if output.resolve() == source.resolve():
        raise NormalizationError("Output path must differ from the source path.")
    if output.exists():
        raise NormalizationError(f"Output already exists: {output}")
    output.parent.mkdir(parents=True, exist_ok=True)

    maps = ["-map", f"0:{probe.video.index}"]
    for audio in probe.audio:
        maps += ["-map", f"0:{audio.index}"]

    command = [
        _ffmpeg_binary(),
        "-hide_banner",
        "-nostdin",
        "-loglevel", "error",
        "-n",  # never overwrite
        "-i", str(source),
        *maps,
        "-c", "copy",
        "-copyts",  # keep original timestamps, including a nonzero start
        "-map_metadata", "0",
        str(output),
    ]
    # Arguments are passed as a list, so paths are never shell-interpreted.
    completed = subprocess.run(command, capture_output=True, text=True, check=False)
    if completed.returncode != 0:
        raise NormalizationError(f"ffmpeg failed: {completed.stderr.strip()}")

    output_probe = probe_video(output)
    try:
        difference = _max_timestamp_difference(probe, output_probe)
    except NormalizationError:
        output.unlink(missing_ok=True)  # don't leave an untrustworthy file behind
        raise

    return NormalizationResult(
        source_path=str(source),
        output_path=str(output.resolve()),
        action="remux",
        ffmpeg_command=command,
        output_probe=output_probe,
        max_timestamp_difference_s=difference,
    )

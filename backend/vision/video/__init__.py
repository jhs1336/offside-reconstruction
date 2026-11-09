"""Video ingestion: inspection, timing and normalization.

All frame timing is taken from presentation timestamps (PTS) reported by the
decoder. Nothing here assumes ``timestamp == frame_index / frame_rate``.
"""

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
from .normalize import (
    NormalizationAssessment,
    NormalizationError,
    NormalizationResult,
    assess_normalization,
    normalize_video,
)
from .probe import VideoProbeError, probe_video
from .timing import pts_to_seconds, summarize_frame_timing

__all__ = [
    "AudioStreamInfo",
    "ContainerInfo",
    "FrameTiming",
    "NormalizationAssessment",
    "NormalizationError",
    "NormalizationResult",
    "ProbeTool",
    "Rational",
    "SourceFile",
    "VideoProbe",
    "VideoProbeError",
    "VideoStreamInfo",
    "assess_normalization",
    "normalize_video",
    "probe_video",
    "pts_to_seconds",
    "summarize_frame_timing",
]

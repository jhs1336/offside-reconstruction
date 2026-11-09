"""Video ingestion: inspection, timing, normalization and frame extraction.

All frame timing is taken from presentation timestamps (PTS) reported by the
decoder. Nothing here assumes ``timestamp == frame_index / frame_rate``.
"""

from .export import ExportedFrame, export_sequence
from .fingerprint import VideoFingerprint, fingerprint_file
from .frame_cache import FrameCache
from .frame_index import FrameIndex, FrameNotFoundError
from .frames import DecodedFrame, FrameDecodeError, FrameReader
from .images import (
    ResizedImage,
    encode_image,
    fit_size,
    pixel_sha256,
    resize_image,
    save_image,
    thumbnail,
)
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
    "DecodedFrame",
    "ExportedFrame",
    "FrameCache",
    "FrameDecodeError",
    "FrameIndex",
    "FrameNotFoundError",
    "FrameReader",
    "FrameTiming",
    "ResizedImage",
    "VideoFingerprint",
    "encode_image",
    "export_sequence",
    "fingerprint_file",
    "fit_size",
    "pixel_sha256",
    "resize_image",
    "save_image",
    "thumbnail",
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

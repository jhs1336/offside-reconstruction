"""Classical pitch-marking detection: from a frame to line segments and junctions.

Stages (all at the working size):

1. Field mask from grass colour.
2. Multi-scale ridge strength on ``min(B, G, R)``, hysteresis inside the
   field, and a check that line pixels are brighter than the grass around them.
3. Sub-pixel centreline, then removal of textured areas (crowd, nets, text).
4. Hough segments, collinear merging and least-squares refitting.
5. Junctions between segments, typed L/T/X.

The output is a set of candidates, not an interpretation: nothing here says
which pitch line a segment is. Goal frames, advertising edges and players'
limbs can still produce segments.
"""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

from .field_mask import field_mask
from .models import DEFAULT_SETTINGS, DetectionSettings, Junction, LineSegment, MarkingDetection
from .ridges import Centreline, line_pixels
from .segments import Segments, extract, junctions

#: Fewer segments than this in a frame usually means the view has too few
#: markings to calibrate from, or the detector failed.
FEW_SEGMENTS = 3


@dataclass(frozen=True)
class Stages:
    """Intermediate results at the working size, for inspection and debugging."""

    image: np.ndarray
    field: np.ndarray
    field_fallback: bool
    centreline: Centreline
    kept: np.ndarray
    segments: Segments
    support: np.ndarray


def to_working_size(bgr: np.ndarray, width: int) -> tuple[np.ndarray, float]:
    """Resize to ``width`` and return the image with source pixels per working pixel."""
    height_src, width_src = bgr.shape[:2]
    scale = width_src / width
    if width_src == width:
        return bgr, 1.0
    height = max(1, round(height_src / scale))
    interpolation = cv2.INTER_AREA if width < width_src else cv2.INTER_LINEAR
    return cv2.resize(bgr, (width, height), interpolation=interpolation), scale


def _check_image(bgr: np.ndarray) -> None:
    if bgr.ndim != 3 or bgr.shape[2] != 3 or bgr.dtype != np.uint8:
        raise ValueError("Expected an 8-bit BGR image of shape (height, width, 3).")


def run_stages(bgr: np.ndarray, settings: DetectionSettings = DEFAULT_SETTINGS) -> tuple[Stages, float]:
    """Run every stage and return the intermediates and the scale factor."""
    _check_image(bgr)
    image, scale = to_working_size(bgr, settings.working_width)
    field, fallback = field_mask(image, settings)
    line, kept = line_pixels(image, field, settings)
    segs, support = extract(line, kept, settings)
    return Stages(image, field, fallback, line, kept, segs, support), scale


def _to_source(value, scale: float):
    """Working-size pixel coordinates to source pixels (scalars or arrays).

    Pixel centres are at integer coordinates in both, so the working pixel
    centre ``x`` covers source ``[x * scale, (x + 1) * scale)`` and maps to
    that span's centre.
    """
    return (value + 0.5) * scale - 0.5


def detect_markings(bgr: np.ndarray, settings: DetectionSettings = DEFAULT_SETTINGS) -> MarkingDetection:
    """Detect pitch-marking candidates in an 8-bit BGR frame."""
    stages, scale = run_stages(bgr, settings)
    segs, support = stages.segments, stages.support
    src = _to_source(segs, scale)
    segments = []
    for k, (seg, sup) in enumerate(zip(src, support)):
        du, dv = seg[2] - seg[0], seg[3] - seg[1]
        segments.append(
            LineSegment(
                id=k,
                u1=float(seg[0]),
                v1=float(seg[1]),
                u2=float(seg[2]),
                v2=float(seg[3]),
                length_px=float(np.hypot(du, dv)),
                angle_deg=float(np.degrees(np.arctan2(dv, du)) % 180.0),
                support=float(sup),
            )
        )
    found = [
        Junction(
            u=_to_source(u, scale),
            v=_to_source(v, scale),
            kind=kind,
            segment_ids=(i, j),
            angle_deg=angle,
        )
        for u, v, kind, i, j, angle in junctions(segs, settings)
    ]
    warnings = []
    if stages.field_fallback:
        warnings.append("Too little grass was found, so the whole frame was searched.")
    if len(segments) < FEW_SEGMENTS:
        warnings.append(f"Only {len(segments)} line segments were found.")
    height, width = bgr.shape[:2]
    return MarkingDetection(
        image_width=width,
        image_height=height,
        scale=scale,
        field_fraction=float(stages.field.mean()),
        field_fallback=stages.field_fallback,
        segments=segments,
        junctions=found,
        warnings=warnings,
        settings=settings,
    )

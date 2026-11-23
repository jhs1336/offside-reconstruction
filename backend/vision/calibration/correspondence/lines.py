"""Image lines from classical segments, grouped by vanishing point.

The pitch's straight markings run in two directions: along the length
(touchlines, the sides of the penalty and goal areas) and across it (goal
lines, the fronts of the areas, the halfway line). Parallel lines on the
pitch meet at one vanishing point in the image, so the classical detector's
segments fall into two *families* by the point they pass through, and
whatever passes through neither (curves, advertising boards, goal frames
seen from the side, players) is left out.

Segments are first merged into long lines: a marking that players cut into
pieces is one line, and its extent (where it starts and ends in the image)
is what the matcher checks against the template.

Coordinates are source-image pixels, continuous. Pixel tolerances are at
960 px wide and scale with the frame width.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

REFERENCE_WIDTH = 960.0
#: Segments shorter than this are not used (curves come out as chains of
#: short segments).
MIN_SEGMENT_PX = 30.0
#: Merging: direction within this, and both ends of the shorter within this
#: distance of the longer's line.
MERGE_ANGLE_DEG = 1.5
MERGE_DISTANCE_PX = 2.5
#: A line belongs to a vanishing point when its direction points at it to
#: within this angle, or the angle a ``VP_ENDPOINT_PX`` shift of its ends
#: makes, whichever is larger.
VP_MIN_ANGLE_DEG = 0.4
VP_ENDPOINT_PX = 1.5
#: Lines tried as pairs for vanishing points (the longest).
VP_CANDIDATES = 16


@dataclass(frozen=True)
class ImageLine:
    #: End points of the line's visible extent.
    a: np.ndarray
    b: np.ndarray
    #: Total length of the segments it was merged from (px).
    support: float

    @property
    def direction(self) -> np.ndarray:
        d = self.b - self.a
        return d / max(float(np.hypot(*d)), 1e-12)

    @property
    def length(self) -> float:
        return float(np.hypot(*(self.b - self.a)))

    @property
    def midpoint(self) -> np.ndarray:
        return (self.a + self.b) / 2

    @property
    def homogeneous(self) -> np.ndarray:
        line = np.cross([*self.a, 1.0], [*self.b, 1.0])
        return line / max(float(np.hypot(line[0], line[1])), 1e-12)


def merge_lines(segments: np.ndarray, width: int) -> list[ImageLine]:
    """Merge collinear segments ``(n, 4)`` into lines, longest first, with
    no limit on the gap between pieces."""
    scale = width / REFERENCE_WIDTH
    segs = np.asarray(segments, dtype=np.float64).reshape(-1, 4)
    lengths = np.hypot(segs[:, 2] - segs[:, 0], segs[:, 3] - segs[:, 1])
    order = np.argsort(-lengths)
    segs, lengths = segs[order], lengths[order]
    keep = lengths >= MIN_SEGMENT_PX * scale
    segs, lengths = segs[keep], lengths[keep]
    used = np.zeros(len(segs), dtype=bool)
    cos_tol = math.cos(math.radians(MERGE_ANGLE_DEG))
    dist_tol = MERGE_DISTANCE_PX * scale
    out = []
    for i in range(len(segs)):
        if used[i]:
            continue
        a, b = segs[i, :2].copy(), segs[i, 2:].copy()
        support = float(lengths[i])
        changed = True
        while changed:
            changed = False
            d = (b - a) / max(float(np.hypot(*(b - a))), 1e-12)
            n = np.array([-d[1], d[0]])
            for j in range(i + 1, len(segs)):
                if used[j]:
                    continue
                p, q = segs[j, :2], segs[j, 2:]
                e = (q - p) / max(float(np.hypot(*(q - p))), 1e-12)
                if abs(float(e @ d)) < cos_tol:
                    continue
                if abs(float((p - a) @ n)) > dist_tol or abs(float((q - a) @ n)) > dist_tol:
                    continue
                t = [0.0, float((b - a) @ d), float((p - a) @ d), float((q - a) @ d)]
                a, b = a + min(t) * d, a + max(t) * d
                support += float(lengths[j])
                used[j] = True
                changed = True
        out.append(ImageLine(a, b, support))
    return out


def _tolerance(line: ImageLine) -> float:
    """Angle (radians) within which ``line`` points at its vanishing point."""
    return max(math.radians(VP_MIN_ANGLE_DEG), math.atan2(VP_ENDPOINT_PX * 2, max(line.length, 1.0)))


def pointing_error(lines: list[ImageLine], v: np.ndarray) -> np.ndarray:
    """Angle (radians) between each line and the direction from its
    midpoint to the homogeneous point ``v`` (a direction when ``v[2] = 0``)."""
    out = np.empty(len(lines))
    for i, ln in enumerate(lines):
        e = v[:2] - ln.midpoint * v[2]
        norm = float(np.hypot(*e))
        if norm < 1e-12:
            out[i] = 0.0
            continue
        d = ln.direction
        out[i] = math.asin(min(1.0, abs(float(e[0] * d[1] - e[1] * d[0])) / norm))
    return out


def common_point(lines: list[ImageLine], weights: np.ndarray | None = None) -> np.ndarray:
    """Weighted least-squares common point of lines (homogeneous, unit norm)."""
    rows = np.array([ln.homogeneous for ln in lines])
    if weights is not None:
        rows = rows * np.sqrt(np.asarray(weights))[:, None]
    _, _, vt = np.linalg.svd(rows)
    return vt[-1]


@dataclass(frozen=True)
class Family:
    """Lines through one vanishing point."""

    vanishing_point: np.ndarray
    lines: list[ImageLine]


def _best_point(lines: list[ImageLine]) -> tuple[np.ndarray, np.ndarray] | None:
    if len(lines) < 2:
        return None
    tol = np.array([_tolerance(ln) for ln in lines])
    support = np.array([ln.support for ln in lines])
    top = np.argsort(-support)[:VP_CANDIDATES]
    candidates = []
    for x, i in enumerate(top):
        for j in top[x + 1:]:
            v = np.cross(lines[i].homogeneous, lines[j].homogeneous)
            if np.linalg.norm(v) > 1e-12:
                candidates.append(v / np.linalg.norm(v))
    best = None
    for v in candidates:
        inl = pointing_error(lines, v) <= tol
        if inl.sum() < 2:
            continue
        score = float(support[inl].sum())
        if best is None or score > best[0]:
            best = (score, v, inl)
    if best is None:
        return None
    _, v, inl = best
    members = [ln for ln, ok in zip(lines, inl) if ok]
    v = common_point(members, np.array([ln.support for ln in members]))
    inl = pointing_error(lines, v) <= tol
    if inl.sum() < 2:
        return None
    return v, inl


def families(lines: list[ImageLine], count: int = 2) -> list[Family]:
    """Up to ``count`` vanishing-point families, strongest first. Each has at
    least two lines."""
    rest = list(lines)
    out = []
    for _ in range(count):
        found = _best_point(rest)
        if found is None:
            break
        v, inl = found
        out.append(Family(v, [ln for ln, ok in zip(rest, inl) if ok]))
        rest = [ln for ln, ok in zip(rest, inl) if not ok]
    return out

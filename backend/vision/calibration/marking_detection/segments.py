"""Straight segments from centreline pixels, and junctions between them.

Probabilistic Hough finds straight runs in the centreline mask and bridges
small gaps (players standing on a line). Its output is fragmented and a
little off-centre, so collinear pieces are merged and each merged segment is
refitted by least squares to the sub-pixel centreline points along it.
"""

from __future__ import annotations

import cv2
import numpy as np

from .models import DetectionSettings
from .ridges import Centreline

#: Segments as an ``(n, 4)`` float array of ``u1, v1, u2, v2``.
Segments = np.ndarray


def lengths(segs: Segments) -> np.ndarray:
    return np.hypot(segs[:, 2] - segs[:, 0], segs[:, 3] - segs[:, 1])


def hough(mask: np.ndarray, s: DetectionSettings) -> Segments:
    lines = cv2.HoughLinesP(
        mask.astype(np.uint8) * 255,
        rho=1,
        theta=np.pi / 360,
        threshold=s.hough_threshold,
        minLineLength=s.hough_min_length_px,
        maxLineGap=s.hough_max_gap_px,
    )
    return np.zeros((0, 4)) if lines is None else lines.reshape(-1, 4).astype(np.float64)


def merge_collinear(segs: Segments, angle_deg: float, distance_px: float, gap_px: float) -> Segments:
    """Greedily merge segments lying on one line with at most ``gap_px`` between them.

    Longest first: each segment absorbs every shorter one within
    ``angle_deg`` of its direction whose ends lie within ``distance_px`` of
    its line, extending to cover it. Repeats until nothing merges.
    """
    min_cos = np.cos(np.radians(angle_deg))
    current = [np.asarray(seg, dtype=np.float64) for seg in segs]
    merged = True
    while merged and len(current) > 1:
        merged = False
        current.sort(key=lambda seg: -np.hypot(seg[2] - seg[0], seg[3] - seg[1]))
        used = [False] * len(current)
        out = []
        for i, seg in enumerate(current):
            if used[i]:
                continue
            p, q = seg[:2].copy(), seg[2:].copy()
            for j in range(i + 1, len(current)):
                if used[j]:
                    continue
                d = q - p
                length = float(np.hypot(*d))
                u = d / length
                n = np.array([-u[1], u[0]])
                a, b = current[j][:2], current[j][2:]
                v = b - a
                if abs(float(np.dot(u, v))) < min_cos * float(np.hypot(*v)):
                    continue
                if max(abs(float(np.dot(a - p, n))), abs(float(np.dot(b - p, n)))) > distance_px:
                    continue
                ta, tb = float(np.dot(a - p, u)), float(np.dot(b - p, u))
                lo, hi = min(ta, tb), max(ta, tb)
                if lo > length + gap_px or hi < -gap_px:
                    continue
                p, q = p + min(0.0, lo) * u, p + max(length, hi) * u
                used[j] = merged = True
            out.append(np.concatenate([p, q]))
        current = out
    return np.array(current, dtype=np.float64).reshape(-1, 4)


#: Minimum centreline points for a least-squares refit.
_MIN_FIT_POINTS = 5


def _near(pts: np.ndarray, centre: np.ndarray, direction: np.ndarray, lo: float, hi: float, band: float):
    """Points within ``band`` of the line, between ``lo`` and ``hi`` along it
    (plus the band), and their positions along it."""
    rel = pts - centre
    along = rel @ direction
    across = rel @ np.array([-direction[1], direction[0]])
    return (np.abs(across) <= band) & (along >= lo - band) & (along <= hi + band), along


def refit(segs: Segments, line: Centreline, mask: np.ndarray, band_px: float) -> tuple[Segments, np.ndarray]:
    """Least-squares refit of each segment to nearby sub-pixel centre points.

    Hough directions are only good to a fraction of a degree, so the far end
    of a long line can sit a couple of pixels off the input segment. The
    points are therefore gathered in a wide band first, fitted, then
    gathered again in a ``band_px`` band around the fitted line before the
    final fit. Each segment is then clipped to its supporting points.

    Returns the segments and each one's support: the share of its length
    with a supporting point within a pixel. Segments with too few points
    nearby are kept as they are.
    """
    rows, cols = np.nonzero(mask)
    pts = line.points[rows, cols].astype(np.float64)
    out = segs.copy()
    support = np.zeros(len(segs))
    for k, seg in enumerate(segs):
        a, b = seg[:2], seg[2:]
        length = float(np.hypot(*(b - a)))
        centre, direction = (a + b) / 2, (b - a) / max(length, 1e-9)
        lo, hi = -length / 2, length / 2
        for band in (3 * band_px, band_px):
            near, _ = _near(pts, centre, direction, lo, hi, band)
            if near.sum() < _MIN_FIT_POINTS:
                break
            q = pts[near]
            new_centre = q.mean(axis=0)
            _, _, vt = np.linalg.svd(q - new_centre)
            new_direction = vt[0] if vt[0] @ direction >= 0 else -vt[0]
            # Carry the extent over to the new line.
            ends = [(centre + t * direction - new_centre) @ new_direction for t in (lo, hi)]
            lo, hi = min(ends), max(ends)
            centre, direction = new_centre, new_direction
        near, along = _near(pts, centre, direction, lo, hi, band_px)
        t = along[near]
        if len(t) >= _MIN_FIT_POINTS:
            lo, hi = float(t.min()), float(t.max())
            out[k] = np.concatenate([centre + lo * direction, centre + hi * direction])
        covered = np.unique(np.floor(t - lo).astype(int)).size if len(t) else 0
        support[k] = min(1.0, covered / max(hi - lo, 1.0))
    return out, support


def extract(line: Centreline, mask: np.ndarray, s: DetectionSettings) -> tuple[Segments, np.ndarray]:
    """Straight segments (working pixels) and their support."""
    segs = hough(mask, s)
    if not len(segs):
        return segs, np.zeros(0)
    merge = (s.merge_angle_deg, s.merge_distance_px, s.merge_gap_px)
    segs = merge_collinear(segs, *merge)
    segs, _ = refit(segs, line, mask, s.refit_band_px)
    # Refitting straightens pieces that Hough left slightly askew, which
    # lets a second pass join them.
    segs = merge_collinear(segs, *merge)
    segs, support = refit(segs, line, mask, s.refit_band_px)
    keep = lengths(segs) >= s.min_segment_length_px
    return segs[keep], support[keep]


def junctions(segs: Segments, s: DetectionSettings) -> list[tuple[float, float, str, int, int, float]]:
    """Crossings of segment pairs that meet at a usable angle.

    A pair counts when its crossing lies on both segments or within
    ``junction_reach_px`` beyond their ends. Crossings closer together than
    ``junction_merge_px`` are merged, keeping the pair with the widest angle.
    Returns ``(u, v, kind, i, j, angle_deg)`` tuples.
    """
    if len(segs) < 2:
        return []
    p, d = segs[:, :2], segs[:, 2:] - segs[:, :2]
    length = lengths(segs)
    i, j = np.triu_indices(len(segs), 1)
    cross = d[i, 0] * d[j, 1] - d[i, 1] * d[j, 0]
    sin = np.abs(cross) / (length[i] * length[j])
    ok = sin >= np.sin(np.radians(s.junction_min_angle_deg))
    i, j, cross, sin = i[ok], j[ok], cross[ok], sin[ok]
    w = p[j] - p[i]
    ti = (w[:, 0] * d[j, 1] - w[:, 1] * d[j, 0]) / cross  # position along i, 0..1 on it
    tj = (w[:, 0] * d[i, 1] - w[:, 1] * d[i, 0]) / cross
    # Distance from the crossing to each segment's nearer end, signed:
    # negative inside, positive beyond the end.
    end_i = (np.abs(ti - 0.5) - 0.5) * length[i]
    end_j = (np.abs(tj - 0.5) - 0.5) * length[j]
    reach = s.junction_reach_px
    ok = (end_i <= reach) & (end_j <= reach)
    i, j, ti, end_i, end_j, sin = i[ok], j[ok], ti[ok], end_i[ok], end_j[ok], sin[ok]
    points = p[i] + ti[:, None] * d[i]
    # "At an end" means within the reach of it, but never more than a
    # quarter of the way along, so a short segment can still be crossed in
    # its middle.
    at_end_i = end_i >= -np.minimum(reach, 0.25 * length[i])
    at_end_j = end_j >= -np.minimum(reach, 0.25 * length[j])
    kinds = np.where(at_end_i & at_end_j, "L", np.where(at_end_i | at_end_j, "T", "X"))
    angles = np.degrees(np.arcsin(np.clip(sin, 0, 1)))

    out: list[tuple[float, float, str, int, int, float]] = []
    taken = np.zeros(len(points), dtype=bool)
    for k in np.argsort(-angles):
        if taken[k]:
            continue
        close = ~taken & (np.hypot(*(points - points[k]).T) <= s.junction_merge_px)
        taken |= close
        u, v = points[close].mean(axis=0)
        out.append((float(u), float(v), str(kinds[k]), int(i[k]), int(j[k]), float(angles[k])))
    return out

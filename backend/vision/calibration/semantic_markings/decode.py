"""Heatmaps -> named keypoints and lines.

Each class appears at most once in a frame, so each channel is decoded on
its own:

- Keypoints: the channel's peak, refined to sub-pixel precision by the
  centroid of the values above half the peak around it.
- Straight lines and the goal frame: a weighted RANSAC line through the
  pixels above the threshold, refitted by weighted least squares and
  clipped to the inliers. RANSAC keeps one line when the network marks a
  class in two places.
- Circle and arcs: an ellipse (the image of a circle) fitted to the
  pixels, kept where the pixels support it, which also orders the points.
  When no ellipse fits, the pixels are binned along the chord between the
  two furthest apart (:func:`fit_arc`), which suits flat arcs.

Finally, left and right are made consistent: the network sometimes marks
one line as both, say, the left and the right penalty area's front edge.
Where a class and its mirror overlap, the one on the side most of the
frame's other detections are on is kept (:func:`resolve_mirrors`).

Positions are returned in output-heatmap coordinates (continuous, pixel
``(i, j)`` covering ``[j, j+1) x [i, i+1)``); :func:`decode` scales them to
the source image.
"""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

from .classes import KEYPOINT_IDS, LINE_CLASSES, LINE_IDS, mirrored
from .labels import distance_to_polyline
from .models import SemanticKeypoint, SemanticLine


@dataclass(frozen=True)
class DecodeSettings:
    keypoint_threshold: float = 0.3
    line_threshold: float = 0.3
    #: Fewest pixels above the threshold for a line to be decoded.
    min_line_pixels: int = 8
    #: RANSAC inlier distance, in output pixels.
    inlier_px: float = 1.5
    ransac_iterations: int = 64
    #: Bin length along an arc's chord, in output pixels.
    arc_bin_px: float = 2.0
    #: Width of the line heatmaps the network was trained on, in output
    #: pixels. A line's pixels above the threshold reach past its true ends
    #: by ``line_sigma * sqrt(2 ln(1 / line_threshold))``, which is trimmed off.
    line_sigma: float = 1.0
    #: Drop a class found on top of its left-right mirror when it is on the
    #: side the rest of the frame disagrees with (see :func:`resolve_mirrors`).
    resolve_mirrors: bool = True
    #: How close a class and its mirror must be to count as the same
    #: marking, as a fraction of the frame width.
    mirror_overlap: float = 0.01

    def end_overshoot(self) -> float:
        return self.line_sigma * float(np.sqrt(2 * np.log(1 / min(max(self.line_threshold, 1e-6), 0.999))))


def keypoint_peak(heat: np.ndarray, threshold: float) -> tuple[float, float, float] | None:
    """``(x, y, peak)`` of one heatmap, or ``None`` below the threshold."""
    k = int(np.argmax(heat))
    y, x = divmod(k, heat.shape[1])
    peak = float(heat[y, x])
    if peak < threshold:
        return None
    y0, y1 = max(y - 2, 0), min(y + 3, heat.shape[0])
    x0, x1 = max(x - 2, 0), min(x + 3, heat.shape[1])
    patch = heat[y0:y1, x0:x1]
    weight = np.clip(patch - 0.5 * peak, 0, None)
    gy, gx = np.mgrid[y0:y1, x0:x1]
    total = float(weight.sum())
    return float((weight * (gx + 0.5)).sum() / total), float((weight * (gy + 0.5)).sum() / total), peak


def _pixels(heat: np.ndarray, threshold: float) -> tuple[np.ndarray, np.ndarray]:
    ys, xs = np.nonzero(heat >= threshold)
    return np.column_stack([xs + 0.5, ys + 0.5]).astype(np.float64), heat[ys, xs].astype(np.float64)


def _weighted_line(pts: np.ndarray, w: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    centre = (pts * w[:, None]).sum(axis=0) / w.sum()
    rel = pts - centre
    cov = (rel * w[:, None]).T @ rel
    _, vecs = np.linalg.eigh(cov)
    return centre, vecs[:, -1]


def fit_straight(pts: np.ndarray, w: np.ndarray, s: DecodeSettings, rng: np.random.Generator,
                 shape: tuple[int, int] | None = None) -> tuple[np.ndarray, np.ndarray, np.ndarray] | None:
    """End points ``(2, 2)`` of the dominant line, its inlier mask and the
    inliers' values. With the heatmap ``shape`` (h, w), ends inside the
    frame are trimmed by :meth:`DecodeSettings.end_overshoot`."""
    n = len(pts)
    pairs = rng.choice(n, size=(s.ransac_iterations, 2), replace=True, p=w / w.sum())
    a, b = pts[pairs[:, 0]], pts[pairs[:, 1]]
    d = b - a
    length = np.hypot(d[:, 0], d[:, 1])
    ok = length >= 2.0
    if not ok.any():
        return None
    a, d, length = a[ok], d[ok], length[ok]
    normal = np.column_stack([-d[:, 1], d[:, 0]]) / length[:, None]
    dist = np.abs(np.einsum("knj,kj->kn", pts[None] - a[:, None], normal))
    score = (w[None, :] * (dist <= s.inlier_px)).sum(axis=1)
    best = int(np.argmax(score))
    inliers = dist[best] <= s.inlier_px
    for _ in range(2):
        if inliers.sum() < 2:
            return None
        centre, direction = _weighted_line(pts[inliers], w[inliers])
        normal1 = np.array([-direction[1], direction[0]])
        inliers = np.abs((pts - centre) @ normal1) <= s.inlier_px
    if inliers.sum() < s.min_line_pixels:
        return None
    t = (pts[inliers] - centre) @ direction
    lo, hi = float(t.min()), float(t.max())
    if shape is not None:
        # Trim the heatmap's halo off each end, except where the line runs
        # out of the frame.
        trim = min(s.end_overshoot(), max(0.0, (hi - lo - 2.0) / 2))
        rows, cols = shape
        for sign in (-1, 1):
            end = centre + (lo if sign < 0 else hi) * direction
            if min(end[0], end[1], cols - end[0], rows - end[1]) > trim + 0.5:
                lo, hi = (lo + trim, hi) if sign < 0 else (lo, hi - trim)
    ends = np.array([centre + lo * direction, centre + hi * direction])
    return ends, inliers, w[inliers]


def fit_arc(pts: np.ndarray, w: np.ndarray, bin_px: float) -> np.ndarray | None:
    """Ordered polyline through the pixels of an arc, binned along its chord.

    The chord runs between the two pixels furthest apart. For a flat arc
    those are its ends and the arc never doubles back over the chord; a
    strongly foreshortened arc can bulge further than it is long, which is
    why the ellipse fit is tried first.
    """
    centre = (pts * w[:, None]).sum(axis=0) / w.sum()
    a = pts[int(np.argmax(np.hypot(*(pts - centre).T)))]
    b = pts[int(np.argmax(np.hypot(*(pts - a).T)))]
    chord = float(np.hypot(*(b - a)))
    if chord < 2 * bin_px:
        return None
    direction = (b - a) / chord
    normal = np.array([-direction[1], direction[0]])
    t, n = (pts - a) @ direction, (pts - a) @ normal
    bins = np.floor(t / bin_px).astype(int)
    out, weight = [], []
    for k in np.unique(bins):
        sel = bins == k
        wk = w[sel]
        out.append(a + direction * float((t[sel] * wk).sum() / wk.sum()) + normal * float((n[sel] * wk).sum() / wk.sum()))
        weight.append(float(wk.sum()))
    # The round halo past each end gives the end bins little weight; drop them.
    keep = np.array(weight) >= 0.3 * np.median(weight)
    out = [p for p, k in zip(out, keep) if k]
    return np.array(out) if len(out) >= 2 else None


def _loop_distance(points: np.ndarray, shape: tuple[int, int]) -> np.ndarray:
    """Distance from every output pixel centre to the closed polyline ``points``."""
    mask = np.full(shape, 255, dtype=np.uint8)
    pts = np.round((points - 0.5) * 16).astype(np.int32).reshape(-1, 1, 2)
    cv2.polylines(mask, [pts], True, 0, 1, cv2.LINE_8, shift=4)
    return cv2.distanceTransform(mask, cv2.DIST_L2, 5)


def _sample(dist: np.ndarray, pts: np.ndarray) -> np.ndarray:
    h, w = dist.shape
    cols = np.clip(pts[:, 0].astype(int), 0, w - 1)
    rows = np.clip(pts[:, 1].astype(int), 0, h - 1)
    inside = (pts[:, 0] >= 0) & (pts[:, 0] < w) & (pts[:, 1] >= 0) & (pts[:, 1] < h)
    return np.where(inside, dist[rows, cols], np.inf)


def fit_ellipse(pts: np.ndarray, s: DecodeSettings, shape: tuple[int, int]) -> np.ndarray | None:
    """The supported part of an ellipse fitted to the pixels, or ``None``
    when no ellipse fits them closely. ``shape`` is the heatmap ``(h, w)``."""
    if len(pts) < 20:
        return None
    (cx, cy), (aw, ah), angle = cv2.fitEllipseAMS(pts.astype(np.float32))
    if not all(np.isfinite([cx, cy, aw, ah, angle])) or min(aw, ah) < 3 or max(aw, ah) > 4 * max(shape):
        return None
    perimeter = np.pi * (aw + ah) / 2
    theta = np.linspace(0, 2 * np.pi, int(np.clip(perimeter, 90, 2000)), endpoint=False)
    rot = np.radians(angle)
    ex, ey = aw / 2 * np.cos(theta), ah / 2 * np.sin(theta)
    samples = np.column_stack([cx + ex * np.cos(rot) - ey * np.sin(rot), cy + ex * np.sin(rot) + ey * np.cos(rot)])
    if float(np.median(_sample(_loop_distance(samples, shape), pts))) > s.inlier_px:
        return None
    supported = _sample(_pixel_distance(pts, shape), samples) <= s.inlier_px
    if supported.sum() < 2:
        return None
    # The shortest closed-loop arc covering every supported sample: drop the
    # largest run of unsupported ones.
    idx = np.nonzero(supported)[0]
    gaps = np.diff(np.concatenate([idx, [idx[0] + len(samples)]]))
    start = idx[(int(np.argmax(gaps)) + 1) % len(idx)]
    span = len(samples) - int(gaps.max()) + 1
    order = (start + np.arange(span)) % len(samples)
    step = max(1, len(order) // 64)
    keep = order[::step]
    if keep[-1] != order[-1]:
        keep = np.append(keep, order[-1])
    # Support reaches past each true end by the heatmap halo plus the
    # inlier distance; trim that off ends inside the frame.
    return _trim_ends(samples[keep], s.end_overshoot() + s.inlier_px, shape)


def _trim_ends(poly: np.ndarray, trim: float, shape: tuple[int, int]) -> np.ndarray:
    """Shorten an ordered polyline by ``trim`` (along it) at each end that
    lies inside the ``(h, w)`` frame."""
    rows, cols = shape
    for _ in range(2):
        # Trim the start, then reverse so the second pass trims the other end.
        start = poly[0]
        steps = np.hypot(*np.diff(poly, axis=0).T)
        along = np.concatenate([[0.0], np.cumsum(steps)])
        inside = min(start[0], start[1], cols - start[0], rows - start[1]) > trim + 0.5
        if inside and along[-1] > 2 * trim + 2:
            k = int(np.searchsorted(along, trim, side="right"))
            cut = poly[k - 1] + (poly[k] - poly[k - 1]) * ((trim - along[k - 1]) / max(steps[k - 1], 1e-9))
            poly = np.vstack([cut, poly[k:]])
        poly = poly[::-1]
    return poly


def _pixel_distance(pts: np.ndarray, shape: tuple[int, int]) -> np.ndarray:
    """Distance from every output pixel centre to the nearest of ``pts``
    (which sit on pixel centres)."""
    mask = np.full(shape, 255, dtype=np.uint8)
    mask[pts[:, 1].astype(int), pts[:, 0].astype(int)] = 0
    return cv2.distanceTransform(mask, cv2.DIST_L2, 5)


def decode(heatmaps: np.ndarray, scale: tuple[float, float], settings: DecodeSettings = DecodeSettings(),
           frame: tuple[int, int] | None = None) -> tuple[list[SemanticKeypoint], list[SemanticLine]]:
    """Decode ``(lines + keypoints, h, w)`` probabilities. ``scale`` maps
    output coordinates to source pixels; ``frame`` is the source size, used
    to clip results."""
    n_lines = len(LINE_IDS)
    sx, sy = scale
    width, height = frame if frame is not None else (heatmaps.shape[2] * sx, heatmaps.shape[1] * sy)
    rng = np.random.default_rng(0)

    def to_source(p: np.ndarray) -> tuple[float, float]:
        return (float(np.clip(p[0] * sx, 0, width)), float(np.clip(p[1] * sy, 0, height)))

    keypoints = []
    for c, name in enumerate(KEYPOINT_IDS):
        peak = keypoint_peak(heatmaps[n_lines + c], settings.keypoint_threshold)
        if peak is not None:
            u, v = to_source(np.array(peak[:2]))
            keypoints.append(SemanticKeypoint(landmark_id=name, u=u, v=v, confidence=min(peak[2], 1.0)))

    lines = []
    for c, cls in enumerate(LINE_CLASSES):
        pts, w = _pixels(heatmaps[c], settings.line_threshold)
        if len(pts) < settings.min_line_pixels:
            continue
        if cls.kind == "curve":
            poly = fit_ellipse(pts, settings, heatmaps.shape[1:])
            if poly is None:
                poly = fit_arc(pts, w, settings.arc_bin_px)
            conf = float(np.percentile(w, 90))
        else:
            fit = fit_straight(pts, w, settings, rng, heatmaps.shape[1:])
            if fit is None:
                continue
            poly, _, w_in = fit
            conf = float(np.percentile(w_in, 90))
        if poly is None:
            continue
        lines.append(SemanticLine(
            class_id=cls.id, kind=cls.kind, marking_id=cls.marking_id, edge=cls.edge,
            points=[to_source(p) for p in poly], confidence=min(conf, 1.0),
        ))
    if settings.resolve_mirrors:
        keypoints, lines = resolve_mirrors(keypoints, lines, settings.mirror_overlap * width)
    return keypoints, lines


def _side(class_id: str) -> str | None:
    tokens = class_id.split("_")
    return "left" if "left" in tokens else "right" if "right" in tokens else None


def _dense(points: list) -> np.ndarray:
    pts = np.asarray(points, dtype=np.float64)
    out = [pts[0]]
    for a, b in zip(pts[:-1], pts[1:]):
        out += [a + (b - a) * t for t in np.linspace(0, 1, 9)[1:]]
    return np.array(out)


def resolve_mirrors(keypoints: list[SemanticKeypoint], lines: list[SemanticLine],
                    overlap_px: float) -> tuple[list[SemanticKeypoint], list[SemanticLine]]:
    """Where a class and its left-right mirror were both found in the same
    place, keep only the one on the frame's side: the side whose classes
    have the larger total confidence (ties go to the more confident one)."""
    vote = sum((k.confidence if _side(k.landmark_id) == "left" else -k.confidence)
               for k in keypoints if _side(k.landmark_id))
    vote += sum((ln.confidence if _side(ln.class_id) == "left" else -ln.confidence)
                for ln in lines if _side(ln.class_id))

    def loser(a_id: str, a_conf: float, b_id: str, b_conf: float) -> str:
        if vote != 0:
            keep = "left" if vote > 0 else "right"
            return b_id if _side(a_id) == keep else a_id
        return b_id if a_conf >= b_conf else a_id

    drop: set[str] = set()
    found = {k.landmark_id: k for k in keypoints}
    for k in keypoints:
        twin = found.get(mirrored(k.landmark_id))
        if twin is not None and twin.landmark_id != k.landmark_id and np.hypot(k.u - twin.u, k.v - twin.v) <= overlap_px:
            drop.add(loser(k.landmark_id, k.confidence, twin.landmark_id, twin.confidence))
    found_lines = {ln.class_id: ln for ln in lines}
    for ln in lines:
        twin = found_lines.get(mirrored(ln.class_id))
        if twin is None or twin.class_id == ln.class_id:
            continue
        shorter, longer = sorted((ln, twin), key=lambda x: float(np.sum(np.hypot(*np.diff(np.asarray(x.points), axis=0).T))))
        longer_pts = np.asarray(longer.points, dtype=np.float64)
        if np.median([distance_to_polyline(longer_pts, p) for p in _dense(shorter.points)]) <= overlap_px:
            drop.add(loser(ln.class_id, ln.confidence, twin.class_id, twin.confidence))
    return ([k for k in keypoints if k.landmark_id not in drop], [ln for ln in lines if ln.class_id not in drop])

"""Semantic labels in template terms, derived from SoccerNet line annotations.

SoccerNet annotates each visible marking as a polyline per class but has no
point annotations, so keypoints are derived: a landmark is where its two
lines cross. Straight lines are intersected locally (each polyline's segment
nearest the crossing), which follows the slight bend lens distortion gives a
long line. A landmark is labelled only when it lies in the frame, the lines
meet at a usable angle and both annotations reach close to the crossing, so
points that would rest on a long extrapolation are left out.

Image coordinates here are continuous, with the frame spanning
``[0, width] x [0, height]`` (SoccerNet's normalised coordinates times the
image size). Pixel ``(row i, column j)`` covers ``[j, j+1) x [i, i+1)``, so
resizing is a plain multiplication.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .classes import KEYPOINT_CLASSES, LINE_BY_ID, LINE_BY_SOCCERNET, KeypointClass, mirrored

#: A crossing is labelled only when both annotated polylines come within this
#: distance of it, in pixels at 960 px wide (scaled with the width).
REACH_PX = 20.0
#: Lines meeting at less than this angle locate their crossing poorly.
MIN_CROSSING_ANGLE_DEG = 10.0
_REFERENCE_WIDTH = 960.0


@dataclass(frozen=True)
class SemanticLabels:
    width: float
    height: float
    #: Line class ID -> ``(n, 2)`` polyline in image coordinates.
    lines: dict[str, np.ndarray] = field(default_factory=dict)
    #: Keypoint class ID -> ``(2,)`` position in image coordinates.
    keypoints: dict[str, np.ndarray] = field(default_factory=dict)

    def mirrored(self) -> SemanticLabels:
        """Labels for the image mirrored left to right."""

        def flip(points: np.ndarray) -> np.ndarray:
            out = np.array(points, dtype=np.float64)
            out[..., 0] = self.width - out[..., 0]
            return out

        return SemanticLabels(
            self.width,
            self.height,
            {mirrored(k): flip(v) for k, v in self.lines.items()},
            {mirrored(k): flip(v) for k, v in self.keypoints.items()},
        )

    def transformed(self, matrix: np.ndarray, width: float, height: float) -> SemanticLabels:
        """Labels after the 2x3 affine ``matrix`` maps the image to a
        ``width`` x ``height`` frame. Keypoints that leave the frame are dropped."""
        a, t = np.asarray(matrix, dtype=np.float64)[:, :2], np.asarray(matrix, dtype=np.float64)[:, 2]

        def move(points: np.ndarray) -> np.ndarray:
            return np.asarray(points, dtype=np.float64) @ a.T + t

        keypoints = {k: move(v) for k, v in self.keypoints.items()}
        keypoints = {k: p for k, p in keypoints.items() if 0 <= p[0] <= width and 0 <= p[1] <= height}
        return SemanticLabels(width, height, {k: move(v) for k, v in self.lines.items()}, keypoints)


def from_soccernet(polylines: dict[str, np.ndarray], width: float, height: float) -> SemanticLabels:
    """Labels from one frame's SoccerNet polylines (class name -> pixels)."""
    lines = {
        LINE_BY_SOCCERNET[name].id: np.asarray(points, dtype=np.float64)
        for name, points in polylines.items()
        if name in LINE_BY_SOCCERNET and len(points) >= 2
    }
    return SemanticLabels(width, height, lines, derive_keypoints(lines, width, height))


# --- geometry -----------------------------------------------------------------


def _fit_line(points: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Centre and unit direction of the total-least-squares line."""
    centre = points.mean(axis=0)
    _, _, vt = np.linalg.svd(points - centre)
    return centre, vt[0]


def _intersect(c1: np.ndarray, d1: np.ndarray, c2: np.ndarray, d2: np.ndarray) -> np.ndarray | None:
    cross = d1[0] * d2[1] - d1[1] * d2[0]
    if abs(cross) < 1e-12:
        return None
    w = c2 - c1
    return c1 + d1 * (w[0] * d2[1] - w[1] * d2[0]) / cross


def _nearest_segment(points: np.ndarray, p: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """The polyline segment closest to ``p``, as a centre and direction."""
    a, b = points[:-1], points[1:]
    d = b - a
    t = np.clip(np.einsum("ij,ij->i", p - a, d) / np.maximum(np.einsum("ij,ij->i", d, d), 1e-12), 0, 1)
    k = int(np.argmin(np.hypot(*(a + t[:, None] * d - p).T)))
    return (a[k] + b[k]) / 2, d[k] / max(float(np.hypot(*d[k])), 1e-12)


def distance_to_polyline(points: np.ndarray, p: np.ndarray) -> float:
    if len(points) == 1:
        return float(np.hypot(*(points[0] - p)))
    a, b = points[:-1], points[1:]
    d = b - a
    t = np.clip(np.einsum("ij,ij->i", p - a, d) / np.maximum(np.einsum("ij,ij->i", d, d), 1e-12), 0, 1)
    return float(np.min(np.hypot(*(a + t[:, None] * d - p).T)))


def cross_straight(a: np.ndarray, b: np.ndarray, min_angle_deg: float) -> np.ndarray | None:
    """Crossing of two straight-line polylines, refined on the local segments."""
    p = _intersect(*_fit_line(a), *_fit_line(b))
    if p is None:
        return None
    (c1, d1), (c2, d2) = _nearest_segment(a, p), _nearest_segment(b, p)
    if abs(d1[0] * d2[1] - d1[1] * d2[0]) < np.sin(np.radians(min_angle_deg)):
        return None
    return _intersect(c1, d1, c2, d2)


def cross_curve(line: np.ndarray, curve: np.ndarray, extend_px: float) -> list[np.ndarray]:
    """Where the straight ``line`` (extended indefinitely) crosses the
    ``curve`` polyline, whose two ends are extended by ``extend_px``."""
    centre, direction = _fit_line(line)
    normal = np.array([-direction[1], direction[0]])
    pts = np.asarray(curve, dtype=np.float64).copy()
    for end, nxt in ((0, 1), (-1, -2)):
        step = pts[end] - pts[nxt]
        length = float(np.hypot(*step))
        if length > 1e-9:
            pts[end] = pts[end] + step / length * extend_px
    side = (pts - centre) @ normal
    out = []
    for k in range(len(pts) - 1):
        s0, s1 = side[k], side[k + 1]
        if s0 * s1 > 0 or s0 == s1:
            continue
        t = s0 / (s0 - s1)
        out.append(pts[k] + t * (pts[k + 1] - pts[k]))
    # Drop near-duplicates (a crossing exactly at a polyline vertex).
    unique: list[np.ndarray] = []
    for p in out:
        if all(np.hypot(*(p - q)) > 2.0 for q in unique):
            unique.append(p)
    return unique


# --- keypoint derivation ------------------------------------------------------


def _inside(p: np.ndarray, width: float, height: float) -> bool:
    return bool(0 <= p[0] <= width and 0 <= p[1] <= height)


def _top_to_bottom(
    line_id: str, crossings: list[np.ndarray], curve: np.ndarray, found: dict[str, np.ndarray]
) -> np.ndarray:
    """Image direction along ``line_id`` that runs from its template top end
    to its bottom end, from landmarks already found on it, else downwards."""
    refs = [k.id for k in KEYPOINT_CLASSES if k.crossing is None and line_id in k.lines and k.id in found]
    tops = [r for r in refs if r.endswith("_top")]
    bottoms = [r for r in refs if r.endswith("_bottom")]
    middle = np.mean(crossings, axis=0) if crossings else curve.mean(axis=0)
    if tops and bottoms:
        d = found[bottoms[0]] - found[tops[0]]
    elif tops:
        d = middle - found[tops[0]]
    elif bottoms:
        d = found[bottoms[0]] - middle
    else:
        # The camera looks from the bottom touchline side, so the template's
        # top is further away and higher in the frame.
        d = np.array([0.0, 1.0])
    return d / max(float(np.hypot(*d)), 1e-12)


def derive_keypoints(
    lines: dict[str, np.ndarray],
    width: float,
    height: float,
    reach_px: float | None = None,
    min_angle_deg: float = MIN_CROSSING_ANGLE_DEG,
) -> dict[str, np.ndarray]:
    reach = REACH_PX * width / _REFERENCE_WIDTH if reach_px is None else reach_px
    found: dict[str, np.ndarray] = {}
    # Straight crossings first: they orient the lines that curves cross.
    for kp in [k for k in KEYPOINT_CLASSES if k.crossing is None]:
        a, b = kp.lines
        if a not in lines or b not in lines:
            continue
        p = cross_straight(lines[a], lines[b], min_angle_deg)
        if (
            p is not None
            and _inside(p, width, height)
            and distance_to_polyline(lines[a], p) <= reach
            and distance_to_polyline(lines[b], p) <= reach
        ):
            found[kp.id] = p
    pairs: dict[tuple[str, str], list[KeypointClass]] = {}
    for kp in KEYPOINT_CLASSES:
        if kp.crossing is not None:
            pairs.setdefault(kp.lines, []).append(kp)
    for (line_id, curve_id), kps in pairs.items():
        if line_id not in lines or curve_id not in lines or LINE_BY_ID[curve_id].kind != "curve":
            continue
        line, curve = lines[line_id], lines[curve_id]
        crossings = [
            p for p in cross_curve(line, curve, reach)
            if _inside(p, width, height) and distance_to_polyline(line, p) <= reach
        ]
        if not crossings or len(crossings) > 2:
            continue
        d = _top_to_bottom(line_id, crossings, curve, found)
        along = [float(p @ d) for p in crossings]
        by = {k.crossing: k.id for k in kps}
        if len(crossings) == 2:
            first, second = (0, 1) if along[0] <= along[1] else (1, 0)
            found[by["first"]], found[by["second"]] = crossings[first], crossings[second]
        else:
            # The curve's visible bulk lies between its two crossings.
            bulk = float(curve.mean(axis=0) @ d)
            found[by["first" if along[0] < bulk else "second"]] = crossings[0]
    return found

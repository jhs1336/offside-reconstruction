"""Measure a calibration against what the detectors found in its frame.

Nothing here knows how the calibration was made: it takes a mapping (a
homography from the pitch to the undistorted image, the lens coefficient
and the pitch size, and optionally the camera) and the frame's detections,
and measures how well one explains the other:

- *Landmarks:* the network's confident landmarks and the user's clicks,
  against where the calibration puts the same landmark.
- *Named lines:* classical line points the network named as a marking,
  against that marking (or its left-right twin, which the automatic fit may
  have used for a mirrored name) drawn through the calibration.
- *Any line:* every classical line point against the nearest predicted
  marking, whatever its name. This needs no network, so it also checks
  manual calibrations when the model is not installed.
- *Coverage:* how much of the predicted paint, inside the frame and on the
  grass, has detected paint near it. A calibration that puts markings where
  there are none scores low even when every detection lies on some marking.

Only line points on the grass (the classical field mask) are measured.
Distances are measured in the real (distorted) image to the predicted
markings as dense polylines, exactly to the polyline's segments.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field

import numpy as np
from scipy.spatial import cKDTree

from ..camera_model.models import CameraModel, camera_of
from ..hybrid_calibration.models import map_pitch_to_image
from ..hybrid_calibration.template import primitives
from ..models import PitchDimensions
from ..pitch_model import landmark_map
from ..semantic_markings.classes import LINE_BY_ID, LINE_IDS, mirrored
from ..semantic_markings.models import SemanticKeypoint
from .models import (
    GridLabel,
    GridLine,
    LandmarkResidual,
    LineResidual,
    ResidualStats,
    ResidualVector,
)

REFERENCE_WIDTH = 960.0
#: A detected line point this close to a predicted marking is explained by
#: it, and a predicted marking point this close to detected paint is
#: confirmed (px at 960 wide).
EXPLAINED_PX = 3.0
#: Network names and landmarks at least this confident are checked.
NAME_PROBABILITY = 0.5
LANDMARK_CONFIDENCE = 0.5
#: A named marking needs this many points to get its own residual.
MIN_NAMED_POINTS = 5
#: Spacing of predicted-marking samples (pitch metres) and of coverage
#: samples along them (px at 960 wide).
SAMPLE_STEP_M = 0.1
COVERAGE_STEP_PX = 3.0
#: World grid spacing and label spacing (m).
GRID_STEP_M = 5.0
LABEL_STEP_M = 10.0
#: Residual vectors kept for drawing, and detected segments. Line points
#: farther than ``UNEXPLAINED_PX`` from every predicted marking are not
#: residuals but paint the calibration does not explain (players, adverts,
#: or markings it misplaces): they are drawn as points instead.
MAX_VECTORS = 400
UNEXPLAINED_PX = 10.0
MAX_SEGMENTS = 400


@dataclass(frozen=True)
class Mapping:
    """A calibration as the validation sees it: ``distort(H @ [x, z, 1])``."""

    homography: np.ndarray
    lens_k: float
    dimensions: PitchDimensions
    width: int
    height: int
    camera: CameraModel | None = None

    def to_image(self, pitch: np.ndarray) -> np.ndarray:
        """``(n, 2)`` pitch metres to image pixels; behind the camera is ``nan``."""
        return map_pitch_to_image(self.homography, self.lens_k, self.width, self.height, pitch)

    @property
    def scale(self) -> float:
        return self.width / REFERENCE_WIDTH


@dataclass(frozen=True)
class Detections:
    """What the detectors found in the frame."""

    #: ``(n, 2)`` classical line points, source pixels.
    line_points: np.ndarray
    #: ``(n, line classes)`` network line probabilities at each point, or
    #: ``None`` without the network.
    line_probs: np.ndarray | None = None
    #: ``(m, 4)`` classical straight segments, for drawing.
    segments: np.ndarray | None = None
    keypoints: Sequence[SemanticKeypoint] = ()
    #: The classical detector's grass mask (any size), or ``None``.
    field: np.ndarray | None = None

    @property
    def source(self) -> str:
        return "network_and_classical" if self.line_probs is not None else "classical"


@dataclass(frozen=True)
class Click:
    """A landmark the user placed, with its world position (``y`` up)."""

    landmark_id: str
    u: float
    v: float
    x: float
    y: float
    z: float


@dataclass
class Measurements:
    landmarks: list[LandmarkResidual] = field(default_factory=list)
    landmark_stats: ResidualStats = field(default_factory=lambda: ResidualStats(count=0))
    click_stats: ResidualStats = field(default_factory=lambda: ResidualStats(count=0))
    lines: list[LineResidual] = field(default_factory=list)
    line_stats: ResidualStats = field(default_factory=lambda: ResidualStats(count=0))
    any_line_stats: ResidualStats = field(default_factory=lambda: ResidualStats(count=0))
    explained_share: float | None = None
    predicted_coverage: float | None = None
    vectors: list[ResidualVector] = field(default_factory=list)
    unexplained: list[tuple[float, float]] = field(default_factory=list)
    segments: list[list[float]] = field(default_factory=list)
    grid: list[GridLine] = field(default_factory=list)
    labels: list[GridLabel] = field(default_factory=list)


def stats(errors: np.ndarray | Sequence[float]) -> ResidualStats:
    e = np.asarray(errors, dtype=np.float64)
    e = e[np.isfinite(e)]
    if not len(e):
        return ResidualStats(count=0)
    return ResidualStats(count=int(len(e)), rms_px=float(np.sqrt(np.mean(e**2))), median_px=float(np.median(e)),
                         p90_px=float(np.percentile(e, 90)), max_px=float(e.max()))


def _runs(points: np.ndarray, ok: np.ndarray) -> list[np.ndarray]:
    """Consecutive runs of ``ok`` points with at least two points."""
    out, start = [], None
    for i, good in enumerate(list(ok) + [False]):
        if good and start is None:
            start = i
        elif not good and start is not None:
            if i - start >= 2:
                out.append(points[start:i])
            start = None
    return out


def _image_polylines(mapping: Mapping, pitch: np.ndarray, margin: float) -> list[np.ndarray]:
    """A pitch polyline through the calibration, split where it goes behind
    the camera or far outside the frame."""
    image = mapping.to_image(pitch)
    ok = np.all(np.isfinite(image), axis=1)
    ok &= (image[:, 0] > -margin) & (image[:, 0] < mapping.width + margin)
    ok &= (image[:, 1] > -margin) & (image[:, 1] < mapping.height + margin)
    return _runs(image, ok)


def predicted_markings(mapping: Mapping) -> dict[str, list[np.ndarray]]:
    """Line class -> image polylines of that ground marking."""
    margin = 0.5 * max(mapping.width, mapping.height)
    out = {}
    for class_id, prim in primitives(mapping.dimensions).items():
        lines = _image_polylines(mapping, prim.samples(SAMPLE_STEP_M), margin)
        if lines:
            out[class_id] = lines
    return out


class PolylineIndex:
    """Exact distances from points to a set of polylines."""

    def __init__(self, polylines: Sequence[np.ndarray]) -> None:
        a, b = [], []
        for line in polylines:
            a.append(line[:-1])
            b.append(line[1:])
        self.a = np.concatenate(a) if a else np.zeros((0, 2))
        self.b = np.concatenate(b) if b else np.zeros((0, 2))
        self.tree = cKDTree((self.a + self.b) / 2) if len(self.a) else None

    def __len__(self) -> int:
        return len(self.a)

    def nearest(self, points: np.ndarray, k: int = 8) -> tuple[np.ndarray, np.ndarray]:
        """Distance to the nearest segment and the nearest point on it, for
        ``(n, 2)`` points. ``inf`` when there are no segments."""
        n = len(points)
        if self.tree is None or not n:
            return np.full(n, np.inf), np.full((n, 2), np.nan)
        k = min(k, len(self.a))
        _, idx = self.tree.query(points, k=k)
        idx = idx.reshape(n, k)
        a, b = self.a[idx], self.b[idx]
        d = b - a
        length2 = np.maximum((d**2).sum(-1), 1e-12)
        t = np.clip(((points[:, None, :] - a) * d).sum(-1) / length2, 0, 1)
        foot = a + t[..., None] * d
        dist = np.hypot(*(points[:, None, :] - foot).transpose(2, 0, 1))
        best = dist.argmin(axis=1)
        rows = np.arange(n)
        return dist[rows, best], foot[rows, best]


def _on_field(points: np.ndarray, field_mask: np.ndarray | None, width: int, height: int) -> np.ndarray:
    if field_mask is None or not len(points):
        return np.ones(len(points), dtype=bool)
    fy = np.clip((points[:, 1] * field_mask.shape[0] / height).astype(int), 0, field_mask.shape[0] - 1)
    fx = np.clip((points[:, 0] * field_mask.shape[1] / width).astype(int), 0, field_mask.shape[1] - 1)
    return field_mask[fy, fx].astype(bool)


def _resample(line: np.ndarray, step: float) -> np.ndarray:
    seg = np.hypot(*np.diff(line, axis=0).T)
    s = np.concatenate([[0], np.cumsum(seg)])
    if s[-1] <= 0:
        return line[:1]
    at = np.arange(0, s[-1], step)
    return np.column_stack([np.interp(at, s, line[:, 0]), np.interp(at, s, line[:, 1])])


def landmark_residuals(mapping: Mapping, keypoints: Sequence[SemanticKeypoint], clicks: Sequence[Click]
                       ) -> list[LandmarkResidual]:
    """Network landmarks (confident ones) and clicks against the calibration."""
    template = landmark_map(mapping.dimensions)
    out = []
    kps = [k for k in keypoints if k.confidence >= LANDMARK_CONFIDENCE and k.landmark_id in template]
    if kps:
        pitch = np.array([(template[k.landmark_id].x, template[k.landmark_id].z) for k in kps])
        image = mapping.to_image(pitch)
        for k, (x, z), p in zip(kps, pitch, image):
            out.append(_residual(k.landmark_id, "network", k.u, k.v, p, x, 0.0, z, k.confidence))
    camera = None
    if mapping.camera is not None and mapping.camera.status == "ok":
        camera = camera_of(mapping.camera)
    for c in clicks:
        if c.y == 0:
            p = mapping.to_image(np.array([[c.x, c.z]]))[0]
        elif camera is not None:
            q, front = camera.project(np.array([[c.x, c.y, c.z]]))
            p = q[0] if front[0] else np.array([np.nan, np.nan])
        else:
            p = np.array([np.nan, np.nan])
        out.append(_residual(c.landmark_id, "click", c.u, c.v, p, c.x, c.y, c.z, 1.0))
    return out


def _residual(landmark_id: str, source: str, u: float, v: float, p: np.ndarray, x: float, y: float, z: float,
              confidence: float) -> LandmarkResidual:
    ok = bool(np.all(np.isfinite(p)))
    return LandmarkResidual(
        landmark_id=landmark_id, source=source, u=float(u), v=float(v),
        predicted_u=float(p[0]) if ok else None, predicted_v=float(p[1]) if ok else None,
        error_px=float(np.hypot(p[0] - u, p[1] - v)) if ok else None,
        x=float(x), y=float(y), z=float(z), confidence=float(confidence))


def named_residuals(predicted: dict[str, list[np.ndarray]], points: np.ndarray, probs: np.ndarray
                    ) -> tuple[list[LineResidual], np.ndarray, np.ndarray, np.ndarray]:
    """Per named marking, the distances of its points to it (or to its
    left-right twin, whichever they fit better). Also every named point,
    its distance and the nearest point of its marking."""
    ground = [i for i, c in enumerate(LINE_IDS) if LINE_BY_ID[c].marking_id is not None]
    empty = np.zeros((0, 2))
    if not len(points) or not ground:
        return [], np.zeros(0), empty, empty
    sub = probs[:, ground]
    best = sub.argmax(axis=1)
    named = sub[np.arange(len(points)), best] >= NAME_PROBABILITY
    out, dists, pts_all, feet = [], [], [], []
    for j, c in enumerate(ground):
        class_id = LINE_IDS[c]
        sel = named & (best == j)
        if sel.sum() < MIN_NAMED_POINTS:
            continue
        pts = points[sel]
        options = [PolylineIndex(predicted[name]).nearest(pts)
                   for name in dict.fromkeys((class_id, mirrored(class_id))) if name in predicted]
        if not options:
            dist, foot = np.full(len(pts), np.inf), np.full((len(pts), 2), np.nan)
        else:
            dist, foot = min(options, key=lambda o: float(np.median(np.minimum(o[0], 1e6))))
        dists.append(dist)
        pts_all.append(pts)
        feet.append(foot)
        out.append(LineResidual(class_id=class_id, stats=stats(dist)))
    if not out:
        return [], np.zeros(0), empty, empty
    return out, np.concatenate(dists), np.concatenate(pts_all), np.concatenate(feet)


def _vectors(points: np.ndarray, feet: np.ndarray, dist: np.ndarray, limit: float) -> list[ResidualVector]:
    """A spread-out sample of residual vectors no longer than ``limit``."""
    keep = np.isfinite(dist) & (dist <= limit)
    points, feet, dist = points[keep], feet[keep], dist[keep]
    step = max(1, len(points) // MAX_VECTORS)
    return [ResidualVector(u=round(float(p[0]), 2), v=round(float(p[1]), 2), to_u=round(float(f[0]), 2),
                           to_v=round(float(f[1]), 2), error_px=round(float(e), 3))
            for p, f, e in zip(points[::step], feet[::step], dist[::step])]


def world_grid(mapping: Mapping) -> tuple[list[GridLine], list[GridLabel]]:
    """Lines of constant pitch ``x`` and ``z`` every ``GRID_STEP_M`` (and the
    far edges), and labelled crossings every ``LABEL_STEP_M`` inside the frame."""
    d = mapping.dimensions
    margin = 0.25 * max(mapping.width, mapping.height)

    def values(limit: float) -> list[float]:
        vals = list(np.arange(0.0, limit + 1e-9, GRID_STEP_M))
        if limit - vals[-1] > 1e-6:
            vals.append(limit)
        return [float(v) for v in vals]

    lines = []
    for axis, limit, other in (("x", d.length, d.width), ("z", d.width, d.length)):
        t = np.arange(0.0, other + 1e-9, 0.25)
        for value in values(limit):
            pitch = np.column_stack([np.full_like(t, value), t]) if axis == "x" else np.column_stack([t, np.full_like(t, value)])
            polys = _image_polylines(mapping, pitch, margin)
            if polys:
                lines.append(GridLine(axis=axis, value_m=round(value, 2),
                                      polylines=[[(round(float(u), 1), round(float(v), 1)) for u, v in p] for p in polys]))
    xs = np.arange(0.0, d.length + 1e-9, LABEL_STEP_M)
    zs = np.arange(0.0, d.width + 1e-9, LABEL_STEP_M)
    cross = np.array([(x, z) for x in xs for z in zs])
    image = mapping.to_image(cross)
    labels = [GridLabel(x=float(x), z=float(z), u=float(u), v=float(v))
              for (x, z), (u, v) in zip(cross, image)
              if np.isfinite(u) and 0 <= u <= mapping.width and 0 <= v <= mapping.height]
    return lines, labels


def measure(mapping: Mapping, detections: Detections | None, clicks: Sequence[Click] = ()) -> Measurements:
    """Every measurement of the calibration against the frame."""
    out = Measurements()
    keypoints = detections.keypoints if detections is not None else ()
    out.landmarks = landmark_residuals(mapping, keypoints, clicks)
    out.landmark_stats = stats([r.error_px for r in out.landmarks if r.source == "network" and r.error_px is not None])
    out.click_stats = stats([r.error_px for r in out.landmarks if r.source == "click" and r.error_px is not None])
    out.grid, out.labels = world_grid(mapping)
    if detections is None:
        return out

    w, h = mapping.width, mapping.height
    predicted = predicted_markings(mapping)
    index = PolylineIndex([line for lines in predicted.values() for line in lines])
    pts = np.asarray(detections.line_points, dtype=np.float64).reshape(-1, 2)
    on_grass = _on_field(pts, detections.field, w, h)
    probs = None if detections.line_probs is None else np.asarray(detections.line_probs)[on_grass]
    pts = pts[on_grass]
    explained_px = EXPLAINED_PX * mapping.scale
    if len(pts):
        dist, foot = index.nearest(pts)
        out.any_line_stats = stats(dist)
        out.explained_share = float(np.mean(dist <= explained_px))
        far = UNEXPLAINED_PX * mapping.scale
        if probs is not None:
            out.lines, named, npts, nfeet = named_residuals(predicted, pts, probs)
            out.line_stats = stats(named)
            out.vectors = _vectors(npts, nfeet, named, far)
        else:
            out.vectors = _vectors(pts, foot, dist, far)
        loose = pts[~(dist <= far)]
        loose = loose[:: max(1, len(loose) // MAX_VECTORS)]
        out.unexplained = [(round(float(u), 1), round(float(v), 1)) for u, v in loose]
        tree = cKDTree(pts)
        samples = [_resample(line, COVERAGE_STEP_PX * mapping.scale) for lines in predicted.values() for line in lines]
        samples = np.concatenate(samples) if samples else np.zeros((0, 2))
        inside = (samples[:, 0] >= 2) & (samples[:, 0] <= w - 2) & (samples[:, 1] >= 2) & (samples[:, 1] <= h - 2)
        samples = samples[inside]
        samples = samples[_on_field(samples, detections.field, w, h)]
        if len(samples):
            near, _ = tree.query(samples, k=1, distance_upper_bound=explained_px)
            out.predicted_coverage = float(np.mean(np.isfinite(near)))
        else:
            out.predicted_coverage = 0.0
    else:
        out.explained_share = 0.0
        out.predicted_coverage = 0.0
    if detections.segments is not None and len(detections.segments):
        seg = np.asarray(detections.segments, dtype=np.float64).reshape(-1, 4)
        order = np.argsort(-np.hypot(seg[:, 2] - seg[:, 0], seg[:, 3] - seg[:, 1]))[:MAX_SEGMENTS]
        out.segments = [[round(float(v), 1) for v in seg[i]] for i in order]
    return out

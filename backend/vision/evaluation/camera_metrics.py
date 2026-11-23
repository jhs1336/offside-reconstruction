"""Metrics for the camera model against SoccerNet annotations.

A homography can only be scored on the ground. A camera can also be scored
on the goal frames, which SoccerNet annotates (each post and crossbar, as
a polyline of usually two points) and which stand above the ground: the
posts 2.44 m tall, the crossbar on top. They are the 3D test.

:class:`GoalFrameScore` scores one structure (a post or a crossbar) as
correct at ``t`` px when every annotated point lies within ``t`` px of the
camera's image of the structure's centreline, in the spirit of the ground
metric of ``semantic_metrics.CalibrationScore``. ``symmetric`` scoring also
accepts the pitch turned end for end, as the ground metric does; the turn
is chosen on the ground markings, then applied to the goals, so a camera
cannot pick a different end for its goals than for its lines.
"""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Callable
from dataclasses import dataclass, field

import numpy as np

from backend.vision.calibration.camera_model.camera import Camera
from backend.vision.calibration.camera_model.goal_frame import goal_segments
from backend.vision.calibration.models import PitchDimensions
from backend.vision.calibration.pitch_model import DEFAULT_PITCH
from backend.vision.calibration.semantic_markings.classes import LINE_BY_ID
from backend.vision.calibration.semantic_markings.labels import SemanticLabels, distance_to_polyline

Projector = Callable[[np.ndarray], np.ndarray]


def half_turned(camera: Camera, dims: PitchDimensions) -> Camera:
    """The same camera with the pitch turned end for end: world ``(x, y, z)``
    becomes ``(L - x, y, W - z)``, a half turn about the vertical through
    the centre spot."""
    turn = np.diag([-1.0, 1.0, -1.0])
    centre = turn @ camera.centre + np.array([dims.length, 0.0, dims.width])
    return Camera(camera.focal_px, camera.rotation @ turn, centre, camera.width, camera.height, camera.lens_k)


def structure_errors(camera: Camera, truth: SemanticLabels, dims: PitchDimensions = DEFAULT_PITCH,
                     samples: int = 64) -> dict[str, float]:
    """Annotated goal-frame class -> the largest distance (px) of its
    annotated points from the camera's image of it; ``inf`` when the
    structure is behind the camera."""
    segments = goal_segments(dims)
    out = {}
    for class_id, pts in truth.lines.items():
        if LINE_BY_ID[class_id].kind != "goal_frame" or class_id not in segments:
            continue
        image, front = camera.project(segments[class_id].samples(samples))
        if front.sum() < 2:
            out[class_id] = float("inf")
            continue
        poly = image[front]
        out[class_id] = float(max(distance_to_polyline(poly, p) for p in pts))
    return out


@dataclass
class GoalFrameScore:
    tolerances_px: tuple[float, ...] = (5.0, 10.0, 20.0)
    frames: int = 0
    fitted: int = 0
    structures: int = 0
    structures_in_fitted: int = 0
    correct: dict[float, int] = field(default_factory=lambda: defaultdict(int))
    perfect_frames: dict[float, int] = field(default_factory=lambda: defaultdict(int))
    #: Per kind (``post``/``crossbar``): correct at each tolerance, and count.
    by_kind: dict[str, dict[float, int]] = field(default_factory=dict)
    kind_count: dict[str, int] = field(default_factory=lambda: defaultdict(int))
    worst_px: list[float] = field(default_factory=list)

    def add(self, errors: dict[str, float] | None, annotated: int) -> None:
        """Score one frame with ``annotated`` goal structures; ``errors`` is
        ``None`` when there is no camera."""
        if not annotated:
            return
        self.frames += 1
        self.structures += annotated
        if errors is None:
            return
        self.fitted += 1
        self.structures_in_fitted += annotated
        for t in self.tolerances_px:
            ok = [e <= t for e in errors.values()]
            self.correct[t] += sum(ok)
            self.perfect_frames[t] += all(ok)
        for name, e in errors.items():
            kind = "crossbar" if name.endswith("crossbar") else "post"
            self.kind_count[kind] += 1
            counts = self.by_kind.setdefault(kind, defaultdict(int))
            for t in self.tolerances_px:
                counts[t] += e <= t
        self.worst_px.append(max(errors.values()))

    def merge(self, other: GoalFrameScore) -> None:
        self.frames += other.frames
        self.fitted += other.fitted
        self.structures += other.structures
        self.structures_in_fitted += other.structures_in_fitted
        for t in self.tolerances_px:
            self.correct[t] += other.correct[t]
            self.perfect_frames[t] += other.perfect_frames[t]
        for kind, counts in other.by_kind.items():
            mine = self.by_kind.setdefault(kind, defaultdict(int))
            for t, v in counts.items():
                mine[t] += v
        for kind, v in other.kind_count.items():
            self.kind_count[kind] += v
        self.worst_px += other.worst_px

    def summary(self) -> dict:
        worst = np.array(self.worst_px)
        return {
            "frames_with_goals": self.frames,
            "completeness": self.fitted / self.frames if self.frames else 0.0,
            "structure_accuracy": {f"{t:g}px": self.correct[t] / self.structures if self.structures else 0.0
                                   for t in self.tolerances_px},
            "structure_accuracy_when_fitted": {
                f"{t:g}px": self.correct[t] / self.structures_in_fitted if self.structures_in_fitted else 0.0
                for t in self.tolerances_px},
            "by_kind_when_fitted": {
                kind: {f"{t:g}px": self.by_kind.get(kind, {}).get(t, 0) / n if n else 0.0 for t in self.tolerances_px}
                for kind, n in self.kind_count.items()},
            "frames_all_structures_within": {
                f"{t:g}px": self.perfect_frames[t] / self.frames if self.frames else 0.0 for t in self.tolerances_px},
            "fitted_frame_worst_px": {f"p{q}": float(np.percentile(worst, q)) if len(worst) else float("nan")
                                      for q in (50, 75, 90)},
        }


def goal_count(truth: SemanticLabels) -> int:
    return sum(LINE_BY_ID[k].kind == "goal_frame" for k in truth.lines)

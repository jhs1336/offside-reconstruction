"""Output of the learned semantic pitch-marking detector.

Coordinates are source-image pixels, continuous, with the frame spanning
``[0, image_width] x [0, image_height]``. Every keypoint ID is a template
landmark ID and every line names its template marking, so detections can be
matched to the pitch template directly (see :func:`detector.correspondences`).
"""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

from ..models import Point2


class _Model(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")


class SemanticKeypoint(_Model):
    #: Template landmark ID (see ``pitch_model.landmarks``).
    landmark_id: str
    u: float
    v: float
    #: Peak heatmap value, 0..1.
    confidence: float = Field(ge=0, le=1)


class SemanticLine(_Model):
    #: Line class ID (see ``classes.LINE_CLASSES``).
    class_id: str
    kind: Literal["straight", "curve", "goal_frame"]
    #: Template marking, ``None`` for goal posts and crossbars.
    marking_id: str | None
    #: For a straight edge of a template polyline, the index of its first
    #: point (see ``classes.LineClass.edge``).
    edge: int | None
    #: Two end points for straight lines and the goal frame, an ordered
    #: polyline for curves.
    points: list[Point2]
    #: Typical heatmap value along the line, 0..1.
    confidence: float = Field(ge=0, le=1)


class SemanticDetection(_Model):
    method: Literal["learned_semantic"] = "learned_semantic"
    #: Checkpoint the detection came from.
    model: str
    image_width: int
    image_height: int
    #: Network input size the frame was resized to.
    input_width: int
    input_height: int
    keypoints: list[SemanticKeypoint] = []
    lines: list[SemanticLine] = []
    warnings: list[str] = []

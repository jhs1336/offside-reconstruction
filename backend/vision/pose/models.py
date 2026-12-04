"""Stored 2D landmarks of a frame's people, keyed by their detection.

Coordinates are source pixels ``(u, v)`` from the frame's top-left corner,
as the detections. Every person has one entry per canonical landmark
(``landmarks.LANDMARKS``), ``None`` where the model cannot give it.
"""

from __future__ import annotations

from datetime import datetime
from typing import Literal

from pydantic import BaseModel, ConfigDict

from .landmarks import KeypointFormat, LandmarkSource

SCHEMA_VERSION = 1

#: ``clear``: the landmarks lie on the person and no one overlaps them;
#: ``crowded``: someone overlaps the person, but the landmarks lie on them;
#: ``sparse``: too few landmarks are seen to tell (small, blurred or
#: hidden people);
#: ``doubtful``: a share of the seen landmarks lies off the person (on a
#: neighbour, or nowhere), or the skeleton covers too little of the box.
#: A doubtful person's landmarks may belong to someone else.
AssociationStatus = Literal["clear", "crowded", "sparse", "doubtful"]


class _Model(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")


class LandmarkModelInfo(_Model):
    name: str
    family: Literal["heatmap", "simcc"]
    weights: str
    licence: str
    trained_on: str
    #: The model's own keypoints, mapped to the canonical landmarks.
    keypoint_format: KeypointFormat
    #: Network input (width, height).
    input_size: tuple[int, int]
    device: str
    flip_test: bool
    #: Canonical landmark names, in the order of every ``PersonLandmarks.points``.
    landmarks: list[str]
    #: Each landmark's source: predicted, derived from two others, missing.
    sources: list[LandmarkSource]
    #: The confidence at or above which a landmark counts as seen: where
    #: 95% of seen COCO-WholeBody landmarks at broadcast size are within 10%
    #: of the person's height (docs/experiments/pose-2d.md).
    confidence_threshold: float


class LandmarkAssociation(_Model):
    status: AssociationStatus
    #: Share of the seen landmarks on the person: inside their mask (grown
    #: by a few pixels) when they have one, else inside their box (grown by
    #: a tenth of its height).
    on_person: float
    #: Seen landmarks off the person and on another person's mask or box.
    on_others: int
    #: The largest share of the person's box another person's box covers.
    overlap: float
    #: Extent of the seen landmarks over the box, along whichever side they
    #: cover more of (height for an upright player, width for a dive).
    span: float
    #: What ``on_person`` was measured against.
    reference: Literal["mask", "box"]


class PersonLandmarks(_Model):
    #: The detection's ID (``det_000``).
    id: str
    #: One ``(u, v, confidence)`` per canonical landmark, ``None`` when the
    #: model cannot give it.
    points: list[tuple[float, float, float] | None]
    #: How many landmarks are seen (confidence at or above the threshold).
    seen: int
    association: LandmarkAssociation


class FrameLandmarks(_Model):
    schema_version: int = SCHEMA_VERSION
    created_at: datetime
    width: int
    height: int
    model: LandmarkModelInfo
    people: list[PersonLandmarks]
    elapsed_s: float

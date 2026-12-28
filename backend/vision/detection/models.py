"""Detection results for one frame.

Every coordinate is in the pixels of the frame that was analysed, which is
the original video frame at its original resolution. Coordinates are
continuous with the origin at the top-left corner of the top-left pixel, so
the frame spans ``0 <= x <= width`` and ``0 <= y <= height`` (the same frame
as the incident annotations, ``source_pixels_top_left``). Whatever resizing
or tiling a detector does internally is undone before a result is made.

A mask is COCO run-length encoding of a full-frame binary image (see
``masks``), so it too is in source pixels.
"""

from __future__ import annotations

from datetime import datetime
from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field

from .classes import DetectionClass

SCHEMA_VERSION = 2

Finite = Annotated[float, Field(allow_inf_nan=False)]


class _Model(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")


class BoundingBox(_Model):
    """Axis-aligned box in source pixels; ``x_min < x_max``, ``y_min < y_max``."""

    x_min: Finite
    y_min: Finite
    x_max: Finite
    y_max: Finite

    @property
    def width(self) -> float:
        return self.x_max - self.x_min

    @property
    def height(self) -> float:
        return self.y_max - self.y_min

    @property
    def area(self) -> float:
        return max(0.0, self.width) * max(0.0, self.height)

    @property
    def bottom_centre(self) -> tuple[float, float]:
        return ((self.x_min + self.x_max) / 2, self.y_max)

    def as_list(self) -> list[float]:
        return [self.x_min, self.y_min, self.x_max, self.y_max]


class SegmentationMask(_Model):
    """A binary mask over the whole frame, as uncompressed COCO RLE.

    ``counts`` alternates runs of 0 and 1, starting with 0, over the pixels
    in column-major order (down the first column, then the next), as in
    COCO; ``size`` is ``[height, width]``.
    """

    encoding: Literal["coco_rle"] = "coco_rle"
    size: tuple[int, int]
    counts: list[int]
    #: Number of pixels in the mask.
    area: int


class Detection(_Model):
    #: Unique within this result, ordered by confidence (``det_000`` first).
    id: str
    class_name: DetectionClass
    #: The model's score for this class, 0 to 1 (for a detection moved by a
    #: role limit, its score for the class it was moved from). Not a
    #: calibrated probability: compare it only with thresholds measured for
    #: the same model (see ``DetectorInfo.thresholds``).
    confidence: Annotated[float, Field(ge=0, le=1)]
    #: The label the model itself gave, before mapping to ``class_name``.
    model_label: str
    #: The model's score for each class it knows, for this same object
    #: (e.g. how close a goalkeeper came to being a player). ``None`` when
    #: the model output does not give them.
    class_scores: dict[DetectionClass, float] | None = None
    #: Set when a per-frame role limit (e.g. at most three referees) moved
    #: this detection from that class to ``class_name``.
    role_limited_from: DetectionClass | None = None
    #: How many other network queries found this same object and were
    #: merged into it (``duplicates``); their scores are in ``class_scores``.
    merged_duplicates: int = 0
    #: Missed at first, and found in a part of the frame looked at larger
    #: (``closer``).
    closer_look: bool = False
    #: Merged into someone as if the two were one (``FrameDetections.merged``), and
    #: brought back: as the frames around show both of them (``tracks``,
    #: ``tracking.missing.find_merged``), or because the user said so (``user``).
    put_back: Literal["tracks", "user"] | None = None
    #: The class the network gave, when the kit check (``roles``) changed
    #: it; ``None`` when it agreed.
    network_class: DetectionClass | None = None
    #: The kit-check rule that changed the class: ``team_kit`` (one of a
    #: group of people in one kit, so not an official), ``odd_kit`` (a kit
    #: neither team wears, so not an outfield player) or ``keeper_position``
    #: (a "goalkeeper" in an odd kit standing far from both penalty areas).
    role_rule: Literal["team_kit", "odd_kit", "keeper_position"] | None = None
    #: The frame's main kit group (0 or 1, in the order the kit check found
    #: them) this person belongs to; ``None`` for a kit in neither, such as
    #: a referee's or a goalkeeper's. Not a team identity across frames.
    kit_group: int | None = None
    box: BoundingBox
    mask: SegmentationMask | None = None
    #: How the mask was obtained: from the same detection, or from a
    #: separate segmentation model's detection matched to this box.
    mask_source: Literal["same_model", "matched_segmentation"] | None = None
    #: Intersection over union of this box with the matched segmentation
    #: detection's box, when ``mask_source`` is ``matched_segmentation``.
    mask_match_iou: float | None = None
    #: ``corrected`` when the user set ``class_name`` by hand.
    source: Literal["automatic", "corrected"] = "automatic"
    #: For a corrected detection, the class the system had given it.
    automatic_class: DetectionClass | None = None


class ModelInfo(_Model):
    """One network that took part, for provenance."""

    #: What it does here: ``detection``, or ``segmentation`` (masks only).
    role: Literal["detection", "segmentation"]
    architecture: str
    weights: str
    #: SHA-256 of the weights file, when it is a local file.
    weights_sha256: str | None = None
    #: Where the weights came from, e.g. "COCO-pretrained (Roboflow)".
    trained_on: str
    #: Square input size the network runs at, or the (height, width) used.
    input_size: tuple[int, int]
    labels: list[str]


class DetectorInfo(_Model):
    name: str
    package: str
    package_version: str | None
    device: str
    models: list[ModelInfo]
    #: Detections scoring below this were not kept.
    keep_threshold: float
    #: Boxes of the same kind overlapping by at least this IoU were merged
    #: into one detection (``duplicates``); ``None``: not merged.
    duplicate_iou: float | None = None
    #: The settings of the closer look at the frame's parts (``closer``);
    #: ``None``: the frame was looked at once, as a whole.
    closer_look: dict | None = None
    #: Per-class thresholds measured by experiment, at which a detection is
    #: shown by default; ``None`` when none have been measured for this model.
    thresholds: dict[str, float] | None = None
    #: The classes this detector can produce at all.
    classes: list[DetectionClass]


class ImageInfo(_Model):
    width: int
    height: int
    #: SHA-256 of the analysed RGB pixels (``backend.vision.video.pixel_sha256``),
    #: linking the result to the exact frame.
    pixel_sha256: str
    coordinate_frame: Literal["source_pixels_top_left"] = "source_pixels_top_left"


class KitCheckInfo(_Model):
    """What the kit check (``roles``) did in this frame."""

    #: People it checked, and how many of them were confident enough to be
    #: compared with each other (the context).
    people: int
    context: int
    #: Main kit groups (teams) found among the context: 0, 1 or 2.
    kit_groups: int
    #: People whose class it changed from the network's.
    changed: int
    #: The rules applied: ``team_kit``, ``odd_kit`` unless turned off, and
    #: ``keeper_position`` when the frame is calibrated.
    rules: list[str]
    #: Whether pitch positions (from the frame's calibration) were used.
    positions: bool = False


class FrameDetections(_Model):
    #: Version 2 added duplicate merging and the kit check; version 1
    #: results (without them) are still read.
    schema_version: Literal[1, 2] = SCHEMA_VERSION
    created_at: datetime
    image: ImageInfo
    detector: DetectorInfo
    detections: list[Detection]
    #: People only a closer look at the frame's parts showed (``closer``), numbered
    #: on from ``detections``. They are not among those until the user says who
    #: they are.
    closer: list[Detection] = []
    #: People's boxes merged into another's (``duplicates``), numbered on from
    #: ``closer``: the same person found twice, or someone behind them. They join
    #: the detections when the tracks show two people there, or the user says so.
    merged: list[Detection] = []
    #: What the kit check did; ``None`` when the network's own roles are
    #: used as they are.
    kit_check: KitCheckInfo | None = None
    #: Things the user should know, e.g. that roles are not identified.
    warnings: list[str] = []
    elapsed_s: float

    def of_class(self, *names: DetectionClass) -> list[Detection]:
        return [d for d in self.detections if d.class_name in names]

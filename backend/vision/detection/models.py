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

SCHEMA_VERSION = 1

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
    box: BoundingBox
    mask: SegmentationMask | None = None
    #: How the mask was obtained: from the same detection, or from a
    #: separate segmentation model's detection matched to this box.
    mask_source: Literal["same_model", "matched_segmentation"] | None = None
    #: Intersection over union of this box with the matched segmentation
    #: detection's box, when ``mask_source`` is ``matched_segmentation``.
    mask_match_iou: float | None = None
    source: Literal["automatic"] = "automatic"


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


class FrameDetections(_Model):
    schema_version: Literal[1] = SCHEMA_VERSION
    created_at: datetime
    image: ImageInfo
    detector: DetectorInfo
    detections: list[Detection]
    #: Things the user should know, e.g. that roles are not identified.
    warnings: list[str] = []
    elapsed_s: float

    def of_class(self, *names: DetectionClass) -> list[Detection]:
        return [d for d in self.detections if d.class_name in names]

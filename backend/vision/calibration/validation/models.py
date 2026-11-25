"""Output of calibration validation.

A validation checks one calibration (automatic or manual) of one frame
against what the detectors found in that frame, independently of how the
calibration was made. It carries:

- the numbers: reprojection errors of detected landmarks, detected line
  points and the user's clicks, how much of the detected paint the
  calibration explains, and how much of the predicted paint is really there;
- the decision: whether the calibration may be accepted without a person
  looking at it (``acceptance``), and why not;
- the overlay: detected lines and landmarks, residual vectors and the world
  grid drawn through the calibration, for the debug image and the UI.

Pixel values are source pixels. Thresholds in ``acceptance`` are at 960 px
wide, the SoccerNet frames' width, and are scaled to the frame.
"""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict

from ..models import Point2

Decision = Literal["accepted", "needs_review", "failed"]
EvidenceSource = Literal["network_and_classical", "classical", "clicks_only"]


class _Model(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")


class ResidualStats(_Model):
    """Summary of a set of image distances (px)."""

    count: int
    rms_px: float | None = None
    median_px: float | None = None
    p90_px: float | None = None
    max_px: float | None = None


class LandmarkResidual(_Model):
    """A landmark found in the image (by the network, or clicked) and where
    the calibration puts it."""

    landmark_id: str
    source: Literal["network", "click"]
    u: float
    v: float
    #: Where the calibration puts the landmark (lens included); ``None``
    #: when it puts it behind the camera.
    predicted_u: float | None
    predicted_v: float | None
    error_px: float | None
    #: World position of the landmark (metres; ``y`` up).
    x: float
    y: float
    z: float
    #: Network confidence, 1 for clicks.
    confidence: float = 1.0


class LineResidual(_Model):
    """Detected line points the network named as one marking, against that
    marking drawn through the calibration."""

    #: Semantic line class (``semantic_markings.classes``).
    class_id: str
    stats: ResidualStats


class ResidualVector(_Model):
    """From a detected line point to the predicted marking it belongs to."""

    u: float
    v: float
    to_u: float
    to_v: float
    error_px: float


class GridLine(_Model):
    """A line of constant pitch coordinate drawn through the calibration."""

    axis: Literal["x", "z"]
    value_m: float
    polylines: list[list[Point2]]


class GridLabel(_Model):
    """A grid crossing inside the frame, labelled with its pitch position."""

    x: float
    z: float
    u: float
    v: float


class Check(_Model):
    """One acceptance check: a measured value against its threshold."""

    id: str
    label: str
    value: float | None
    threshold: float
    #: ``max``: the value must not exceed the threshold; ``min``: it must reach it.
    kind: Literal["max", "min"]
    passed: bool


class Reliability(_Model):
    """How often calibrations with this decision were wrong in the
    experiment that set the thresholds (docs/experiments/calibration-validation.md)."""

    #: Frames of the held-out test matches with this decision, and how many
    #: of those were wrong (some annotated marking off by more than the
    #: tolerance), with a two-sided 95% interval on the rate.
    frames: int
    wrong: int
    wrong_rate: float
    wrong_rate_low: float
    wrong_rate_high: float
    tolerance_px: float
    split: str


class Acceptance(_Model):
    decision: Decision
    #: ``rule``: the experiment-tuned rule decided (automatic calibrations
    #: without corrections); ``user``: a person placed points, so the rule,
    #: which was tuned without them, only advises.
    basis: Literal["rule", "user"]
    checks: list[Check] = []
    #: Why the calibration is not accepted, written for the user.
    reasons: list[str] = []
    #: Measured reliability of this decision; ``None`` when no experiment
    #: covers it (for example, manual calibrations).
    reliability: Reliability | None = None


class ValidationOverlay(_Model):
    """What the debug image and the UI draw."""

    #: Classical straight segments ``[u1, v1, u2, v2]``.
    detected_segments: list[list[float]] = []
    #: Residual vectors from a sample of detected line points to their
    #: marking (named points, when the network ran) or to the nearest one.
    line_residuals: list[ResidualVector] = []
    #: A sample of detected line points far from every predicted marking.
    unexplained_points: list[Point2] = []
    world_grid: list[GridLine] = []
    grid_labels: list[GridLabel] = []


class CalibrationValidation(_Model):
    method: Literal["automatic", "manual"]
    #: What the calibration could be checked against.
    evidence: EvidenceSource
    image_width: int
    image_height: int
    acceptance: Acceptance
    #: Landmarks (network and clicks) and their reprojection errors.
    landmarks: list[LandmarkResidual] = []
    landmark_stats: ResidualStats = ResidualStats(count=0)
    click_stats: ResidualStats = ResidualStats(count=0)
    #: Named detected line points to their own predicted marking, per marking
    #: and over all of them.
    lines: list[LineResidual] = []
    line_stats: ResidualStats = ResidualStats(count=0)
    #: Every detected line point to the nearest predicted marking, whatever
    #: its name, and the share within ``explained_px`` of one.
    any_line_stats: ResidualStats = ResidualStats(count=0)
    explained_share: float | None = None
    explained_px: float = 0.0
    #: Share of the predicted markings inside the frame (and on the grass)
    #: with detected paint within ``explained_px``.
    predicted_coverage: float | None = None
    #: The automatic fit's own one-sigma uncertainty, 90th percentile over
    #: the visible pitch (px).
    uncertainty_p90_px: float | None = None
    overlay: ValidationOverlay = ValidationOverlay()
    warnings: list[str] = []

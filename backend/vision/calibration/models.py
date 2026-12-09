"""Data models for manual pitch calibration.

Coordinate frames
-----------------
- Image: original-video pixels ``(u, v)``, origin at the top-left corner of
  the frame, ``u`` to the right and ``v`` down.
- Pitch: metres on the ground plane ``(x, z)``. ``x`` runs along the length
  from the left goal line (0) to the right goal line (``length``); ``z`` runs
  across the width from the top touchline (0) to the bottom one (``width``).
  These are the world X and Z axes, so pitch ``(x, z)`` is world ``(x, 0, z)``.

Homographies are 3x3 row-major matrices acting on column vectors:
``[x, z, 1]^T ~ H_image_to_pitch @ [u, v, 1]^T``.
"""

from __future__ import annotations

from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

Finite = Annotated[float, Field(allow_inf_nan=False)]
Matrix3 = list[list[float]]
Point2 = tuple[float, float]


class _Model(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")


class PitchDimensions(_Model):
    """Pitch size in metres. Length and width vary between grounds; the
    other markings have fixed sizes in the Laws of the Game."""

    length: Annotated[float, Field(ge=90, le=120)] = 105.0
    width: Annotated[float, Field(ge=45, le=90)] = 68.0
    penalty_area_depth: Annotated[float, Field(gt=0)] = 16.5
    penalty_area_width: Annotated[float, Field(gt=0)] = 40.32
    goal_area_depth: Annotated[float, Field(gt=0)] = 5.5
    goal_area_width: Annotated[float, Field(gt=0)] = 18.32
    goal_width: Annotated[float, Field(gt=0)] = 7.32
    penalty_spot_distance: Annotated[float, Field(gt=0)] = 11.0
    centre_circle_radius: Annotated[float, Field(gt=0)] = 9.15

    @model_validator(mode="after")
    def _markings_fit(self) -> PitchDimensions:
        if not self.goal_width < self.goal_area_width < self.penalty_area_width < self.width:
            raise ValueError("Goal, goal area and penalty area must each fit inside the next.")
        if not self.goal_area_depth < self.penalty_spot_distance < self.penalty_area_depth:
            raise ValueError("The penalty spot must lie between the goal area and penalty area lines.")
        if self.penalty_area_depth - self.penalty_spot_distance >= self.centre_circle_radius:
            raise ValueError("The penalty arc must reach outside the penalty area.")
        if 2 * self.penalty_area_depth + 2 * self.centre_circle_radius >= self.length:
            raise ValueError("The penalty areas and centre circle do not fit along the pitch.")
        return self


class Landmark(_Model):
    """A point that can be identified on the pitch, with its pitch position."""

    id: str
    name: str
    group: str
    x: float
    z: float
    #: IDs of the markings that meet at this point.
    lines: tuple[str, ...]
    #: True when no two markings meet here, so the point can only be judged
    #: by eye and is hard to place exactly. Use only when nothing better is
    #: visible.
    approximate: bool = False


class Marking(_Model):
    """A painted line as a polyline in pitch metres. Arcs are sampled."""

    id: str
    name: str
    points: tuple[Point2, ...]


class PitchLine(_Model):
    """A straight painted line, as the infinite line through two of its
    points on the pitch. A user draws the part of it that is visible; where
    it ends does not matter."""

    id: str
    name: str
    group: str
    #: Two points on the line, pitch metres (its ends on the template).
    a: Point2
    b: Point2
    #: The template marking it belongs to (``markings``).
    marking_id: str


class Correspondence(_Model):
    """One image point matched to a landmark, with the landmark's position."""

    landmark_id: str
    u: Finite
    v: Finite
    x: Finite
    z: Finite


class LineCorrespondence(_Model):
    """A line drawn over a painted line in the image, from ``(u1, v1)`` to
    ``(u2, v2)``, matched to a straight pitch line through ``(x1, z1)`` and
    ``(x2, z2)``. It fixes where the line runs, not where it ends: worth two
    constraints, like a point."""

    line_id: str
    u1: Finite
    v1: Finite
    u2: Finite
    v2: Finite
    x1: Finite
    z1: Finite
    x2: Finite
    z2: Finite
    #: A line of a football field the soccer pitch is painted on
    #: (``gridiron``): its pitch position is at the field's starting offset,
    #: and moves with the offset the fit finds.
    football: bool = False


class PointResidual(_Model):
    landmark_id: str
    #: Distance from the clicked point to the landmark mapped into the image.
    image_error_px: float
    #: Distance from the landmark to the clicked point mapped onto the pitch.
    pitch_error_m: float
    #: False when the robust fit rejected the point as inconsistent.
    inlier: bool
    #: Image error when the homography is fitted without this point. Large
    #: values mean the other points disagree with it. ``None`` when the
    #: remaining points cannot determine a homography.
    leave_one_out_px: float | None


class LineResidual(_Model):
    line_id: str
    #: Distance of the drawn line's ends from the pitch line mapped into the
    #: image: the larger of the two, and their root mean square.
    image_error_px: float
    rms_image_px: float
    #: False when the fit rejected the line as inconsistent.
    inlier: bool
    #: ``image_error_px`` with the homography fitted without this line;
    #: ``None`` when the rest cannot determine a homography.
    leave_one_out_px: float | None


class CalibrationQuality(_Model):
    #: ``unchecked`` means the points fix the homography exactly, so their
    #: errors cannot be measured.
    rating: Literal["good", "fair", "poor", "unchecked"]
    point_count: int
    inlier_count: int
    #: Drawn lines, and those kept; their errors count in the image errors
    #: below (as distances of each drawn line's two ends).
    line_count: int = 0
    line_inlier_count: int = 0
    #: Fits with drawn lines only: how far (px) the fitted pitch could move
    #: inside the frame for clicks and drawn ends about 1 px off (at 1920
    #: wide; scaled with the frame). Large means the evidence leaves the fit
    #: loose even when it agrees with itself. ``None`` when not worked out.
    spread_px: float | None = None
    #: Root-mean-square and maximum errors over the inliers.
    rms_image_px: float
    max_image_px: float
    rms_pitch_m: float
    max_pitch_m: float
    #: Area of the inliers' convex hull as a fraction of the frame area.
    coverage: float
    #: Image error above which a point counts as an outlier.
    outlier_threshold_px: float


class ProjectedMarking(_Model):
    """A pitch marking mapped into the image. A marking is split into
    several polylines where it leaves the visible half-plane."""

    marking_id: str
    polylines: list[list[Point2]]


class ProjectedLandmark(_Model):
    landmark_id: str
    u: float
    v: float


class PitchKnowledge(_Model):
    """What a calibration knows of the pitch's size. A length or width is
    *known* when it was measured from the frame or entered for the video;
    otherwise the calibration assumed it. Positions near ``anchor_end``'s
    goal line (the end the frame shows) are exact even when the length is
    not known; the halfway line and the far end are then only assumed."""

    length_known: bool
    width_known: bool
    #: The end of the pitch the frame looks at: the goal line nearer the
    #: bottom middle of the frame. ``None`` when that point is above the
    #: horizon.
    anchor_end: Literal["left", "right"] | None = None


class PitchSizeFit(_Model):
    """The pitch size a manual fit settled on. Each of the length and width
    is *measured* when the points and lines pin it down (its uncertainty is
    well under the prior's); otherwise it stays at the size given, and is
    not known. A size the user entered is held as given (``*_fixed``)."""

    length_m: float
    width_m: float
    #: Standard deviations of the estimates (m); ``None`` when held fixed.
    length_sd_m: float | None = None
    width_sd_m: float | None = None
    length_measured: bool = False
    width_measured: bool = False
    length_fixed: bool = False
    width_fixed: bool = False


class FootballPlacement(_Model):
    """How far the fit moved the football field from its starting offset
    on the soccer pitch (``gridiron.template.start_offset``), metres along
    and across. Each is *measured* when the evidence pins it down (the soccer
    markings and the football ones together); otherwise it stays at the
    start, which is only assumed."""

    shift_x_m: float
    shift_z_m: float
    x_sd_m: float | None = None
    z_sd_m: float | None = None
    x_measured: bool = False
    z_measured: bool = False


class CalibrationFit(_Model):
    status: Literal["ok", "insufficient_points", "degenerate"]
    method: Literal["exact", "least_squares", "ransac"] | None = None
    homography_image_to_pitch: Matrix3 | None = None
    homography_pitch_to_image: Matrix3 | None = None
    residuals: list[PointResidual] = []
    line_residuals: list[LineResidual] = []
    quality: CalibrationQuality | None = None
    warnings: list[str] = []
    projected_markings: list[ProjectedMarking] = []
    #: Every landmark whose mapped position falls inside the frame.
    projected_landmarks: list[ProjectedLandmark] = []
    #: The pitch size the fit used: as given, or with the length or width
    #: measured from the points and lines (``size`` says which). ``None``
    #: for a fit that held the size given.
    dimensions: PitchDimensions | None = None
    size: PitchSizeFit | None = None
    #: With football lines: where the football field ended up.
    football: FootballPlacement | None = None

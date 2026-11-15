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


class Correspondence(_Model):
    """One image point matched to a landmark, with the landmark's position."""

    landmark_id: str
    u: Finite
    v: Finite
    x: Finite
    z: Finite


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


class CalibrationQuality(_Model):
    #: ``unchecked`` means the points fix the homography exactly, so their
    #: errors cannot be measured.
    rating: Literal["good", "fair", "poor", "unchecked"]
    point_count: int
    inlier_count: int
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


class CalibrationFit(_Model):
    status: Literal["ok", "insufficient_points", "degenerate"]
    method: Literal["exact", "least_squares", "ransac"] | None = None
    homography_image_to_pitch: Matrix3 | None = None
    homography_pitch_to_image: Matrix3 | None = None
    residuals: list[PointResidual] = []
    quality: CalibrationQuality | None = None
    warnings: list[str] = []
    projected_markings: list[ProjectedMarking] = []
    #: Every landmark whose mapped position falls inside the frame.
    projected_landmarks: list[ProjectedLandmark] = []

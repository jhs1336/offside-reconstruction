"""Solve ``H_image_to_pitch`` from manual correspondences and report its quality."""

from __future__ import annotations

from collections.abc import Sequence
from typing import TYPE_CHECKING

import cv2
import numpy as np

from . import homography as hg
from .models import (
    CalibrationFit,
    CalibrationQuality,
    Correspondence,
    LineCorrespondence,
    PitchDimensions,
    PointResidual,
    ProjectedLandmark,
    ProjectedMarking,
)
from .pitch_model import DEFAULT_PITCH, landmarks, markings

if TYPE_CHECKING:
    from .line_solver import SizeFit

MIN_POINTS = 4
#: From this many points, RANSAC can reject a bad point and still keep a
#: checkable fit (five inliers).
ROBUST_MIN_POINTS = 6
#: Points closer than this to a common line count as collinear.
PITCH_COLLINEAR_TOL_M = 0.5
IMAGE_COLLINEAR_TOL_PX = 2.0
#: Rating thresholds on the inliers' image errors, in pixels.
GOOD_RMS_PX, GOOD_MAX_PX = 2.5, 6.0
FAIR_RMS_PX, FAIR_MAX_PX = 6.0, 15.0
LOW_COVERAGE = 0.1
#: Spacing of samples along markings when projecting them, metres.
SAMPLE_STEP_M = 1.0


def outlier_threshold_px(width: int, height: int) -> float:
    """RANSAC threshold: about 6 px on a 1280x720 frame, scaled with size."""
    return max(3.0, 0.004 * float(np.hypot(width, height)))


def _rms(values: np.ndarray) -> float:
    return float(np.sqrt(np.mean(values**2))) if len(values) else 0.0


def _leave_one_out(pitch: np.ndarray, image: np.ndarray, use: np.ndarray, i: int) -> float | None:
    keep = use.copy()
    keep[i] = False
    if keep.sum() < MIN_POINTS or not hg.has_general_position(pitch[keep], PITCH_COLLINEAR_TOL_M):
        return None
    h, _ = hg.fit_pitch_to_image(pitch[keep], image[keep], robust=False, threshold_px=0)
    if h is None or hg.depths(h, pitch[i:i + 1])[0] * np.mean(hg.depths(h, pitch[keep])) <= 0:
        return None
    return float(np.hypot(*(hg.apply(h, pitch[i:i + 1])[0] - image[i])))


def _sample(points: Sequence[tuple[float, float]]) -> np.ndarray:
    out = [np.asarray(points[0], dtype=float)]
    for a, b in zip(points, points[1:]):
        a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
        steps = max(1, int(np.ceil(np.hypot(*(b - a)) / SAMPLE_STEP_M)))
        out += [a + (b - a) * t for t in np.linspace(0, 1, steps + 1)[1:]]
    return np.array(out)


def _project_marking(h: np.ndarray, points, width: int, height: int) -> list[list[tuple[float, float]]]:
    samples = _sample(points)
    mapped, w = hg.apply(h, samples), hg.depths(h, samples)
    # Keep points in front of the camera and within a margin of the frame,
    # so lines near the horizon do not stretch to huge coordinates.
    margin = 2.0 * max(width, height)
    ok = (w > 1e-6) & np.all(np.isfinite(mapped), axis=1)
    ok &= (mapped[:, 0] > -margin) & (mapped[:, 0] < width + margin)
    ok &= (mapped[:, 1] > -margin) & (mapped[:, 1] < height + margin)
    lines, run = [], []
    for good, (u, v) in zip(ok, mapped):
        if good:
            run.append((round(float(u), 2), round(float(v), 2)))
        elif run:
            lines.append(run)
            run = []
    if run:
        lines.append(run)
    return [line for line in lines if len(line) >= 2]


def _rating(n_inliers: int, rms: float, worst: float) -> str:
    if n_inliers <= MIN_POINTS:
        return "unchecked"
    if rms <= GOOD_RMS_PX and worst <= GOOD_MAX_PX:
        return "good"
    if rms <= FAIR_RMS_PX and worst <= FAIR_MAX_PX:
        return "fair"
    return "poor"


def _matrix(h: np.ndarray) -> list[list[float]]:
    return [[float(value) for value in row] for row in h]


def _degenerate(message: str) -> CalibrationFit:
    return CalibrationFit(status="degenerate", warnings=[message])


def _fit(
    pitch: np.ndarray, image: np.ndarray, threshold: float, warnings: list[str]
) -> tuple[np.ndarray, np.ndarray, bool] | CalibrationFit:
    """Fit and orient ``H_pitch_to_image``, or explain why it cannot be done."""
    if not hg.has_general_position(pitch, PITCH_COLLINEAR_TOL_M):
        return _degenerate(
            "The landmarks lie on one line on the pitch. Add points off that line, "
            "such as a penalty area corner and a point on the goal line."
        )
    if not hg.has_general_position(image, IMAGE_COLLINEAR_TOL_PX):
        return _degenerate("The clicked points lie on one line in the image. Check the clicks.")
    robust = len(pitch) >= ROBUST_MIN_POINTS
    h, inliers = hg.fit_pitch_to_image(pitch, image, robust=robust, threshold_px=threshold)
    if robust and (
        h is None
        or inliers.sum() < MIN_POINTS
        or not hg.has_general_position(pitch[inliers], PITCH_COLLINEAR_TOL_M)
    ):
        # Too few points agree for RANSAC. Fit all of them so the residuals
        # show where the disagreement is.
        warnings.append("The points disagree too much for outlier rejection; all points are used.")
        robust = False
        h, inliers = hg.fit_pitch_to_image(pitch, image, robust=False, threshold_px=threshold)
    if h is not None:
        h = hg.orient(h, pitch[inliers])
    if h is None:
        return _degenerate("No homography fits these points. Check that each click matches its landmark.")
    if np.any(hg.depths(h, pitch[inliers]) <= 0):
        return _degenerate(
            "The fit puts some points behind the camera, so at least one landmark is "
            "assigned to the wrong place. Check left/right and top/bottom."
        )
    if hg.is_mirrored(h):
        warnings.append(
            "The fit is mirrored, which no real camera produces. Left/right or top/bottom "
            "landmarks are probably swapped."
        )
    return h, inliers, robust


def project_template(h: np.ndarray, dimensions: PitchDimensions, width: int, height: int
                     ) -> tuple[list[ProjectedMarking], list[ProjectedLandmark]]:
    """The template's markings drawn through ``h``, and every landmark that
    lands inside the frame."""
    projected = [
        ProjectedMarking(marking_id=m.id, polylines=lines)
        for m in markings(dimensions)
        if (lines := _project_marking(h, m.points, width, height))
    ]
    all_landmarks = landmarks(dimensions)
    lm_pitch = np.array([(lm.x, lm.z) for lm in all_landmarks])
    lm_image, lm_depth = hg.apply(h, lm_pitch), hg.depths(h, lm_pitch)
    visible = [
        ProjectedLandmark(landmark_id=lm.id, u=float(u), v=float(v))
        for lm, (u, v), w in zip(all_landmarks, lm_image, lm_depth)
        if w > 0 and 0 <= u <= width and 0 <= v <= height
    ]
    return projected, visible


def solve(
    correspondences: Sequence[Correspondence],
    width: int,
    height: int,
    dimensions: PitchDimensions = DEFAULT_PITCH,
    lines: Sequence[LineCorrespondence] = (),
    size: SizeFit | None = None,
) -> CalibrationFit:
    """Fit ``H_image_to_pitch`` to the correspondences of one frame.

    Four points give an exact fit with no error check. Five give a
    least-squares fit. Six or more use RANSAC, so a bad click is reported
    as an outlier instead of bending the fit.

    With drawn ``lines``, or a ``size`` that lets the pitch's length or
    width be measured, the points and lines are fitted together instead
    (``line_solver``): each line counts like a point, and a size the
    evidence pins down is measured.
    """
    ids = [c.landmark_id for c in correspondences]
    if len(set(ids)) != len(ids):
        raise ValueError("Each landmark can be used only once.")
    if lines or (size is not None and size.free):
        from .line_solver import FIXED_SIZE, solve_with_lines

        return solve_with_lines(correspondences, lines, width, height, dimensions, size or FIXED_SIZE)
    n = len(correspondences)
    if n < MIN_POINTS:
        return CalibrationFit(
            status="insufficient_points",
            warnings=[f"Mark at least {MIN_POINTS} points ({n} so far)."],
        )

    pitch = np.array([(c.x, c.z) for c in correspondences], dtype=np.float64)
    image = np.array([(c.u, c.v) for c in correspondences], dtype=np.float64)
    warnings: list[str] = []
    threshold = outlier_threshold_px(width, height)
    fitted = _fit(pitch, image, threshold, warnings)
    if isinstance(fitted, CalibrationFit):
        return fitted
    h, inliers, robust = fitted

    h_inv = np.linalg.inv(h)
    image_err = np.hypot(*(hg.apply(h, pitch) - image).T)
    pitch_err = np.hypot(*(hg.apply(h_inv, image) - pitch).T)
    residuals = [
        PointResidual(
            landmark_id=ids[i],
            image_error_px=float(image_err[i]),
            pitch_error_m=float(pitch_err[i]),
            inlier=bool(inliers[i]),
            leave_one_out_px=_leave_one_out(pitch, image, inliers, i),
        )
        for i in range(n)
    ]

    n_in = int(inliers.sum())
    hull = cv2.convexHull(image[inliers].astype(np.float32))
    coverage = float(cv2.contourArea(hull)) / float(width * height)
    rms_px, max_px = _rms(image_err[inliers]), float(np.max(image_err[inliers]))
    quality = CalibrationQuality(
        rating=_rating(n_in, rms_px, max_px),
        point_count=n,
        inlier_count=n_in,
        rms_image_px=rms_px,
        max_image_px=max_px,
        rms_pitch_m=_rms(pitch_err[inliers]),
        max_pitch_m=float(np.max(pitch_err[inliers])),
        coverage=coverage,
        outlier_threshold_px=threshold,
    )
    if n_in < n:
        rejected = ", ".join(ids[i] for i in range(n) if not inliers[i])
        warnings.append(f"Rejected as inconsistent with the other points: {rejected}.")
    if quality.rating == "unchecked":
        warnings.append(
            "Four points fit any homography exactly, so errors cannot be measured. "
            "Add more points to check the calibration."
        )
    elif not robust and n < ROBUST_MIN_POINTS:
        warnings.append(f"Add points up to {ROBUST_MIN_POINTS} or more to enable outlier rejection.")
    if coverage < LOW_COVERAGE:
        warnings.append(
            f"The points cover {coverage:.0%} of the frame. Spread them out; the mapping "
            "is least reliable far from the marked points."
        )

    projected, visible = project_template(h, dimensions, width, height)
    return CalibrationFit(
        status="ok",
        method="ransac" if robust else ("exact" if n == MIN_POINTS else "least_squares"),
        homography_image_to_pitch=_matrix(h_inv),
        homography_pitch_to_image=_matrix(h),
        residuals=residuals,
        quality=quality,
        warnings=warnings,
        projected_markings=projected,
        projected_landmarks=visible,
    )

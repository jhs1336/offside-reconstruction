"""Recover the camera from a calibrated frame: the six steps in order.

1. **Ground homography.** From the hybrid automatic calibration (homography,
   lens and pitch size, with the evidence it was fitted to) or from a
   manual calibration (homography from the clicked landmarks).
2. **Initial intrinsics** (``intrinsics``): every focal-length estimate the
   frame offers, and a broadcast prior.
3. **Pose** (``pose``): the homography decomposed with each estimate, then
   refined to the camera nearest the homography over the visible pitch. The
   nearest of these starts step 4.
4. and 5. **Refinement** (``refine``): the camera's own parameters fitted to
   the ground evidence, the goal posts and crossbars, the user's clicks
   and the priors, minimising reprojection error. With a position prior
   from other frames of the same camera, the frame is first fitted without
   it, and the prior is used only if the two agree.
6. **Uncertainty and quality** (``quality``).

:func:`camera_for_hybrid` and :func:`camera_for_points` return a
:class:`~.models.CameraModel`.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import replace

import numpy as np

from ..hybrid_calibration.fit import FitResult
from ..hybrid_calibration.lens import undistort
from ..models import PitchDimensions, ProjectedMarking
from ..semantic_markings.models import SemanticDetection
from .camera import Camera
from .goal_frame import goal_segments
from .intrinsics import FocalCandidate, FocalPrior, focal_candidates, fov_for_focal
from .models import (
    ASSUMPTIONS,
    CameraClick,
    CameraIntrinsics,
    CameraModel,
    CameraPose,
    CameraQuality,
    CameraUncertainty,
    LensDistortion,
)
from .pose import decompose, nearest_camera
from .quality import QualityRules, assess
from .refine import CameraFit, CameraPrior, CameraSettings, Click, GroundSamples, LineClick, fit_camera

#: Settings for cameras behind automatic calibrations: line-pixel evidence,
#: whose formal covariance is inflated (``CameraSettings.uncertainty_inflation``).
AUTOMATIC_SETTINGS = CameraSettings(uncertainty_inflation=8.0)
#: A position prior is used when the frame's own fit puts the camera within
#: this many combined sigmas of it.
PRIOR_AGREEMENT_SIGMAS = 3.0
GIVEN_FOCAL_SIGMA_LOG = 0.02


def _failed(width: int, height: int, reason: str) -> CameraModel:
    return CameraModel(status="failed", image_width=width, image_height=height, warnings=[reason])


def _posts(detection: SemanticDetection | None, k: float, width: int, height: int) -> list[np.ndarray]:
    """The network's goal posts as undistorted end-point pairs."""
    if detection is None:
        return []
    out = []
    for line in detection.lines:
        if line.kind == "goal_frame" and "_post_" in line.class_id and len(line.points) >= 2:
            out.append(undistort(np.array([line.points[0], line.points[-1]]), k, width, height))
    return out


def _ground_grid(h: np.ndarray, k: float, width: int, height: int, dims: PitchDimensions) -> np.ndarray:
    """Pitch points seen through a homography (with lens), for when no
    camera exists yet: a pixel grid mapped onto the pitch, kept on it or
    near it."""
    step = max(width, height) / 40
    us, vs = np.meshgrid(np.arange(step / 2, width, step), np.arange(step / 2, height, step))
    grid = undistort(np.column_stack([us.ravel(), vs.ravel()]), k, width, height)
    try:
        q = np.column_stack([grid, np.ones(len(grid))]) @ np.linalg.inv(h).T
    except np.linalg.LinAlgError:
        return np.zeros((0, 2))
    with np.errstate(divide="ignore", invalid="ignore"):
        pitch = q[:, :2] / q[:, 2:3]
        depth = np.column_stack([pitch, np.ones(len(pitch))]) @ h[2]
    keep = (depth > 0) & np.all(np.isfinite(pitch), axis=1)
    keep &= (pitch[:, 0] >= -3) & (pitch[:, 0] <= dims.length + 3)
    keep &= (pitch[:, 1] >= -3) & (pitch[:, 1] <= dims.width + 3)
    return pitch[keep]


def initial_camera(h: np.ndarray, k: float, width: int, height: int, dims: PitchDimensions,
                   candidates: Sequence[FocalCandidate], prior: FocalPrior, fixed_focal: bool = False
                   ) -> tuple[Camera, FocalCandidate] | None:
    """Steps 2 and 3: decompose ``h`` with each focal estimate, refine each
    to the camera nearest ``h``, and keep the nearest."""
    seen = _ground_grid(h, k, width, height, dims)
    best = None
    for cand in candidates:
        cam = decompose(h, cand.focal_px, width, height, k)
        if cam is None:
            continue
        cam = nearest_camera(cam, h, seen, prior, fit_focal=not fixed_focal)
        world = np.column_stack([seen[:, 0], np.zeros(len(seen)), seen[:, 1]])
        mine, front = cam.project_undistorted(world)
        hom = np.column_stack([seen, np.ones(len(seen))]) @ h.T
        theirs = hom[:, :2] / hom[:, 2:3]
        err = np.hypot(*(mine - theirs).T)
        cost = float(np.mean(np.where(front, err, 1e3))) if len(err) else 0.0
        if cam.centre[1] > 0 and (best is None or cost < best[0]):
            best = (cost, cam, cand)
    return None if best is None else (best[1], best[2])


def projected_goal_frames(cam: Camera, dims: PitchDimensions, samples: int = 24) -> list[ProjectedMarking]:
    """Posts and crossbars drawn through the camera, where they are in view."""
    out = []
    margin = 0.25 * max(cam.width, cam.height)
    for class_id, seg in goal_segments(dims).items():
        image, front = cam.project(seg.samples(samples))
        ok = front & np.all(np.isfinite(image), axis=1)
        ok &= (image[:, 0] > -margin) & (image[:, 0] < cam.width + margin)
        ok &= (image[:, 1] > -margin) & (image[:, 1] < cam.height + margin)
        if ok.sum() < 2 or not np.any((image[ok, 0] >= 0) & (image[ok, 0] <= cam.width)
                                      & (image[ok, 1] >= 0) & (image[ok, 1] <= cam.height)):
            continue
        line = [(round(float(u), 2), round(float(v), 2)) for u, v in image[ok]]
        out.append(ProjectedMarking(marking_id=class_id, polylines=[line]))
    return out


def prior_from_positions(positions: Sequence[Sequence[float]], sources: Sequence[str] = (),
                         floor_m: float = 2.0) -> CameraPrior | None:
    """A position prior from other frames' cameras (world metres): their
    median, with a spread no smaller than ``floor_m``. ``None`` for none."""
    if not len(positions):
        return None
    p = np.asarray(positions, dtype=np.float64).reshape(-1, 3)
    centre = np.median(p, axis=0)
    spread = float(1.4826 * np.max(np.median(np.abs(p - centre), axis=0))) if len(p) > 1 else 0.0
    sigma = max(floor_m, spread) if len(p) > 1 else 1.5 * floor_m
    return CameraPrior(tuple(float(v) for v in centre), sigma, tuple(sources))


def _consistent(own: CameraFit, prior: CameraPrior) -> bool:
    sd = np.sqrt(np.maximum(np.diag(own.covariance)[4:7], 0))
    combined = np.sqrt(sd**2 + prior.sigma_m**2)
    return bool(np.all(np.abs(own.camera.centre - np.asarray(prior.position_m)) <= PRIOR_AGREEMENT_SIGMAS * combined))


def describe(fit: CameraFit, start: FocalCandidate, candidates: Sequence[FocalCandidate], homography: np.ndarray | None,
             homography_k: float, mask: np.ndarray | None, rules: QualityRules, evidence: list[str],
             given: bool, warnings: list[str], prior_sigma: float, ground_rating: str | None = None) -> CameraModel:
    cam = fit.camera
    a = assess(fit, homography, homography_k, mask, rules, prior_sigma, ground_rating)
    w, h = cam.width, cam.height
    k_mat = cam.intrinsic_matrix
    if given:
        focal_source = "given"
    else:
        focal_source = "measured" if a.focal_measured else "prior"
    assumptions = list(ASSUMPTIONS)
    if focal_source == "prior":
        fov = fov_for_focal(cam.focal_px, w)
        assumptions.append(f"The focal length is a typical broadcast value (about {fov:.0f}° across): this view "
                           "has too little perspective to measure it.")
    fitted = fit.click_fitted or [None] * len(fit.clicks)
    clicks = [CameraClick(landmark_id=c.landmark_id, u=c.u, v=c.v,
                          fitted_u=None if q is None else q[0], fitted_v=None if q is None else q[1],
                          image_error_px=e if np.isfinite(e) else None)
              for c, e, q in zip(fit.clicks, fit.click_errors_px, fitted)]

    def r(value: float | None, digits: int = 3) -> float | None:
        return None if value is None or not np.isfinite(value) else round(float(value), digits)

    return CameraModel(
        status="ok", image_width=w, image_height=h,
        intrinsics=CameraIntrinsics(focal_px=float(cam.focal_px), principal_point=cam.principal_point,
                                    matrix=k_mat.tolist(), fov_deg=tuple(round(v, 3) for v in cam.fov_deg)),
        lens=LensDistortion(k=float(cam.lens_k), centre=(w / 2, h / 2), radius_px=float(np.hypot(w, h) / 2)),
        pose=CameraPose(rotation_world_to_camera=cam.rotation.tolist(),
                        translation=tuple(float(v) for v in cam.translation),
                        position_m=tuple(float(v) for v in cam.centre),
                        pan_deg=cam.pan_deg, tilt_deg=cam.tilt_deg, roll_deg=cam.roll_deg),
        projection_matrix=cam.projection_matrix.tolist(),
        uncertainty=CameraUncertainty(
            focal_relative=a.sigma_log_focal, fov_deg=a.sigma_fov_deg, position_m=a.sigma_position_m,
            pan_deg=a.sigma_pan_deg, tilt_deg=a.sigma_tilt_deg, roll_deg=a.sigma_roll_deg,
            ground_px=r(a.ground_uncertainty_p90_px), height_px=r(a.height_uncertainty_p90_px),
            parameters=list(fit.names), covariance=fit.covariance.tolist()),
        quality=CameraQuality(rating=a.rating, ground_rms_px=r(fit.ground_rms_px), goal_rms_px=r(fit.goal_rms_px),
                              goal_structures=fit.goal_classes,
                              homography_agreement_px=r(a.homography_agreement_p90_px), clicks=clicks),
        focal_source=focal_source, focal_start=start.source,
        focal_candidates={c.source: round(c.focal_px, 2) for c in candidates},
        position_source="other_frames" if a.position_from_prior else "frame",
        evidence=evidence, assumptions=assumptions, warnings=warnings + a.reasons,
        projected_goal_frames=projected_goal_frames(cam, fit.dimensions),
    )


def _solve(h: np.ndarray, k: float, width: int, height: int, base: PitchDimensions, *, result: FitResult | None,
           detection: SemanticDetection | None, evidence, mask: np.ndarray | None, clicks: Sequence[Click],
           prior: CameraPrior | None, given_focal_px: float | None, settings: CameraSettings, rules: QualityRules,
           lens: bool, size: bool, click_sigma_px: float | None, robust_clicks: bool, dims: PitchDimensions,
           homography_for_agreement: np.ndarray | None, ground_rating: str | None,
           samples: GroundSamples | None = None, line_clicks: Sequence[LineClick] = ()
           ) -> tuple[CameraModel, CameraFit | None]:
    focal_prior = settings.focal_prior
    if given_focal_px is not None:
        focal_prior = FocalPrior(fov_deg=fov_for_focal(given_focal_px, width), sigma_log=GIVEN_FOCAL_SIGMA_LOG)
    s = replace(settings, focal_prior=focal_prior)
    candidates = focal_candidates(h, width, height, settings.focal_prior, given_focal_px,
                                  _posts(detection, k, width, height))
    start = initial_camera(h, k, width, height, dims, candidates, focal_prior)
    if start is None:
        return _failed(width, height, "No camera above the pitch produces this calibration."), None
    cam0, cand = start
    evidence_used = ["ground markings"] if result is not None else []
    warnings: list[str] = []

    def run(p: CameraPrior | None) -> CameraFit:
        return fit_camera(cam0, result, base, detection, evidence, list(clicks), p, s, lens=lens, size=size,
                          click_sigma_px=click_sigma_px, robust_clicks=robust_clicks, samples=samples,
                          line_clicks=list(line_clicks))

    fit = run(None)
    if prior is not None:
        if _consistent(fit, prior):
            fit = run(prior)
            evidence_used.append("camera position from other frames")
        else:
            warnings.append("Other frames of this video put the camera elsewhere, so they were not used: this "
                            "may be a different camera.")
    if fit.goal_classes:
        evidence_used.append("goal frame")
    if fit.clicks or line_clicks:
        evidence_used.append("clicks")
    if samples is not None:
        evidence_used.append("fitted pitch")
    if fit.camera.centre[1] <= 0:
        return _failed(width, height, "The fitted camera is not above the pitch."), fit
    model = describe(fit, cand, candidates, homography_for_agreement, k, mask, rules, evidence_used,
                     given_focal_px is not None, warnings, focal_prior.sigma_log, ground_rating)
    return model, fit


def camera_for_hybrid(result: FitResult, base: PitchDimensions, detection: SemanticDetection, evidence,
                      mask: np.ndarray | None = None, clicks: Sequence[Click] = (), prior: CameraPrior | None = None,
                      given_focal_px: float | None = None, settings: CameraSettings = AUTOMATIC_SETTINGS,
                      rules: QualityRules = QualityRules(), ground_rating: str | None = None,
                      line_clicks: Sequence[LineClick] = (), samples: GroundSamples | None = None
                      ) -> tuple[CameraModel, CameraFit | None]:
    """The camera behind a hybrid automatic calibration. ``base`` is the
    pitch size the hybrid was given (its priors' centre), used when
    ``settings.fit_pitch_size``; otherwise the camera keeps the hybrid's
    fitted size. ``clicks`` are the user's corrections, on the ground or the
    goal frame, and ``line_clicks`` the straight lines they drew over;
    ``ground_rating`` is the hybrid's confidence. ``samples`` hold the camera
    to a mapping that knows more than this frame does."""
    size = settings.fit_pitch_size
    return _solve(result.homography, result.k, result.width, result.height, base if size else result.dimensions,
                  result=result,
                  detection=detection, evidence=evidence, mask=mask, clicks=clicks, prior=prior,
                  given_focal_px=given_focal_px, settings=settings, rules=rules, lens=True, size=size,
                  click_sigma_px=None, robust_clicks=False, dims=result.dimensions,
                  homography_for_agreement=result.homography, ground_rating=ground_rating,
                  line_clicks=line_clicks, samples=samples)


#: Manual clicks are placed by eye: about this precise (px at 960 wide).
MANUAL_CLICK_SIGMA_PX = 1.5
#: A manual camera also follows its homography over the visible pitch
#: (``ground_samples``): the samples, all together, weigh as much as this
#: many clicks, so they neither drown the clicks (the goal frame's are the
#: only height evidence) nor leave the camera free where nobody clicked.
#: A manual homography has no lens, so on footage with visible distortion
#: following it pulls the camera a few pixels off goal-frame clicks near
#: the edges (about 5 px at 960 wide in the tests, against 0.2 without the
#: samples); 4 keeps that small while still holding the camera to the
#: fitted pitch (on the hp Veo frame: 1.5 px from it, 1.1 px from the
#: camera track, against 22 px without).
SAMPLES_AS_CLICKS = 4.0
#: The samples: a grid over the frame, kept where it lands on the pitch
#: (within this margin, m) in front of the camera.
SAMPLE_GRID = (13, 9)
SAMPLE_MARGIN_M = 3.0


def ground_samples(homography: np.ndarray, width: int, height: int, dims: PitchDimensions,
                   sigma_px: float = MANUAL_CLICK_SIGMA_PX, settings: CameraSettings = CameraSettings()
                   ) -> GroundSamples | None:
    """Points of the visible pitch and where ``homography`` (pitch to image,
    no lens) puts them, weighted as ``SAMPLES_AS_CLICKS`` clicks in all;
    ``None`` when too little of the pitch is in view."""
    h = np.asarray(homography, dtype=np.float64)
    us, vs = np.meshgrid(np.linspace(0.02, 0.98, SAMPLE_GRID[0]) * width,
                         np.linspace(0.02, 0.98, SAMPLE_GRID[1]) * height)
    image = np.column_stack([us.ravel(), vs.ravel()])
    p = np.column_stack([image, np.ones(len(image))]) @ np.linalg.inv(h).T
    with np.errstate(divide="ignore", invalid="ignore"):
        pitch = p[:, :2] / p[:, 2:3]
        depth = (np.column_stack([pitch, np.ones(len(pitch))]) @ h.T)[:, 2]
    m = SAMPLE_MARGIN_M
    keep = (np.isfinite(pitch).all(axis=1) & (depth > 0) & (pitch[:, 0] > -m) & (pitch[:, 0] < dims.length + m)
            & (pitch[:, 1] > -m) & (pitch[:, 1] < dims.width + m))
    if keep.sum() < 6:
        return None
    pitch, image = pitch[keep], image[keep]
    sigma = settings.px(sigma_px, width) * float(np.sqrt(len(pitch) / SAMPLES_AS_CLICKS))
    world = np.column_stack([pitch[:, 0], np.zeros(len(pitch)), pitch[:, 1]])
    return GroundSamples(world, image, sigma)


def camera_for_points(homography: np.ndarray, width: int, height: int, dims: PitchDimensions,
                      clicks: Sequence[Click], prior: CameraPrior | None = None, given_focal_px: float | None = None,
                      settings: CameraSettings = CameraSettings(), rules: QualityRules = QualityRules(),
                      ground_rating: str | None = None) -> tuple[CameraModel, CameraFit | None]:
    """The camera behind a manual calibration: its homography (no lens),
    sampled over the visible pitch (``ground_samples``) so the camera agrees
    with the fitted pitch everywhere, and the clicked landmarks, which may
    include goal-frame points above the ground. ``ground_rating`` is the
    manual fit's quality rating."""
    h = np.asarray(homography, dtype=np.float64)
    return _solve(h, 0.0, width, height, dims, result=None,
                  detection=None, evidence=None, mask=None, clicks=clicks, prior=prior,
                  given_focal_px=given_focal_px, settings=settings, rules=rules, lens=False, size=False,
                  click_sigma_px=MANUAL_CLICK_SIGMA_PX, robust_clicks=True, dims=dims,
                  homography_for_agreement=h, ground_rating=ground_rating,
                  samples=ground_samples(h, width, height, dims, settings=settings))

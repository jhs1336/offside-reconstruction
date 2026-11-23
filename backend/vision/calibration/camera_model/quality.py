"""Uncertainty and quality of a fitted camera: step 6.

The fit's covariance (``refine.CameraFit``) is turned into figures that say
what the camera can be trusted for:

- **Parameters:** one-sigma uncertainty of the focal length (and field of
  view), the camera position and its pan, tilt and roll.
- **What the frame measured.** A parameter whose uncertainty is close to
  its prior's was decided by the prior, not the frame. For the focal length
  this is common: a long lens has little perspective, and the ground then
  leaves the focal length and the camera's distance trading off. The fit
  reports this as ``focal_measured = False``.
- **What matters downstream.** Where things land in the image: one-sigma
  pixel uncertainty of the visible pitch (as the hybrid reports it) and of
  a 1.8 m vertical standing anywhere on it (a player, roughly), with the
  pitch size held at its estimate. A camera whose focal length is uncertain
  can still place a player's head precisely relative to their feet, since
  the same trade-off that hides the focal length keeps the image of a short
  vertical nearly fixed.
- **Agreement with the homography.** How far the camera's view of the
  ground is from the free homography, over the visible pitch. It is
  reported, not rated: most of the difference lies far from the markings,
  where both extrapolate, and on the SoccerNet validation frames it did not
  predict how well the goal frames were placed.

The rating (:class:`QualityRules`) combines the ground calibration's own
rating (a camera cannot be better than the ground it rests on), the
uncertainty of a vertical, how well the goal frames line up, and whether
the focal length was measured. Pixel values are at 960 px wide and scale
with the frame width.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

from ..hybrid_calibration.evidence import REFERENCE_WIDTH
from ..hybrid_calibration.fit import covariance
from ..hybrid_calibration.lens import distort
from ..models import PitchDimensions
from .camera import Camera
from .refine import CameraFit

PERSON_HEIGHT_M = 1.8
#: Grid step for sampling the visible pitch (px at 960 wide), and how far
#: outside the pitch a sample may be (m).
GRID_PX = 24.0
PITCH_MARGIN_M = 3.0

Rating = str  # "good" | "usable" | "poor"


@dataclass(frozen=True)
class QualityRules:
    """Thresholds for the camera's rating, at 960 px wide, chosen on the
    SoccerNet validation frames (see the experiment write-up): there, goal
    frames were within 5 px of their annotation for 96% of ``good``, 90% of
    ``usable`` and 42% of ``poor`` cameras."""

    good_height_px: float = 2.0
    usable_height_px: float = 5.0
    good_goal_rms_px: float = 3.0
    usable_goal_rms_px: float = 6.0
    #: Posterior over prior sigma below this: the frame measured the value.
    measured_ratio: float = 0.5


@dataclass(frozen=True)
class CameraAssessment:
    sigma_log_focal: float
    sigma_fov_deg: float
    sigma_position_m: tuple[float, float, float]
    sigma_pan_deg: float
    sigma_tilt_deg: float
    sigma_roll_deg: float
    focal_measured: bool
    #: True when the position prior from other frames decided the position.
    position_from_prior: bool
    ground_uncertainty_p90_px: float | None
    height_uncertainty_p90_px: float | None
    homography_agreement_p90_px: float | None
    homography_agreement_max_px: float | None
    rating: Rating
    reasons: list[str] = field(default_factory=list)


def visible_ground(camera: Camera, dims: PitchDimensions, mask: np.ndarray | None = None) -> np.ndarray:
    """Pitch points ``(n, 2)`` seen by the camera: a pixel grid (inside the
    playing-field ``mask`` if given, any size) cast onto the ground, kept on
    the pitch or within a margin of it."""
    w, h = camera.width, camera.height
    step = GRID_PX * w / REFERENCE_WIDTH
    us, vs = np.meshgrid(np.arange(step / 2, w, step), np.arange(step / 2, h, step))
    grid = np.column_stack([us.ravel(), vs.ravel()])
    if mask is not None:
        fy = np.clip((grid[:, 1] * mask.shape[0] / h).astype(int), 0, mask.shape[0] - 1)
        fx = np.clip((grid[:, 0] * mask.shape[1] / w).astype(int), 0, mask.shape[1] - 1)
        grid = grid[mask[fy, fx]]
    world = camera.to_plane(grid)
    m = PITCH_MARGIN_M
    keep = np.all(np.isfinite(world), axis=1)
    keep &= (world[:, 0] >= -m) & (world[:, 0] <= dims.length + m)
    keep &= (world[:, 2] >= -m) & (world[:, 2] <= dims.width + m)
    return world[keep][:, [0, 2]]


def _jacobian(fun, x: np.ndarray, count: int, step: float = 1e-6) -> np.ndarray:
    base = fun(x)
    jac = np.empty(base.shape + (count,))
    for i in range(count):
        xi = x.copy()
        xi[i] += step
        jac[..., i] = (fun(xi) - base) / step
    return jac


def _image_sigma(jac: np.ndarray, cov: np.ndarray) -> np.ndarray:
    """Largest one-sigma axis (px) of each point's image covariance."""
    c = np.einsum("nik,kl,njl->nij", jac, cov, jac)
    return np.sqrt(np.maximum(np.linalg.eigvalsh(c)[:, -1], 0))


def _angles(cam: Camera) -> np.ndarray:
    return np.array([cam.pan_deg, cam.tilt_deg, cam.roll_deg])


def assess(fit: CameraFit, homography: np.ndarray | None = None, homography_k: float = 0.0,
           mask: np.ndarray | None = None, rules: QualityRules = QualityRules(),
           focal_prior_sigma: float | None = None, ground_rating: str | None = None) -> CameraAssessment:
    """Uncertainty, what was measured, and the rating (see the module docs).
    ``homography`` (pitch to undistorted image, with ``homography_k``) is the
    free ground fit to compare with. ``ground_rating`` is the ground
    calibration's own: ``high``/``medium``/``low`` for automatic ones,
    ``good``/``fair``/``poor`` for manual ones, ``None`` if unknown."""
    cam, x, cov = fit.camera, fit.x, fit.covariance
    w = cam.width
    scale = w / REFERENCE_WIDTH
    sig_log_f = float(math.sqrt(max(cov[0, 0], 0)))
    half = w / 2 / cam.focal_px
    sig_fov = math.degrees(2 * half / (1 + half * half)) * sig_log_f
    sig_c = tuple(float(math.sqrt(max(cov[i, i], 0))) for i in (4, 5, 6))
    ja = _jacobian(lambda xx: _angles(fit.camera_at(xx)), x, 4)[:, 1:4]
    angle_cov = ja @ cov[1:4, 1:4] @ ja.T
    sig_angles = np.sqrt(np.maximum(np.diag(angle_cov), 0))
    # Pan near +-180 wraps; the finite difference is taken on the unwrapped side.
    prior_sigma = fit.settings.focal_prior.sigma_log if focal_prior_sigma is None else focal_prior_sigma
    focal_measured = sig_log_f < rules.measured_ratio * prior_sigma
    position_from_prior = False
    if fit.prior is not None:
        position_from_prior = bool(np.mean(sig_c) > rules.measured_ratio * fit.prior.sigma_m)

    seen = visible_ground(cam, fit.dimensions, mask)
    ground_p90 = height_p90 = agree_p90 = agree_max = None
    if len(seen):
        base = np.column_stack([seen[:, 0], np.zeros(len(seen)), seen[:, 1]])
        top = base + np.array([0.0, PERSON_HEIGHT_M, 0.0])
        m = 7 + fit.layout.lens
        cond = covariance(fit.information[:m, :m])

        def ground_image(xx: np.ndarray) -> np.ndarray:
            return fit.camera_at(xx).project(base)[0]

        def vertical(xx: np.ndarray) -> np.ndarray:
            c = fit.camera_at(xx)
            return c.project(top)[0] - c.project(base)[0]

        jg = _jacobian(ground_image, x, m)
        jv = _jacobian(vertical, x, m)
        ok = np.all(np.isfinite(jg.reshape(len(seen), -1)), axis=1) & np.all(
            np.isfinite(jv.reshape(len(seen), -1)), axis=1)
        if ok.any():
            ground_p90 = float(np.percentile(_image_sigma(jg[ok], cond), 90))
            height_p90 = float(np.percentile(_image_sigma(jv[ok], cond), 90))
        if homography is not None:
            hom = np.column_stack([seen, np.ones(len(seen))]) @ np.asarray(homography, dtype=np.float64).T
            with np.errstate(divide="ignore", invalid="ignore"):
                theirs = distort(hom[:, :2] / hom[:, 2:3], homography_k, w, cam.height)
            mine = cam.project(base)[0]
            d = np.hypot(*(mine - theirs).T)
            d = d[np.isfinite(d)]
            if len(d):
                agree_p90, agree_max = float(np.percentile(d, 90)), float(d.max())

    level, reasons = 2, []

    def cap(to: int, reason: str) -> None:
        nonlocal level
        level = min(level, to)
        reasons.append(reason)

    if ground_rating in ("low", "poor"):
        cap(0, "The pitch calibration it rests on is rated low, so the camera is too.")
    elif ground_rating in ("medium", "fair"):
        cap(1, "The pitch calibration it rests on is only rated medium.")
    if height_p90 is None:
        cap(0, "Too little of the pitch is visible to judge the camera.")
    else:
        hp = height_p90 / scale
        if hp > rules.usable_height_px:
            cap(0, f"Points above the pitch, such as a player's head, can only be placed to within about "
                   f"{height_p90:.0f} px.")
        elif hp > rules.good_height_px:
            cap(1, f"Points above the pitch, such as a player's head, are placed to within about "
                   f"{height_p90:.1f} px.")
    if fit.goal_rms_px is not None:
        g = fit.goal_rms_px / scale
        if g > rules.usable_goal_rms_px:
            cap(0, f"The goal frame does not line up with the camera ({fit.goal_rms_px:.0f} px off).")
        elif g > rules.good_goal_rms_px:
            cap(1, f"The goal frame lines up with the camera only to within {fit.goal_rms_px:.1f} px.")
    if cam.centre[1] < 1.0:
        cap(0, "The camera would be less than a metre above the pitch.")
    if not focal_measured:
        level = min(level, 1)
        reason = ("This view has too little perspective to measure the focal length, so a typical broadcast value "
                  f"was assumed: the camera's distance and height are uncertain (about ±{max(sig_c):.0f} m).")
        if height_p90 is not None and height_p90 / scale <= rules.usable_height_px:
            reason += " Where points on and above the pitch appear in the image is much less affected."
        reasons.append(reason)
    return CameraAssessment(
        sigma_log_focal=sig_log_f, sigma_fov_deg=float(sig_fov), sigma_position_m=sig_c,
        sigma_pan_deg=float(sig_angles[0]), sigma_tilt_deg=float(sig_angles[1]), sigma_roll_deg=float(sig_angles[2]),
        focal_measured=bool(focal_measured), position_from_prior=position_from_prior,
        ground_uncertainty_p90_px=ground_p90, height_uncertainty_p90_px=height_p90,
        homography_agreement_p90_px=agree_p90, homography_agreement_max_px=agree_max,
        rating=("poor", "usable", "good")[level], reasons=reasons,
    )

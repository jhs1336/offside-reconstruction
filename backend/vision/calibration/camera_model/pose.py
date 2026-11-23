"""Camera pose from a ground homography and intrinsics: step 3.

For a pitch point ``(x, z)``, world ``(x, 0, z)``, the camera gives
``p ~ K (x r_X + z r_Z + t)``, so a ground homography ``H`` is
``K [r_X r_Z t]`` up to scale. :func:`decompose` removes ``K``, scales the
two rotation columns to unit length, completes the rotation with
``r_Y = r_Z x r_X`` and takes the nearest true rotation.

A homography fitted to real evidence is rarely exactly one a camera with
the assumed ``K`` makes, so the decomposed camera reproduces ``H`` only
approximately. :func:`nearest_camera` then fits the camera's six pose
parameters (and the focal length, under its prior) to where ``H`` puts the
visible pitch, which is the starting point for the fit to the evidence.
"""

from __future__ import annotations

import numpy as np
from scipy.optimize import least_squares

from .camera import Camera, nearest_rotation, rotation_from_vector
from .intrinsics import FocalPrior


def decompose(h: np.ndarray, focal_px: float, width: int, height: int, lens_k: float = 0.0) -> Camera | None:
    """The camera with focal length ``focal_px`` (principal point at the
    frame centre) nearest the ground homography ``h`` (pitch to undistorted
    image). ``None`` when ``h`` is degenerate or puts the camera below the
    pitch."""
    h = np.asarray(h, dtype=np.float64)
    k_inv = np.linalg.inv(np.array([[focal_px, 0.0, width / 2], [0.0, focal_px, height / 2], [0.0, 0.0, 1.0]]))
    m = k_inv @ h
    n1, n2 = float(np.linalg.norm(m[:, 0])), float(np.linalg.norm(m[:, 1]))
    if not (n1 > 0 and n2 > 0 and np.all(np.isfinite(m))):
        return None
    m = m * (2.0 / (n1 + n2))
    # The visible pitch must be in front of the camera. ``h`` comes signed
    # that way from the fit; check one point to be safe: the image centre's
    # pitch point.
    try:
        q = np.linalg.solve(h, np.array([width / 2, height / 2, 1.0]))
    except np.linalg.LinAlgError:
        return None
    if abs(q[2]) > 1e-12 and (m[2] @ (q / q[2])) < 0:
        m = -m
    r_x, r_z, t = m[:, 0], m[:, 1], m[:, 2]
    r_y = np.cross(r_z, r_x)
    r = nearest_rotation(np.column_stack([r_x, r_y, r_z]))
    centre = -r.T @ t
    if not (np.all(np.isfinite(centre)) and centre[1] > 0):
        return None
    return Camera(float(focal_px), r, centre, width, height, lens_k)


def _apply(h: np.ndarray, pitch: np.ndarray) -> np.ndarray:
    hom = np.column_stack([pitch, np.ones(len(pitch))]) @ h.T
    return hom[:, :2] / hom[:, 2:3]


def perturbed(camera: Camera, x: np.ndarray, f0: float, centre0: np.ndarray, rotation0: np.ndarray) -> Camera:
    """Camera at chart coordinates ``x = (log f / f0, rotation vector, centre
    change)`` around a reference."""
    return Camera(float(f0 * np.exp(x[0])), rotation_from_vector(x[1:4]) @ rotation0, centre0 + x[4:7],
                  camera.width, camera.height, camera.lens_k)


def nearest_camera(camera: Camera, h: np.ndarray, pitch: np.ndarray, prior: FocalPrior | None = None,
                   fit_focal: bool = True) -> Camera:
    """Refine ``camera`` so its ground mapping matches ``h`` at the pitch
    points ``(n, 2)`` (the visible pitch), in undistorted pixels. The focal
    length is fitted under ``prior`` (or held when ``fit_focal`` is false)."""
    if len(pitch) < 4:
        return camera
    target = _apply(np.asarray(h, dtype=np.float64), pitch)
    ok = np.all(np.isfinite(target), axis=1)
    pitch, target = pitch[ok], target[ok]
    if len(pitch) < 4:
        return camera
    world = np.column_stack([pitch[:, 0], np.zeros(len(pitch)), pitch[:, 1]])
    f0, c0, r0 = camera.focal_px, camera.centre.copy(), camera.rotation.copy()
    log_prior = None if prior is None else np.log(prior.focal(camera.width))

    def residuals(x: np.ndarray) -> np.ndarray:
        cam = perturbed(camera, x, f0, c0, r0)
        image, front = cam.project_undistorted(world)
        err = np.where(front[:, None], image - target, 1e3).ravel()
        if fit_focal and log_prior is not None:
            err = np.append(err, (np.log(cam.focal_px) - log_prior) / prior.sigma_log)
        return err

    x0 = np.zeros(7)
    if not fit_focal:
        def fixed(x6: np.ndarray) -> np.ndarray:
            return residuals(np.concatenate([[0.0], x6]))
        sol = least_squares(fixed, x0[1:], method="lm", x_scale="jac", max_nfev=200)
        x = np.concatenate([[0.0], sol.x])
    else:
        sol = least_squares(residuals, x0, method="lm", x_scale="jac", max_nfev=300)
        x = sol.x
    return perturbed(camera, x, f0, c0, r0)

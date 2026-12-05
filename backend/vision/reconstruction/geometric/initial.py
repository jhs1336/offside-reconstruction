"""The first 3D skeleton of a person's window, before the fit.

For each frame:

1. **Where they stand** (``anchor``): the ground position when known,
   else where the rays of the lowest seen foot landmarks meet the pitch,
   else the bottom of the box.
2. **Which way they face** (``facing``): the template, upright at the
   anchor, turned about the vertical in 5 degree steps; the turn whose
   projected torso and head best match the 2D landmarks' layout (their
   offsets from their own centre, so an anchor a little off does not
   matter). The incident frame is searched fully; each other frame within
   60 degrees of its neighbour's.
3. **Depth, bone by bone** (``lift``), root outwards along
   ``skeleton.TREE``: a joint seen in 2D goes on its ray at its bone's
   template length from its parent. That gives two points (towards or
   away from the camera); the one whose bone direction is closer to the
   template's, turned to the facing (in the incident frame), or to the
   same bone in the neighbouring frame already built (in the others), is
   taken. A joint not seen goes where the template puts it relative to
   its parent.

The pelvis, the root, goes on its ray where it passes nearest the
template's pelvis. The choices of step 3 are only a start: the fit
(``solve``) tries the other ones.
"""

from __future__ import annotations

import math

import numpy as np

from backend.vision.pose.landmarks import INDEX

from .problem import FrameObservation, GeometricSettings, PersonWindow, group_ratios
from .skeleton import DEFAULT_STATURE, FOOT_POINTS, GROUP_INDEX, J, STATURE_PRIOR, TEMPLATE, TREE

_FACING_JOINTS = tuple(INDEX[n] for n in (
    "left_shoulder", "right_shoulder", "left_hip", "right_hip", "nose", "left_ear", "right_ear",
    "left_eye", "right_eye"))
_YAWS = np.radians(np.arange(0, 360, 5))
_UP = np.array([0.0, 1.0, 0.0])


def yaw_axes(yaw: float) -> np.ndarray:
    """Body axes (columns left, up, forward) upright, facing ``yaw`` radians
    from world ``+z`` towards ``+x``."""
    fwd = np.array([math.sin(yaw), 0.0, math.cos(yaw)])
    left = np.cross(_UP, fwd)
    return np.column_stack([left, _UP, fwd])


def usable(frame: FrameObservation, min_confidence: float) -> np.ndarray:
    lm = frame.landmarks
    if lm is None:
        return np.zeros(J, bool)
    return np.isfinite(lm[:, 0]) & np.isfinite(lm[:, 2]) & (lm[:, 2] >= min_confidence)


def anchor(frame: FrameObservation, settings: GeometricSettings) -> np.ndarray:
    """Where the person stands in this frame: a world point on the pitch
    (at the airborne height when known)."""
    g = frame.ground
    if g is not None:
        return np.array([g.pitch_m[0], g.airborne_height_m or 0.0, g.pitch_m[1]])
    ok = usable(frame, settings.min_confidence)
    feet = [j for j in FOOT_POINTS["left"] + FOOT_POINTS["right"] if ok[j]]
    if feet:
        pts = frame.camera.to_plane(frame.landmarks[feet, :2], 0.0)
        pts = pts[np.isfinite(pts).all(axis=1)]
        if len(pts):
            return pts.mean(axis=0)
    x0, _, x1, y1 = frame.box
    p = frame.camera.to_plane(np.array([[(x0 + x1) / 2, y1]]), 0.0)[0]
    if np.isfinite(p).all():
        return p
    raise ValueError("The person cannot be put on the pitch (above the horizon).")


def facing(frame: FrameObservation, base: np.ndarray, stature: float, settings: GeometricSettings,
           around: float | None = None) -> tuple[float, float]:
    """The best turn (radians) and its layout error (pixels, median); NaN
    error when too few torso and head landmarks are seen."""
    ok = usable(frame, settings.min_confidence)
    joints = [j for j in _FACING_JOINTS if ok[j]]
    yaws = _YAWS if around is None else around + np.radians(np.arange(-60, 61, 5))
    if len(joints) < 3:
        return (0.0 if around is None else around), float("nan")
    seen = frame.landmarks[joints, :2]
    seen = seen - seen.mean(axis=0)
    best, best_err = 0.0, np.inf
    for yaw in yaws:
        pts = base + stature * TEMPLATE[joints] @ yaw_axes(yaw).T
        proj = frame.camera.project(pts)[0]
        if not np.isfinite(proj).all():
            continue
        err = float(np.median(np.linalg.norm(proj - proj.mean(axis=0) - seen, axis=1)))
        if err < best_err:
            best, best_err = float(yaw), err
    return best, best_err


def _on_ray(centre: np.ndarray, ray: np.ndarray, parent: np.ndarray, length: float,
            prefer: np.ndarray) -> np.ndarray:
    """The point on the ray at ``length`` from ``parent`` whose bone
    (point minus parent) is closest to ``prefer``; the ray's nearest point
    to ``parent`` when it does not come that close."""
    b = float(ray @ (parent - centre))
    c = float((parent - centre) @ (parent - centre)) - length ** 2
    disc = b * b - c
    if disc <= 0:
        return centre + b * ray
    roots = [b - math.sqrt(disc), b + math.sqrt(disc)]
    cands = [centre + s * ray for s in roots if s > 0]
    if not cands:
        return centre + max(b, 1e-3) * ray
    return min(cands, key=lambda p: float(np.linalg.norm((p - parent) - prefer)))


def lift(frame: FrameObservation, base: np.ndarray, yaw: float, stature: float, settings: GeometricSettings,
         reference: np.ndarray | None = None) -> np.ndarray:
    """One frame's skeleton ``(J, 3)`` (see the module docstring);
    ``reference`` is the neighbouring frame's, whose bone directions are
    preferred."""
    axes = yaw_axes(yaw)
    ratios = group_ratios(settings.proportions)
    tmpl = base + stature * TEMPLATE @ axes.T
    ok = usable(frame, settings.min_confidence)
    cam = frame.camera
    rays = np.full((J, 3), np.nan)
    if ok.any():
        rays[ok] = cam.rays(frame.landmarks[ok, :2])
    X = np.full((J, 3), np.nan)
    root = INDEX["pelvis"]
    if ok[root]:
        r = rays[root]
        X[root] = cam.centre + max(float(r @ (tmpl[root] - cam.centre)), 1e-3) * r
    else:
        X[root] = tmpl[root]
    for bone in TREE:
        i, j = bone.ij
        prefer = (reference[j] - reference[i]) if reference is not None else (tmpl[j] - tmpl[i])
        length = ratios[GROUP_INDEX[bone.group]] * stature
        if ok[j]:
            X[j] = _on_ray(cam.centre, rays[j], X[i], length, prefer)
        else:
            X[j] = X[i] + prefer / max(np.linalg.norm(prefer), 1e-9) * length
    return X


def initial_skeleton(person: PersonWindow, settings: GeometricSettings) -> tuple[np.ndarray, list[float]]:
    """The window's first skeleton ``(T, J, 3)`` and each frame's facing (radians)."""
    T = len(person.frames)
    stature = STATURE_PRIOR.get(person.class_name, DEFAULT_STATURE)[0]
    X = np.zeros((T, J, 3))
    yaws = [0.0] * T
    c = person.centre
    order = [c] + [t for k in range(1, T) for t in (c - k, c + k) if 0 <= t < T]
    for t in order:
        f = person.frames[t]
        base = anchor(f, settings)
        near = None if t == c else (t + 1 if t < c else t - 1)
        yaw, _ = facing(f, base, stature, settings, None if near is None else yaws[near])
        yaws[t] = yaw
        X[t] = lift(f, base, yaw, stature, settings, None if near is None else X[near])
    return X, yaws

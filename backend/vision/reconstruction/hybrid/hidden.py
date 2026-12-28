"""Approach C for someone partly hidden behind another person.

What the frame shows of them (a head, shoulders, an arm) says little of their size and
nothing of their legs. Fitted like anyone, they get the height of an average player and
the legs the body model guesses, moved at most as far as legs that are seen. Here:

- their **height and build** are their own: the body model and the usual fit on up to
  ``MOST`` frames of their track in which nobody is in front of them (``known_from``)
  give the middle height, and the mean of the shape and proportions;
- their **legs** may bend further to meet what is known: the joints that are seen, how
  high they carry their head over the place where they stand, and their height;
- a part without a 2D landmark must lie where it can be **out of sight**: behind whoever
  is in front, or where they are seen themselves.

How they ran in the clear frames is not used for their legs: tried on players hidden on
purpose, the model's own guess was nearer the truth (docs/experiments/hidden-players.md).

It costs a body for each of the clear frames, so it is only for people who were put back
from behind someone (``Detection.put_back``). Everyone else is fitted as before.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass, replace

import cv2
import numpy as np

from backend.vision.calibration.camera_model.camera import Camera

from ..appearance import AppearanceSettings, PersonInput, estimate
from ..geometric.problem import GroundEvidence
from .body import FREE_DOFS
from .fit import FitTarget, Hidden, HybridSettings, PersonFit, fit, stature_prior

#: At most this many clear frames of a person.
MOST = 4
#: MHR's body pose parameters that move nothing above the hips: the thighs, knees,
#: ankles and feet. Found by moving each (``FREE_DOFS``) and looking at the keypoints.
LEG_PARAMETERS: tuple[int, ...] = (*range(44, 62), *range(116, 124))
_LEGS = tuple(FREE_DOFS.index(p) for p in LEG_PARAMETERS)
#: The spread of a height read from the clear frames is not taken to be below this (m).
MIN_STATURE_SIGMA_M = 0.03
#: Masks are a few pixels off, and miss boots: hidden parts may be this far (px)
#: outside them at no cost.
SLACK_PX = 3.0


@dataclass(frozen=True)
class ClearFrame:
    """A frame of a person's track in which nobody is in front of them."""

    frame_index: int
    image_rgb: np.ndarray
    camera: Camera
    person: PersonInput
    ground: GroundEvidence | None


@dataclass(frozen=True)
class Known:
    """What a person's clear frames show of them."""

    frames: tuple[int, ...]
    stature_m: float
    stature_sigma_m: float
    #: The model's shape and scale parameters, their mean.
    shape: tuple[float, ...]
    scale: tuple[float, ...]


@dataclass(frozen=True)
class Help:
    """For one hidden person: themselves in the clear, and what they may be behind."""

    known: Known | None = None
    #: Their own mask and those of everyone in front, together (the frame's pixels).
    cover: np.ndarray | None = None


def known_from(frames: Sequence[ClearFrame], estimator, settings: HybridSettings = HybridSettings(),
               appearance: AppearanceSettings = AppearanceSettings(), told: Callable[[int], None] = lambda n: None) -> Known | None:
    """See the module doc; ``None``: no body could be made of any of them. ``told`` is
    called with how many are done."""
    from .frame import start_targets

    used, statures, params = [], [], []
    for n, f in enumerate(frames[:MOST], 1):
        est = estimate(f.image_rgb, f.camera, [f.person], estimator, appearance)
        if est.people:
            targets, _, fallback = start_targets(f.camera, est, {f.person.key: f.ground} if f.ground is not None else None)
            done = fit(lambda rows, e=est: estimator.posable([e.estimates[r] for r in rows]), f.camera, targets,
                       replace(settings, uncertainty=False), fallback).people[0]
            used.append(f.frame_index)
            statures.append(done.stature_m)
            params.append(est.estimates[0].params)
        told(n)
    if not used:
        return None
    middle = float(np.median(statures))
    # By how far the frames are apart: with one or two, no surer than of anybody.
    spread = 1.48 * float(np.median(np.abs(np.array(statures) - middle))) if len(used) > 2 else stature_prior("")[1]

    def mean(name: str) -> tuple[float, ...]:
        return tuple(float(v) for v in np.mean([p[name] for p in params], axis=0))

    return Known(frames=tuple(used), stature_m=middle, stature_sigma_m=max(spread, MIN_STATURE_SIGMA_M), shape=mean("shape"),
                 scale=mean("scale"))


def _away(cover: np.ndarray, box: Sequence[float]) -> tuple[np.ndarray, tuple[int, int]]:
    """How far each pixel round the box is from ``cover``, and the corner of that part."""
    h, w = cover.shape
    pad = (box[3] - box[1]) / 2
    x0, y0 = max(0, int(box[0] - pad)), max(0, int(box[1] - pad))
    x1, y1 = min(w, int(box[2] + pad) + 1), min(h, int(box[3] + pad) + 1)
    far = cv2.distanceTransform((~cover[y0:y1, x0:x1]).astype(np.uint8), cv2.DIST_L2, 5)
    return np.maximum(far - SLACK_PX, 0.0).astype(np.float32), (x0, y0)


def fit_hidden(estimator, camera: Camera, target: FitTarget, estimate_, fallback: np.ndarray, help_: Help,
               settings: HybridSettings = HybridSettings()) -> PersonFit:
    """The person's fit (see the module doc). ``target`` and ``fallback`` are as for anyone
    (``frame.start_targets``)."""
    known, start = help_.known, target.start
    away, corner = _away(help_.cover, target.box) if help_.cover is not None and help_.cover.any() else (None, (0, 0))
    if known is not None:
        from ..temporal.smoothing import rest_heights

        estimate_ = replace(estimate_, params={**estimate_.params, "shape": list(known.shape), "scale": list(known.scale)})
        # It starts where they stand, at whatever size that gives; started at their size it could
        # be metres off along the ray, too far for the place to pull on it.
        start = replace(start, rest_height_m=float(rest_heights(estimator.posable, [estimate_])[0]))
    hidden = Hidden(stature=None if known is None else (known.stature_m, known.stature_sigma_m), loose=_LEGS, away=away, corner=corner)
    return fit(lambda rows: estimator.posable([estimate_ for _ in rows]), camera, [replace(target, start=start, hidden=hidden)],
               settings, [fallback]).people[0]

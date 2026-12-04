"""Which 2D landmarks a promptable body model is given, as keypoint clicks.

SAM 3D Body was trained to take keypoint prompts one click at a time: each
click is the keypoint its current estimate gets most wrong (by the truth),
added to the earlier ones, up to the checkpoint's ``MAX_NUM_CLICKS`` (2 for
both published checkpoints). Here
the "truth" is the 2D pose model's landmarks (``pose_landmarks.json``), so
the same loop is run with them (``worst``):

1. estimate without prompts;
2. among the person's usable landmarks not yet given, take the one
   farthest from the estimate's own 2D keypoint;
3. stop when it is within ``stop_fraction`` of the box height (the
   estimate already agrees) or after ``max_clicks``; else give it and
   estimate again.

``all`` gives every usable landmark at once, however many: more than the
model was trained with, so possibly worse (upstream itself gives four at
once to refine the arms from its hand decoder). ``none`` gives none, for
comparison.

A landmark is usable when it is confident enough (``min_confidence``), lies
on the person's refined mask (when there is one: a landmark on someone in
front is not theirs), and the person's landmarks are not ``doubtful``
(``pose.association``: they may be someone else's). The defaults are
starting points, not measured: the hand-labelled players will set them.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import cv2
import numpy as np

from backend.vision.pose.landmarks import INDEX

from .mhr import CANONICAL_TO_MHR, FEET, KEY_BODY

PromptMode = Literal["none", "worst", "all"]
PROMPT_MODES: tuple[PromptMode, ...] = ("none", "worst", "all")

#: Landmarks offered as prompts: the model's key body joints and the feet
#: (which put the body on the ground), and the neck and nose.
PROMPT_LANDMARKS: tuple[str, ...] = (*KEY_BODY, *FEET, "neck", "nose")
#: A landmark must lie on the mask grown by this many pixels.
MASK_GROW_PX = 3


@dataclass(frozen=True)
class PromptSettings:
    mode: PromptMode = "worst"
    #: ``worst``: at most this many clicks, also capped by the checkpoint's
    #: own limit (2). ``all`` is not capped.
    max_clicks: int = 6
    #: Landmarks at or above this confidence are usable. Lower than the
    #: pose models' COCO thresholds (0.65-0.75), which are too strict on
    #: blurred broadcast frames (docs/experiments/pose-2d.md).
    min_confidence: float = 0.5
    #: Stop once the worst usable landmark is this close (share of the box height).
    stop_fraction: float = 0.03
    landmarks: tuple[str, ...] = PROMPT_LANDMARKS


@dataclass(frozen=True)
class Candidates:
    """One person's usable landmarks, in the image the model sees."""

    names: tuple[str, ...]
    #: ``(K,)`` MHR70 indices.
    mhr: np.ndarray
    #: ``(K, 2)`` pixels.
    points: np.ndarray
    confidence: np.ndarray
    #: Why none are usable, when none are.
    reason: str | None = None

    @property
    def empty(self) -> bool:
        return len(self.names) == 0


def _none(reason: str) -> Candidates:
    return Candidates((), np.zeros(0, np.int64), np.zeros((0, 2)), np.zeros(0), reason)


def candidates(landmarks: np.ndarray | None, settings: PromptSettings, *, mask: np.ndarray | None = None,
               status: str | None = None) -> Candidates:
    """The usable landmarks of one person. ``landmarks`` is ``(26, 3)``
    (``u, v, confidence``, NaN where missing), in the same pixels as the
    mask."""
    if settings.mode == "none":
        return _none("prompts are off")
    if landmarks is None:
        return _none("no 2D landmarks")
    if status == "doubtful":
        return _none("the 2D landmarks may be someone else's (doubtful)")
    grown = None
    if mask is not None:
        size = 2 * MASK_GROW_PX + 1
        grown = cv2.dilate(mask.astype(np.uint8), np.ones((size, size), np.uint8)).astype(bool)
    names, mhr, points, conf = [], [], [], []
    for name in settings.landmarks:
        u, v, c = landmarks[INDEX[name]]
        if not (np.isfinite(u) and np.isfinite(v)) or c < settings.min_confidence or name not in CANONICAL_TO_MHR:
            continue
        if grown is not None:
            iu, iv = int(round(u)), int(round(v))
            if not (0 <= iv < grown.shape[0] and 0 <= iu < grown.shape[1] and grown[iv, iu]):
                continue
        names.append(name)
        mhr.append(CANONICAL_TO_MHR[name])
        points.append((u, v))
        conf.append(c)
    if not names:
        return _none("no landmark is confident and on the person")
    return Candidates(tuple(names), np.array(mhr, np.int64), np.array(points, np.float64), np.array(conf))


def next_click(cand: Candidates, predicted: np.ndarray, used: set[int], box_height: float,
               settings: PromptSettings) -> int | None:
    """The candidate (its position in ``cand``) to click next: the one the
    estimate's 2D keypoints (``predicted``, ``(70, 2)``) miss most, or
    ``None`` when every unused one is within ``stop_fraction`` of the box
    height."""
    best, best_d = None, settings.stop_fraction * box_height
    for k in range(len(cand.names)):
        if k in used:
            continue
        d = float(np.linalg.norm(predicted[cand.mhr[k]] - cand.points[k]))
        if np.isfinite(d) and d > best_d:
            best, best_d = k, d
    return best


def all_clicks(cand: Candidates, limit: int) -> list[int]:
    """``all``: the candidates in falling confidence, at most ``limit``."""
    return [int(k) for k in np.argsort(-cand.confidence, kind="stable")[:limit]]

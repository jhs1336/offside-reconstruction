"""Global motion compensation: how the whole picture moved between frames.

A broadcast camera pans and zooms all the time, so a player standing still
moves across the image. A tracker that predicts each box's next position
from its own past motion alone mistakes the camera's motion for the
player's. BoT-SORT corrects the prediction by the camera's motion between
the two frames, as a 2x3 similarity transform (rotation, uniform scale,
translation) in source pixels.

``SparseFlowGmc`` follows BoT-SORT's sparse optical flow method: corners in
the previous frame (Shi-Tomasi, on a grey image downscaled by
``downscale``), followed into the current frame with pyramidal
Lucas-Kanade, and a similarity fitted by RANSAC. Unlike BoT-SORT's own
version, corners on the people (the previous frame's detection boxes) and
near the frame border are left out: on a football pitch the players carry
most of the strong corners, and they do not move with the camera.

When too few corners agree the motion is unknown (``GmcResult.ok`` is
false) and the identity is returned. Across a cut to another camera almost
no corner can be followed, so a failed estimate is also how the tracking
pipeline notices a cut (``pipeline``).

The camera tracker (``calibration.camera_tracking.flow``) fits a full
homography between frames for calibration; it is far more thorough and far
slower than a tracker needs.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import cv2
import numpy as np

IDENTITY = np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])


@dataclass(frozen=True)
class GmcSettings:
    #: The grey image is shrunk by this factor first (BoT-SORT: 2).
    downscale: int = 2
    max_corners: int = 1000
    quality: float = 0.01
    min_distance: int = 1
    block_size: int = 3
    #: Corners this close to the border (fraction of the size) are skipped.
    border: float = 0.02
    #: Boxes are grown by this fraction of their size before masking.
    box_margin: float = 0.1
    #: RANSAC inlier threshold, in downscaled pixels.
    ransac_px: float = 1.5
    #: The estimate counts when at least this many corners agree on it.
    min_inliers: int = 30
    #: ... and at least this share of the followed corners.
    min_inlier_share: float = 0.25


DEFAULT_GMC = GmcSettings()


@dataclass(frozen=True)
class GmcResult:
    #: Previous-frame source pixels to current-frame source pixels.
    affine: np.ndarray
    ok: bool
    inliers: int
    followed: int


class SparseFlowGmc:
    """Frame-to-frame camera motion; call ``apply`` once per frame, in order."""

    def __init__(self, settings: GmcSettings = DEFAULT_GMC) -> None:
        self.settings = settings
        self._previous: np.ndarray | None = None
        self._points: np.ndarray | None = None

    def reset(self) -> None:
        self._previous = None
        self._points = None

    def apply(self, image_rgb: np.ndarray, boxes: Sequence[Sequence[float]] | np.ndarray = ()) -> GmcResult:
        """The motion from the previous frame given to this one (identity
        for the first). ``boxes`` are this frame's people (source pixels);
        corners on them are not used for the next estimate."""
        s = self.settings
        grey = cv2.cvtColor(np.ascontiguousarray(image_rgb), cv2.COLOR_RGB2GRAY)
        if s.downscale > 1:
            grey = cv2.resize(grey, (grey.shape[1] // s.downscale, grey.shape[0] // s.downscale),
                              interpolation=cv2.INTER_AREA)
        result = GmcResult(IDENTITY.copy(), False, 0, 0)
        if self._previous is not None and self._points is not None and len(self._points) >= 4 \
                and self._previous.shape == grey.shape:
            result = self._estimate(self._previous, grey, self._points)
        self._previous = grey
        self._points = cv2.goodFeaturesToTrack(grey, mask=self._mask(grey.shape, boxes), maxCorners=s.max_corners,
                                               qualityLevel=s.quality, minDistance=s.min_distance,
                                               blockSize=s.block_size, useHarrisDetector=False, k=0.04)
        return result

    def _mask(self, shape: tuple[int, int], boxes) -> np.ndarray:
        s = self.settings
        height, width = shape
        mask = np.zeros(shape, np.uint8)
        bx, by = int(width * s.border), int(height * s.border)
        mask[by:height - by, bx:width - bx] = 255
        for x0, y0, x1, y1 in np.asarray(boxes, np.float64).reshape(-1, 4) / s.downscale:
            mx, my = (x1 - x0) * s.box_margin, (y1 - y0) * s.box_margin
            mask[max(int(y0 - my), 0):max(int(np.ceil(y1 + my)), 0),
                 max(int(x0 - mx), 0):max(int(np.ceil(x1 + mx)), 0)] = 0
        return mask

    def _estimate(self, previous: np.ndarray, current: np.ndarray, points: np.ndarray) -> GmcResult:
        s = self.settings
        moved, status, _ = cv2.calcOpticalFlowPyrLK(previous, current, points, None)
        good = status.reshape(-1).astype(bool)
        p0, p1 = points.reshape(-1, 2)[good], moved.reshape(-1, 2)[good]
        if len(p0) < 4:
            return GmcResult(IDENTITY.copy(), False, 0, int(len(p0)))
        affine, inliers = cv2.estimateAffinePartial2D(p0, p1, method=cv2.RANSAC,
                                                      ransacReprojThreshold=s.ransac_px)
        count = int(inliers.sum()) if inliers is not None else 0
        if affine is None or count < s.min_inliers or count < s.min_inlier_share * len(p0):
            return GmcResult(IDENTITY.copy(), False, count, int(len(p0)))
        affine = affine.astype(np.float64)
        affine[:, 2] *= s.downscale
        return GmcResult(affine, True, count, int(len(p0)))

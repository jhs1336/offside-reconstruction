"""A fixed camera: one that never moves, and pans, tilts and zooms only by
software (a Veo, say, which films the whole pitch from a mast and crops its
view from that panorama) or by turning on a fixed head.

Two frames of such a camera share one optical centre, so they are related
by a single homography, ``K2 R K1^-1``, whatever the depth of what they show:
the pitch, the stands, the trees and buildings behind it all move together.
So a frame that is calibrated can be carried to another frame of the same
camera by matching image features between the two (:func:`match_frames`),
with no pitch markings needed in the second frame at all. Players move and
are rejected as outliers; so is anything drawn over the picture in the same
place in every frame (a logo), unless the view did not move.

Nothing is assumed about where the camera is: its position comes from the
frames that could be calibrated, and only once they agree.
"""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

from .hybrid_calibration.lens import undistort


@dataclass(frozen=True)
class MatchSettings:
    #: Features are found on frames scaled to this width.
    working_width: int = 1280
    features: int = 6000
    #: Lowe's ratio test.
    ratio: float = 0.75
    #: RANSAC threshold, px at 1920 wide (scaled with the frame).
    threshold_px: float = 4.0
    #: A match needs this many inliers, spread over this share of the frame
    #: (the area of their convex hull).
    min_inliers: int = 40
    min_coverage: float = 0.08


@dataclass(frozen=True)
class FrameMatch:
    #: Reference frame to this frame, undistorted source pixels of each.
    homography: np.ndarray
    inliers: int
    #: Share of this frame covered by the inliers' convex hull.
    coverage: float


def _features(bgr: np.ndarray, s: MatchSettings, sift) -> tuple[list, np.ndarray | None, float]:
    h, w = bgr.shape[:2]
    scale = min(1.0, s.working_width / w)
    small = cv2.resize(bgr, (round(w * scale), round(h * scale)), interpolation=cv2.INTER_AREA) if scale < 1 else bgr
    gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
    keypoints, descriptors = sift.detectAndCompute(gray, None)
    return keypoints, descriptors, scale


def match_frames(reference: np.ndarray, frame: np.ndarray, reference_k: float = 0.0, frame_k: float | None = None,
                 settings: MatchSettings = MatchSettings()) -> FrameMatch | None:
    """The homography from ``reference`` to ``frame`` (8-bit BGR, source
    size), between undistorted pixels (``reference_k`` and ``frame_k``,
    the lens of each; ``frame_k`` defaults to the reference's), from matched
    image features; ``None`` when too few match or they cover too little of
    the frame."""
    sift = cv2.SIFT_create(nfeatures=settings.features)
    kp_a, des_a, scale_a = _features(reference, settings, sift)
    kp_b, des_b, scale_b = _features(frame, settings, sift)
    if des_a is None or des_b is None or len(kp_a) < settings.min_inliers or len(kp_b) < settings.min_inliers:
        return None
    pairs = cv2.BFMatcher(cv2.NORM_L2).knnMatch(des_a, des_b, k=2)
    good = [m for m, *rest in pairs if rest and m.distance < settings.ratio * rest[0].distance]
    if len(good) < settings.min_inliers:
        return None
    ha, wa = reference.shape[:2]
    hb, wb = frame.shape[:2]
    a = np.array([kp_a[m.queryIdx].pt for m in good], dtype=np.float64) / scale_a
    b = np.array([kp_b[m.trainIdx].pt for m in good], dtype=np.float64) / scale_b
    a = undistort(a, reference_k, wa, ha)
    b = undistort(b, reference_k if frame_k is None else frame_k, wb, hb)
    threshold = settings.threshold_px * wb / 1920.0
    cv2.setRNGSeed(0)
    homography, mask = cv2.findHomography(a.reshape(-1, 1, 2), b.reshape(-1, 1, 2), cv2.RANSAC, threshold,
                                          maxIters=5000, confidence=0.999)
    if homography is None or mask is None:
        return None
    inliers = mask.ravel().astype(bool)
    if inliers.sum() < settings.min_inliers or np.linalg.det(homography[:2, :2]) <= 0:
        return None
    hull = cv2.convexHull(b[inliers].astype(np.float32))
    coverage = float(cv2.contourArea(hull)) / float(wb * hb)
    if coverage < settings.min_coverage:
        return None
    return FrameMatch(homography=homography / homography[2, 2], inliers=int(inliers.sum()), coverage=coverage)


def carry(h_pitch_to_reference: np.ndarray, match: FrameMatch) -> np.ndarray:
    """The reference frame's ground homography carried to the matched frame
    (pitch to undistorted image)."""
    h = match.homography @ np.asarray(h_pitch_to_reference, dtype=np.float64)
    return h / np.linalg.norm(h)

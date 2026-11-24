"""Optical-flow feature tracking from each frame to the next.

A broadcast camera turns and zooms about a fixed point, so between two
frames the whole picture (pitch, stands and advertising boards alike) moves
by one homography, ``K' R K^-1`` (after the lens is undone). Only the
players, the ball and the on-screen graphics do not follow it.

For each pair of frames, :class:`FlowTracker`:

1. finds corners in the earlier frame, the best few in each cell of a
   grid, so the faint texture of the grass counts as much as the players'
   strong corners; away from the players (``source.movers_mask``), the
   broadcast graphics (``graphics``) and places where features have stood
   still while the picture moved (graphics the mask missed);
2. follows them into the later frame with pyramidal Lucas-Kanade, starting
   from where the previous pair's motion predicts, and keeps those that
   come back to where they started when followed in reverse;
3. fits the homography by MAGSAC: the camera's motion, with the moving
   players and leftover graphics as outliers. A consensus that does not
   move at all, while a spread-out one does, is graphics, so the moving
   one is taken.

The result (:class:`PairMotion`) keeps a spread-out sample of the agreeing
feature pairs in source pixels, as seen (with the lens): the camera solve
(``solve``) fits the camera's own rotation and zoom to them once the lens
is known. Pixel settings are at the working width (``source``).
"""

from __future__ import annotations

from dataclasses import dataclass, field

import cv2
import numpy as np

from .source import working_scale


@dataclass(frozen=True)
class FlowSettings:
    max_corners: int = 6000
    #: Corners kept per cell of this grid (columns, rows).
    grid: tuple[int, int] = (16, 9)
    per_cell: int = 6
    quality: float = 1e-4
    #: Weakest corner kept (minimum eigenvalue of the structure tensor,
    #: grey levels scaled to 0-1): faint grass texture passes, flat grass
    #: does not.
    min_strength: float = 3e-5
    min_distance_px: float = 7.0
    block_size: int = 7
    #: Corners this close to the frame edge are skipped (px).
    border_px: int = 10
    win_size: int = 21
    levels: int = 4
    #: Largest forward-backward error kept (px).
    round_trip_px: float = 0.5
    #: Inlier threshold of the robust fit (px).
    ransac_px: float = 1.0
    #: The pair is tracked when at least this many features, and this share
    #: of those followed, agree on the motion.
    min_inliers: int = 20
    min_inlier_share: float = 0.2
    #: Feature pairs kept for the camera solve.
    keep: int = 64
    #: A consensus whose features moved less than this (px) while another,
    #: spread over the frame, moved more than ``moving_px`` is graphics.
    still_px: float = 0.15
    moving_px: float = 1.0
    #: Cells where features stood still this many times while the picture
    #: moved are skipped from then on.
    still_votes: int = 3


@dataclass
class PairMotion:
    """The picture's motion from one frame to the next."""

    #: Enough features agreed on one motion.
    ok: bool
    #: Corners found, followed (round trip kept), and agreeing.
    corners: int
    followed: int
    inliers: int
    #: Earlier frame to later frame, source pixels as seen; ``None`` when no
    #: motion could be fitted.
    homography: np.ndarray | None
    #: A spread-out sample of the agreeing pairs, source pixels as seen.
    a: np.ndarray = field(default_factory=lambda: np.zeros((0, 2)))
    b: np.ndarray = field(default_factory=lambda: np.zeros((0, 2)))
    #: RMS distance of the agreeing features from the fitted motion (px).
    rms_px: float | None = None
    #: Mean grey difference between the later frame and the earlier one
    #: moved by the fitted motion, over their overlap (0-255); ``None``
    #: without a motion.
    compensated_difference: float | None = None


def _spread(points: np.ndarray, width: float, height: float, grid: tuple[int, int], per_cell: int,
            order: np.ndarray | None = None) -> np.ndarray:
    """Indices of at most ``per_cell`` points per grid cell, in the given
    order of preference (default: as given)."""
    if not len(points):
        return np.zeros(0, dtype=np.int64)
    cols, rows = grid
    cx = np.clip((points[:, 0] / width * cols).astype(int), 0, cols - 1)
    cy = np.clip((points[:, 1] / height * rows).astype(int), 0, rows - 1)
    cell = cy * cols + cx
    order = np.arange(len(points)) if order is None else order
    counts = np.zeros(cols * rows, dtype=np.int64)
    keep = []
    for i in order:
        if counts[cell[i]] < per_cell:
            counts[cell[i]] += 1
            keep.append(i)
    return np.array(keep, dtype=np.int64)


def _sample(n_wanted: int, points: np.ndarray, width: float, height: float) -> np.ndarray:
    """Indices of about ``n_wanted`` points spread over the frame."""
    if len(points) <= n_wanted:
        return np.arange(len(points))
    for per_cell in (1, 2, 3, 4, 6, 8):
        idx = _spread(points, width, height, (8, 5), per_cell, np.random.default_rng(0).permutation(len(points)))
        if len(idx) >= n_wanted:
            return idx[:n_wanted]
    return idx


def _box_share(points: np.ndarray, width: float, height: float) -> float:
    if len(points) < 2:
        return 0.0
    span = points.max(axis=0) - points.min(axis=0)
    return float(span[0] * span[1] / (width * height))


def _fit(p0: np.ndarray, p1: np.ndarray, threshold: float) -> tuple[np.ndarray | None, np.ndarray]:
    if len(p0) < 8:
        return None, np.zeros(len(p0), dtype=bool)
    method = getattr(cv2, "USAC_MAGSAC", cv2.RANSAC)
    h, mask = cv2.findHomography(p0, p1, method, threshold, maxIters=2000, confidence=0.999)
    if h is None or mask is None:
        return None, np.zeros(len(p0), dtype=bool)
    return h, mask.ravel().astype(bool)


def _apply(h: np.ndarray, pts: np.ndarray) -> np.ndarray:
    q = np.column_stack([pts, np.ones(len(pts))]) @ h.T
    with np.errstate(divide="ignore", invalid="ignore"):
        return q[:, :2] / q[:, 2:3]


class FlowTracker:
    """Follows features through consecutive frames of one clip (working-size
    grey images in order; call :meth:`reset` at a jump)."""

    def __init__(self, width: int, height: int, graphics: np.ndarray | None = None,
                 settings: FlowSettings = FlowSettings()) -> None:
        self.settings = settings
        self.scale = working_scale(width)
        self.size = (round(width * self.scale), round(height * self.scale))
        w, h = self.size
        self.mask = np.full((h, w), 255, dtype=np.uint8)
        b = settings.border_px
        self.mask[:b] = 0
        self.mask[-b:] = 0
        self.mask[:, :b] = 0
        self.mask[:, -b:] = 0
        if graphics is not None:
            g = cv2.resize(graphics.astype(np.uint8), (w, h), interpolation=cv2.INTER_NEAREST)
            self.mask[g > 0] = 0
        self.votes = np.zeros((h // 8 + 1, w // 8 + 1), dtype=np.int32)
        self.previous: np.ndarray | None = None
        self.previous_movers: np.ndarray | None = None
        self.velocity: np.ndarray | None = None

    def reset(self) -> None:
        self.previous = None
        self.previous_movers = None
        self.velocity = None

    def step(self, gray: np.ndarray, movers: np.ndarray | None = None) -> PairMotion | None:
        """Motion from the previous frame to ``gray``; ``None`` for the
        first. ``movers`` masks this frame's players (``source``)."""
        prev, self.previous = self.previous, gray
        prev_movers, self.previous_movers = self.previous_movers, movers
        if prev is None:
            return None
        motion = self._track(prev, gray, prev_movers)
        self.velocity = None if motion.homography is None or not motion.ok else self._working(motion.homography)
        return motion

    def _working(self, h_source: np.ndarray) -> np.ndarray:
        s = np.diag([self.scale, self.scale, 1.0])
        return s @ h_source @ np.linalg.inv(s)

    def _corners(self, gray: np.ndarray, movers: np.ndarray | None) -> np.ndarray:
        s = self.settings
        mask = self.mask.copy()
        blocked = np.repeat(np.repeat(self.votes >= s.still_votes, 8, axis=0), 8, axis=1)
        mask[blocked[: mask.shape[0], : mask.shape[1]]] = 0
        if movers is not None and movers.shape == mask.shape:
            mask[movers] = 0
        pts = cv2.goodFeaturesToTrack(gray, s.max_corners, s.quality, s.min_distance_px, mask=mask,
                                      blockSize=s.block_size)
        if pts is None:
            return np.zeros((0, 2), dtype=np.float32)
        pts = pts.reshape(-1, 2)
        strength = cv2.cornerMinEigenVal(gray, s.block_size)
        xi = np.clip(pts[:, 0].round().astype(int), 0, gray.shape[1] - 1)
        yi = np.clip(pts[:, 1].round().astype(int), 0, gray.shape[0] - 1)
        pts = pts[strength[yi, xi] >= s.min_strength]
        keep = _spread(pts, gray.shape[1], gray.shape[0], s.grid, s.per_cell)
        return pts[keep].astype(np.float32)

    def _track(self, prev: np.ndarray, cur: np.ndarray, movers: np.ndarray | None = None) -> PairMotion:
        s = self.settings
        p0 = self._corners(prev, movers)
        if len(p0) < 8:
            return PairMotion(False, len(p0), 0, 0, None)
        guess = p0.copy() if self.velocity is None else _apply(self.velocity, p0).astype(np.float32)
        lk = dict(winSize=(s.win_size, s.win_size), maxLevel=s.levels,
                  criteria=(cv2.TERM_CRITERIA_COUNT | cv2.TERM_CRITERIA_EPS, 30, 0.01))
        p1, st1, _ = cv2.calcOpticalFlowPyrLK(prev, cur, p0.reshape(-1, 1, 2), guess.reshape(-1, 1, 2),
                                              flags=cv2.OPTFLOW_USE_INITIAL_FLOW, **lk)
        back, st2, _ = cv2.calcOpticalFlowPyrLK(cur, prev, p1, p0.reshape(-1, 1, 2).copy(),
                                                flags=cv2.OPTFLOW_USE_INITIAL_FLOW, **lk)
        p1, back = p1.reshape(-1, 2), back.reshape(-1, 2)
        w, h = self.size
        inside = (p1[:, 0] >= 0) & (p1[:, 0] < w) & (p1[:, 1] >= 0) & (p1[:, 1] < h)
        ok = (st1.ravel() == 1) & (st2.ravel() == 1) & inside
        ok &= np.hypot(*(back - p0).T) <= s.round_trip_px
        a, b = p0[ok].astype(np.float64), p1[ok].astype(np.float64)
        hom, inl = _fit(a, b, s.ransac_px)
        if hom is not None:
            hom, inl = self._prefer_moving(a, b, hom, inl)
        n_in = int(inl.sum())
        if hom is None or n_in < 4:
            return PairMotion(False, len(p0), len(a), n_in, None)
        if n_in >= 8:
            refined, _ = cv2.findHomography(a[inl], b[inl], 0)
            if refined is not None:
                hom = refined
        resid = np.hypot(*(_apply(hom, a[inl]) - b[inl]).T)
        good = n_in >= s.min_inliers and n_in >= s.min_inlier_share * len(a)
        if good:
            self._vote_still(a, b, hom, inl)
        pick = _sample(s.keep, a[inl], w, h)
        inv = 1.0 / self.scale
        s_inv = np.diag([inv, inv, 1.0])
        h_source = s_inv @ hom @ np.linalg.inv(s_inv)
        return PairMotion(
            ok=bool(good), corners=len(p0), followed=len(a), inliers=n_in, homography=h_source,
            a=a[inl][pick] * inv, b=b[inl][pick] * inv, rms_px=float(np.sqrt(np.mean(resid**2))) * inv,
            compensated_difference=self._difference(prev, cur, hom),
        )

    def _prefer_moving(self, a: np.ndarray, b: np.ndarray, hom: np.ndarray, inl: np.ndarray
                       ) -> tuple[np.ndarray, np.ndarray]:
        """Swap a still consensus (graphics) for a moving, spread-out one."""
        s = self.settings
        w, h = self.size
        if not inl.any() or np.median(np.hypot(*(b[inl] - a[inl]).T)) > s.still_px:
            return hom, inl
        rest = ~inl
        if rest.sum() < s.min_inliers:
            return hom, inl
        other, sub = _fit(a[rest], b[rest], s.ransac_px)
        if other is None or sub.sum() < s.min_inliers:
            return hom, inl
        idx = np.flatnonzero(rest)[sub]
        moved = float(np.median(np.hypot(*(b[idx] - a[idx]).T)))
        spread_out = _box_share(a[idx], w, h) >= 0.3 and _box_share(a[inl], w, h) < 0.15
        if moved >= s.moving_px and (len(idx) > inl.sum() or spread_out):
            mask = np.zeros(len(a), dtype=bool)
            mask[idx] = True
            return other, mask
        return hom, inl

    def _vote_still(self, a: np.ndarray, b: np.ndarray, hom: np.ndarray, inl: np.ndarray) -> None:
        """Count features that stood still while the picture moved."""
        s = self.settings
        predicted = np.hypot(*(_apply(hom, a) - a).T)
        still = (~inl) & (np.hypot(*(b - a).T) < s.still_px) & (predicted > s.moving_px)
        for x, y in a[still]:
            self.votes[int(y) // 8, int(x) // 8] += 1

    def _difference(self, prev: np.ndarray, cur: np.ndarray, hom: np.ndarray) -> float | None:
        """Mean grey difference of ``cur`` and ``prev`` moved by ``hom``, at a
        quarter of the working size, over the overlap and off the graphics."""
        f = 0.25
        size = (max(1, int(prev.shape[1] * f)), max(1, int(prev.shape[0] * f)))
        sp = cv2.resize(prev, size, interpolation=cv2.INTER_AREA)
        sc = cv2.resize(cur, size, interpolation=cv2.INTER_AREA)
        s = np.diag([f, f, 1.0])
        hs = s @ hom @ np.linalg.inv(s)
        warped = cv2.warpPerspective(sp, hs, size, flags=cv2.INTER_LINEAR, borderValue=0)
        valid = cv2.warpPerspective(np.full(sp.shape, 255, np.uint8), hs, size, flags=cv2.INTER_NEAREST) > 0
        valid &= cv2.resize(self.mask, size, interpolation=cv2.INTER_NEAREST) > 0
        if valid.sum() < 0.2 * valid.size:
            return None
        return float(np.mean(np.abs(warped.astype(np.float32) - sc.astype(np.float32))[valid]))

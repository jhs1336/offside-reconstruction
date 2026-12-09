"""Starting homographies for the fit.

The refinement in ``fit`` converges from a homography that is roughly
right. Several independent starts are made and each is refined; the best
refined one wins (see ``calibrator``):

- ``network``: the network's landmarks and the crossings of its lines,
  through the manual-calibration solver, exactly as the semantic detector
  calibrates on its own.
- ``refined``: the same, after each named straight line is refitted to the
  classical points that carry its name, and each landmark on such lines is
  moved to their crossing. Classical lines are sub-pixel; the network's are
  good to a pixel or two.
- ``lines``: a direct linear fit to points *and* lines together, for views
  where fewer than four points are visible but lines are (each line gives
  two equations, as a point does).
- ``circle``: for midfield views, which show the centre circle, the
  halfway line and a touchline but too few points (see
  :func:`circle_hypothesis`).
- ``corrections``: when a user has clicked landmarks or drawn lines to
  correct the result, four or more in all, the homography through them, so
  a fit the user disagrees with entirely can be replaced, not only bent.
"""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

from .. import homography as hg
from ..models import PitchDimensions
from ..pitch_model import DEFAULT_PITCH, landmark_map, straight_line_map
from ..semantic_markings.classes import KEYPOINT_BY_ID, LINE_BY_ID, LINE_IDS, line_pitch_points
from ..semantic_markings.detector import calibrate
from ..semantic_markings.models import SemanticDetection, SemanticKeypoint, SemanticLine
from .evidence import REFERENCE_WIDTH, Evidence
from .fit import Corrections, normalisers

#: Classical points need at least this heatmap value of a class to be
#: refitted as that class.
REFIT_THRESHOLD = 0.3
REFIT_MIN_POINTS = 8
#: RANSAC inlier distance and orientation tolerance for refitting.
REFIT_INLIER_PX = 1.5
REFIT_ORIENTATION_DEG = 15.0
#: A landmark moves to the crossing of its refitted lines only when that is
#: this close to where the network put it.
SNAP_PX = 8.0


@dataclass(frozen=True)
class ImageLine:
    class_id: str
    centre: np.ndarray
    direction: np.ndarray
    #: Extent along ``direction`` from ``centre``.
    lo: float
    hi: float
    count: int

    @property
    def ends(self) -> tuple[tuple[float, float], tuple[float, float]]:
        a, b = self.centre + self.lo * self.direction, self.centre + self.hi * self.direction
        return (float(a[0]), float(a[1])), (float(b[0]), float(b[1]))

    @property
    def homogeneous(self) -> np.ndarray:
        n = np.array([-self.direction[1], self.direction[0]])
        return np.array([n[0], n[1], -float(n @ self.centre)])


def network_hypothesis(detection: SemanticDetection, dims: PitchDimensions = DEFAULT_PITCH) -> np.ndarray | None:
    fit = calibrate(detection, dims, use_lines=True)
    return np.array(fit.homography_pitch_to_image) if fit.status == "ok" else None


def corrections_hypothesis(corrections: Corrections, dims: PitchDimensions = DEFAULT_PITCH) -> np.ndarray | None:
    """The plain homography through the user's clicks, when four or more
    are in general position (as the manual solver requires); with drawn
    lines, through the clicks and lines together (each line counts like a
    point)."""
    if len(corrections) < 4:
        return None
    template = landmark_map(dims)
    if corrections.line_ids:
        from ..line_solver import linear_homography
        from ..models import Correspondence, LineCorrespondence

        known = straight_line_map(dims)
        if any(i not in known for i in corrections.line_ids):
            return None
        points = [Correspondence(landmark_id=i, u=u, v=v, x=template[i].x, z=template[i].z)
                  for i, (u, v) in zip(corrections.landmark_ids, corrections.image)]
        lines = [LineCorrespondence(line_id=i, u1=e[0, 0], v1=e[0, 1], u2=e[1, 0], v2=e[1, 1], x1=known[i].a[0],
                                    z1=known[i].a[1], x2=known[i].b[0], z2=known[i].b[1])
                 for i, e in zip(corrections.line_ids, corrections.line_ends)]
        return linear_homography(points, lines, dims)
    pitch = np.array([(template[i].x, template[i].z) for i in corrections.landmark_ids])
    if not (hg.has_general_position(pitch, 0.5) and hg.has_general_position(corrections.image, 2.0)):
        return None
    h, _ = hg.fit_pitch_to_image(pitch, corrections.image, robust=False, threshold_px=0)
    return h


def _tls(pts: np.ndarray, w: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    centre = (pts * w[:, None]).sum(axis=0) / w.sum()
    rel = pts - centre
    _, vecs = np.linalg.eigh((rel * w[:, None]).T @ rel)
    return centre, vecs[:, -1]


def refit_lines(ev: Evidence, image_width: int, rng: np.random.Generator | None = None) -> dict[str, ImageLine]:
    """Each named straight class refitted to the classical points whose
    strongest name it is: RANSAC on position and direction, then weighted
    total least squares on the inliers."""
    rng = rng or np.random.default_rng(0)
    out: dict[str, ImageLine] = {}
    if not len(ev):
        return out
    inlier = REFIT_INLIER_PX * image_width / REFERENCE_WIDTH
    cos_tol = np.cos(np.radians(REFIT_ORIENTATION_DEG))
    best = np.argmax(ev.probs, axis=1)
    for c, class_id in enumerate(LINE_IDS):
        if LINE_BY_ID[class_id].kind != "straight":
            continue
        sel = np.nonzero((best == c) & (ev.probs[:, c] >= REFIT_THRESHOLD))[0]
        if len(sel) < REFIT_MIN_POINTS:
            continue
        pts, normals, w = ev.points[sel], ev.normals[sel], ev.counts[sel].astype(np.float64)
        # Each point's own normal proposes a line through it.
        tries = rng.choice(len(sel), size=min(len(sel), 48), replace=False)
        scores = []
        for k in tries:
            d = np.abs((pts - pts[k]) @ normals[k])
            agree = np.abs(normals @ normals[k]) >= cos_tol
            scores.append(float(w[(d <= inlier) & agree].sum()))
        k = tries[int(np.argmax(scores))]
        mask = (np.abs((pts - pts[k]) @ normals[k]) <= inlier) & (np.abs(normals @ normals[k]) >= cos_tol)
        for _ in range(2):
            if mask.sum() < REFIT_MIN_POINTS:
                break
            centre, direction = _tls(pts[mask], w[mask])
            normal = np.array([-direction[1], direction[0]])
            mask = (np.abs((pts - centre) @ normal) <= inlier) & (np.abs(normals @ normal) >= cos_tol)
        if mask.sum() < REFIT_MIN_POINTS:
            continue
        t = (pts[mask] - centre) @ direction
        out[class_id] = ImageLine(class_id, centre, direction, float(t.min()), float(t.max()), int(mask.sum()))
    return out


def _cross(a: ImageLine, b: ImageLine) -> np.ndarray | None:
    p = np.cross(a.homogeneous, b.homogeneous)
    if abs(p[2]) < 1e-12:
        return None
    return p[:2] / p[2]


def refined_detection(detection: SemanticDetection, lines: dict[str, ImageLine]) -> SemanticDetection:
    """The detection with straight lines replaced by their classical
    refits and landmarks moved onto them."""
    snap = SNAP_PX * detection.image_width / REFERENCE_WIDTH
    keypoints = []
    for k in detection.keypoints:
        p = np.array([k.u, k.v])
        a, b = KEYPOINT_BY_ID[k.landmark_id].lines
        la, lb = lines.get(a), lines.get(b)
        q = None
        if la is not None and lb is not None:
            q = _cross(la, lb)
        elif la is not None or lb is not None:
            line = la if la is not None else lb
            q = line.centre + ((p - line.centre) @ line.direction) * line.direction
        if q is not None and np.hypot(*(q - p)) <= snap:
            p = q
        keypoints.append(SemanticKeypoint(landmark_id=k.landmark_id, u=float(p[0]), v=float(p[1]),
                                          confidence=k.confidence))
    out_lines = []
    for ln in detection.lines:
        refit = lines.get(ln.class_id)
        if refit is not None:
            ln = SemanticLine(class_id=ln.class_id, kind=ln.kind, marking_id=ln.marking_id, edge=ln.edge,
                              points=list(refit.ends), confidence=ln.confidence)
        out_lines.append(ln)
    return detection.model_copy(update={"keypoints": keypoints, "lines": out_lines})


def refined_hypothesis(detection: SemanticDetection, lines: dict[str, ImageLine],
                       dims: PitchDimensions = DEFAULT_PITCH) -> np.ndarray | None:
    return network_hypothesis(refined_detection(detection, lines), dims)


def dlt(points_image: np.ndarray, points_pitch: np.ndarray, lines_image: np.ndarray, lines_pitch: np.ndarray,
        width: int, height: int, dims: PitchDimensions = DEFAULT_PITCH) -> np.ndarray | None:
    """Pitch-to-image homography from point pairs ``(n, 2)`` and homogeneous
    line pairs ``(m, 3)`` by a normalised direct linear fit. ``None`` when
    the equations do not pin down all eight degrees of freedom."""
    a, b = normalisers(width, height, dims)
    rows = []
    for p, x in zip(points_image, points_pitch):
        u, v, _ = a @ [p[0], p[1], 1.0]
        X = b @ [x[0], x[1], 1.0]
        rows.append(np.concatenate([X, np.zeros(3), -u * X]))
        rows.append(np.concatenate([np.zeros(3), X, -v * X]))
    a_inv_t, b_t = np.linalg.inv(a).T, np.linalg.inv(b).T
    for l_img, l_pitch in zip(lines_image, lines_pitch):
        # Lines map the other way: L ~ H^T l, so (H^T l) x L = 0.
        l = a_inv_t @ l_img
        L = b_t @ l_pitch
        l, L = l / np.linalg.norm(l), L / np.linalg.norm(L)
        # (H^T l)_j = sum_i l_i h_ij, with h row-major: h[3 i + j].
        m = np.zeros((3, 9))
        for j in range(3):
            for i in range(3):
                m[j, 3 * i + j] = l[i]
        rows.append(m[1] * L[2] - m[2] * L[1])
        rows.append(m[2] * L[0] - m[0] * L[2])
        rows.append(m[0] * L[1] - m[1] * L[0])
    if len(rows) < 8:
        return None
    _, sing, vt = np.linalg.svd(np.array(rows))
    if len(sing) < 9:
        sing = np.concatenate([sing, np.zeros(9 - len(sing))])
    # The solution must be the only near-null direction.
    if sing[7] < 1e-6 * sing[0]:
        return None
    hn = vt[-1].reshape(3, 3)
    h = np.linalg.inv(a) @ hn @ b
    return h if np.all(np.isfinite(h)) and abs(np.linalg.det(h)) > 1e-18 else None


def lines_hypothesis(detection: SemanticDetection, lines: dict[str, ImageLine],
                     dims: PitchDimensions = DEFAULT_PITCH) -> np.ndarray | None:
    """Points and refitted (or network) straight lines in one linear fit."""
    template = landmark_map(dims)
    kps = [k for k in refined_detection(detection, lines).keypoints if k.landmark_id in template]
    pi = np.array([(k.u, k.v) for k in kps]).reshape(-1, 2)
    pp = np.array([(template[k.landmark_id].x, template[k.landmark_id].z) for k in kps]).reshape(-1, 2)
    li, lp = [], []
    for ln in detection.lines:
        if ln.kind != "straight":
            continue
        image = lines.get(ln.class_id)
        if image is None:
            (x0, y0), (x1, y1) = ln.points[0], ln.points[-1]
            d = np.array([x1 - x0, y1 - y0])
            if np.hypot(*d) < 1e-6:
                continue
            image = ImageLine(ln.class_id, np.array([x0, y0]), d / np.hypot(*d), 0.0, float(np.hypot(*d)), 0)
        pa, pb = line_pitch_points(LINE_BY_ID[ln.class_id], dims)
        li.append(image.homogeneous)
        lp.append(np.cross([*pa, 1.0], [*pb, 1.0]))
    if len(kps) * 2 + len(li) * 2 < 8:
        return None
    return dlt(pi, pp, np.array(li).reshape(-1, 3), np.array(lp).reshape(-1, 3), detection.image_width,
               detection.image_height, dims)


def fit_conic(points: np.ndarray) -> np.ndarray | None:
    """Symmetric 3x3 matrix ``C`` of the ellipse through image points
    (``x^T C x = 0`` on it, ``x`` homogeneous), or ``None`` when no ellipse
    fits."""
    if len(points) < 6:
        return None
    (cx, cy), (aw, ah), angle = cv2.fitEllipseAMS(points.astype(np.float32))
    if not all(np.isfinite([cx, cy, aw, ah, angle])) or min(aw, ah) <= 1:
        return None
    t = np.radians(angle)
    c, s = np.cos(t), np.sin(t)
    # The unit circle maps onto the ellipse by x = M u.
    m = np.array([[c * aw / 2, -s * ah / 2, cx], [s * aw / 2, c * ah / 2, cy], [0.0, 0.0, 1.0]])
    m_inv = np.linalg.inv(m)
    conic = m_inv.T @ np.diag([1.0, 1.0, -1.0]) @ m_inv
    return conic / np.abs(conic).max()


def line_conic(line: np.ndarray, conic: np.ndarray) -> list[np.ndarray]:
    """Image points where the homogeneous ``line`` meets ``conic``."""
    norm = float(np.hypot(line[0], line[1]))
    if norm < 1e-12:
        return []
    n = line[:2] / norm
    p0 = -line[2] / norm * n  # the line's point nearest the origin
    d = np.array([-n[1], n[0]])
    a, b = np.append(p0, 1.0), np.append(d, 0.0)
    qa, qb, qc = b @ conic @ b, 2 * (a @ conic @ b), a @ conic @ a
    disc = qb * qb - 4 * qa * qc
    if abs(qa) < 1e-15 or disc < 0:
        return []
    return [p0 + (-qb + sign * np.sqrt(disc)) / (2 * qa) * d for sign in (-1.0, 1.0)]


def _homogeneous_line(image: ImageLine | None, line: SemanticLine | None) -> np.ndarray | None:
    if image is not None:
        return image.homogeneous
    if line is None:
        return None
    a, b = np.array(line.points[0]), np.array(line.points[-1])
    if np.hypot(*(b - a)) < 1e-6:
        return None
    return np.cross([*a, 1.0], [*b, 1.0])


def _circle_conic(detection: SemanticDetection, ev: Evidence) -> np.ndarray | None:
    """The centre circle's image: from classical points named as it, else
    from the network's own ellipse."""
    c = LINE_IDS.index("centre_circle")
    if len(ev):
        on = (np.argmax(ev.probs, axis=1) == c) & (ev.probs[:, c] >= REFIT_THRESHOLD)
        if on.sum() >= 20:
            return fit_conic(ev.points[on])
    for ln in detection.lines:
        if ln.class_id == "centre_circle":
            return fit_conic(np.asarray(ln.points))
    return None


def circle_hypothesis(detection: SemanticDetection, ev: Evidence, lines: dict[str, ImageLine],
                      dims: PitchDimensions = DEFAULT_PITCH) -> np.ndarray | None:
    """Homography from the centre circle, the halfway line and a touchline.

    Pole and polar are preserved by homographies, which gives the points a
    midfield view lacks:

    1. The halfway line crosses the circle's image at the images of the
       circle's top and bottom points.
    2. With the touchline's crossing, that makes three points of known
       position on the halfway line, which fixes where every other point of
       it goes, in particular the image ``c`` of the centre spot.
    3. The polar of ``c`` with respect to the circle's image is the image of
       the line at infinity (the polar of a circle's centre). It meets the
       halfway line at the vanishing point of the halfway direction.
    4. The tangents from that vanishing point touch the circle's image at
       the images of the circle's left and right points.

    The five points give a homography. ``None`` when a piece is missing.
    """
    by_id = {ln.class_id: ln for ln in detection.lines}
    conic = _circle_conic(detection, ev)
    halfway = _homogeneous_line(lines.get("halfway_line"), by_id.get("halfway_line"))
    if conic is None or halfway is None:
        return None
    crossings = line_conic(halfway, conic)
    if len(crossings) != 2:
        return None
    mid, cz, r = dims.length / 2, dims.width / 2, dims.centre_circle_radius
    for touch, z_touch in (("touchline_top", 0.0), ("touchline_bottom", dims.width)):
        touchline = _homogeneous_line(lines.get(touch), by_id.get(touch))
        if touchline is None:
            continue
        t = np.cross(halfway, touchline)
        if abs(t[2]) < 1e-12:
            continue
        t = t[:2] / t[2]
        # The circle crossing nearer the touchline is on its side.
        near, far = sorted(crossings, key=lambda p: float(np.hypot(*(p - t))))
        z_near, z_far = (cz - r, cz + r) if z_touch == 0.0 else (cz + r, cz - r)
        direction = (far - near) / max(float(np.hypot(*(far - near))), 1e-12)
        s = [float((p - t) @ direction) for p in (t, near, far)]
        # The 1D homography along the halfway line, z = (a s + b) / (c s + 1).
        m = np.array([[si, 1.0, -zi * si] for si, zi in zip(s, (z_touch, z_near, z_far))])
        try:
            a_, b_, c_ = np.linalg.solve(m, [z_touch, z_near, z_far])
        except np.linalg.LinAlgError:
            continue
        if abs(a_ - c_ * cz) < 1e-12:
            continue
        centre = t + direction * ((cz - b_) / (a_ - c_ * cz))
        vanishing = np.cross(halfway, conic @ np.append(centre, 1.0))
        sides = line_conic(conic @ vanishing, conic)
        if len(sides) != 2:
            continue
        pitch = np.array([(mid, z_touch), (mid, z_near), (mid, z_far), (mid - r, cz), (mid + r, cz)])
        # Which tangent point is the circle's left one: the assignment that
        # does not mirror the pitch.
        for left, right in ((sides[0], sides[1]), (sides[1], sides[0])):
            image = np.array([t, near, far, left, right])
            h, _ = cv2.findHomography(pitch.reshape(-1, 1, 2), image.reshape(-1, 1, 2), 0)
            if h is None or not np.all(np.isfinite(h)):
                continue
            depth = np.column_stack([pitch, np.ones(len(pitch))]) @ h[2]
            if np.all(depth > 0) or np.all(depth < 0):
                h = h / np.mean(depth)
                if np.linalg.det(h) > 0:
                    return h
    return None

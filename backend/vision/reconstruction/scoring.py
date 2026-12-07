"""How well a placed body agrees with the frame it came from.

Two checks need no 3D truth:

- **Landmarks:** the body's keypoints, projected into the frame through the
  calibrated camera (lens included), against the 2D pose model's
  landmarks, in pixels and as a share of the person's box height (as
  docs/experiments/pose-2d.md reports the 2D models). Landmarks given to
  the model as clicks are reported apart: the model was told them, so
  agreeing with them shows less.
- **Silhouette:** the mesh drawn into the frame against the person's
  refined mask, as intersection over union. Pixels of people nearer the
  camera are left out of both: there the mask cannot show the person, and
  the mesh is not wrong to cover them.

The 2D landmarks are a model's, not truth; the hand-labelled players
(``pose.labels``) are scored separately (``evaluation``).
"""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

from backend.vision.calibration.camera_model.camera import Camera
from backend.vision.pose.landmarks import LANDMARKS

from .models import LandmarkError, Reprojection

#: The mesh is drawn in the box grown by this share of its height on each side.
SILHOUETTE_MARGIN = 0.3
#: Sub-pixel bits for ``cv2.fillPoly``.
_SHIFT = 2


@dataclass(frozen=True)
class LandmarkErrors:
    #: Per canonical landmark: error in pixels, NaN where not compared.
    error_px: np.ndarray
    #: Per canonical landmark: given to the model as a click.
    clicked: np.ndarray
    box_height: float

    def summary(self, which: str = "all") -> tuple[int, float | None]:
        ok = np.isfinite(self.error_px)
        if which == "clicked":
            ok &= self.clicked
        elif which == "unclicked":
            ok &= ~self.clicked
        n = int(ok.sum())
        return n, (float(np.median(self.error_px[ok])) if n else None)


def project(camera: Camera, world: np.ndarray) -> np.ndarray:
    """World points to frame pixels (lens included); NaN behind the camera."""
    return camera.project(np.asarray(world, np.float64).reshape(-1, 3))[0]


def landmark_errors(projected: np.ndarray, landmarks: np.ndarray | None, box_height: float,
                    min_confidence: float, clicked: set[str]) -> LandmarkErrors:
    """``projected`` and ``landmarks`` are canonical ``(26, 2)`` and
    ``(26, 3)`` in frame pixels; landmarks below ``min_confidence`` are not
    compared."""
    err = np.full(len(LANDMARKS), np.nan)
    if landmarks is not None:
        lm = np.asarray(landmarks, np.float64)
        ok = np.isfinite(lm[:, 0]) & (lm[:, 2] >= min_confidence) & np.isfinite(projected[:, 0])
        err[ok] = np.linalg.norm(projected[ok] - lm[ok, :2], axis=1)
    return LandmarkErrors(err, np.array([n in clicked for n in LANDMARKS]), float(box_height))


def reprojection_report(errors: LandmarkErrors, box_height: float) -> Reprojection:
    """The stored summary of ``errors`` (median, clicked apart, per landmark)."""
    n, med = errors.summary()
    nu, medu = errors.summary("unclicked")
    return Reprojection(
        count=n, median_px=None if med is None else round(med, 2),
        median_fraction=None if med is None else round(med / box_height, 4),
        unclicked_count=nu, unclicked_median_px=None if medu is None else round(medu, 2),
        errors=[LandmarkError(name=name, error_px=round(float(e), 2), clicked=bool(c))
                for name, e, c in zip(LANDMARKS, errors.error_px, errors.clicked) if np.isfinite(e)])


def silhouette(camera: Camera, vertices: np.ndarray, faces: np.ndarray, box, shape: tuple[int, int]) -> tuple[np.ndarray, tuple[int, int]]:
    """The mesh drawn into the frame, within the grown box: a boolean
    window and its top-left corner ``(x, y)``."""
    h, w = shape
    x0, y0, x1, y1 = box
    m = SILHOUETTE_MARGIN * (y1 - y0)
    wx0, wy0 = max(0, int(x0 - m)), max(0, int(y0 - m))
    wx1, wy1 = min(w, int(np.ceil(x1 + m))), min(h, int(np.ceil(y1 + m)))
    canvas = np.zeros((max(1, wy1 - wy0), max(1, wx1 - wx0)), np.uint8)
    pixels = project(camera, vertices)
    tri = pixels[np.asarray(faces)]
    tri = tri[np.isfinite(tri).all(axis=(1, 2))]
    # One triangle at a time: ``cv2.fillPoly`` given many polygons fills by
    # parity, so overlapping triangles (a closed mesh's front and back)
    # would cancel. About 20 ms for an 18k-face body.
    for pts in np.round((tri - [wx0, wy0]) * (1 << _SHIFT)).astype(np.int32):
        cv2.fillConvexPoly(canvas, pts, 1, lineType=cv2.LINE_8, shift=_SHIFT)
    return canvas.astype(bool), (wx0, wy0)


def silhouette_iou(drawn: np.ndarray, origin: tuple[int, int], mask: np.ndarray,
                   occluders: np.ndarray | None) -> float | None:
    """IoU of the drawn mesh and the person's mask inside the window, the
    occluders' pixels left out; ``None`` when both are empty there."""
    x, y = origin
    h, w = drawn.shape
    m = mask[y:y + h, x:x + w].astype(bool)
    keep = np.ones_like(m) if occluders is None else ~occluders[y:y + h, x:x + w].astype(bool)
    union = int(((drawn | m) & keep).sum())
    if union == 0:
        return None
    return int((drawn & m & keep).sum()) / union

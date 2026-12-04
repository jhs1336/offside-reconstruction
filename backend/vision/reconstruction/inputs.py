"""What a body model is given for each person: the frame without lens
distortion, the person's box, a refined mask, and their 2D landmarks.

**Lens.** Body models assume a pinhole camera. The calibration's lens bends
the frame (``hybrid_calibration.lens``, a division model about the frame
centre), so the frame is resampled to the pinhole image of the same camera
(same size, focal length and centre), and every box, mask and landmark is
moved with it. Output from the model then projects with ``K`` alone; the
lens is put back when projecting into the original frame
(``Camera.project``).

**Masks.** The detector's instance masks can both claim the pixels where
two people overlap. A person's mask is refined by removing the pixels of
everyone nearer the camera (lower feet in the frame: a larger box bottom)
and anything outside the box grown by a tenth of its height. What is left
is what the frame shows of them: the model then is not told a defender's
leg in front is the attacker's.
"""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

from backend.vision.calibration.camera_model.camera import Camera
from backend.vision.calibration.hybrid_calibration.lens import distort, undistort

#: The box is grown by this share of its height before cropping the mask.
MASK_BOX_MARGIN = 0.1
#: A refined mask with fewer pixels than this is dropped (no mask is better
#: than a few stray pixels).
MIN_MASK_PIXELS = 20


@dataclass(frozen=True)
class PinholeFrame:
    """The frame resampled without lens distortion, and how to move points into it."""

    image: np.ndarray
    #: ``None``: no calibration, the frame is taken as a pinhole image.
    camera: Camera | None
    #: ``remap`` maps (float32), ``None`` when the lens is already a pinhole.
    maps: tuple[np.ndarray, np.ndarray] | None

    def points(self, points: np.ndarray) -> np.ndarray:
        points = np.asarray(points, np.float64).reshape(-1, 2)
        if self.maps is None:
            return points.copy()
        return undistort(points, self.camera.lens_k, self.camera.width, self.camera.height)

    def box(self, box: tuple[float, float, float, float]) -> np.ndarray:
        """The box around the undistorted outline of ``box`` (its edges are curves)."""
        x0, y0, x1, y1 = box
        t = np.linspace(0, 1, 9)
        outline = np.concatenate([
            np.column_stack([x0 + (x1 - x0) * t, np.full_like(t, y0)]),
            np.column_stack([x0 + (x1 - x0) * t, np.full_like(t, y1)]),
            np.column_stack([np.full_like(t, x0), y0 + (y1 - y0) * t]),
            np.column_stack([np.full_like(t, x1), y0 + (y1 - y0) * t]),
        ])
        p = self.points(outline)
        return np.array([p[:, 0].min(), p[:, 1].min(), p[:, 0].max(), p[:, 1].max()])

    def mask(self, mask: np.ndarray) -> np.ndarray:
        if self.maps is None:
            return mask.astype(bool)
        out = cv2.remap(mask.astype(np.uint8), self.maps[0], self.maps[1], cv2.INTER_NEAREST,
                        borderMode=cv2.BORDER_CONSTANT, borderValue=0)
        return out.astype(bool)


def pinhole_frame(image: np.ndarray, camera: Camera) -> PinholeFrame:
    """``image`` resampled to the camera's pinhole image (bilinear)."""
    if abs(camera.lens_k) < 1e-12:
        return PinholeFrame(image, camera, None)
    h, w = image.shape[:2]
    if (w, h) != (camera.width, camera.height):
        raise ValueError(f"The frame is {w}x{h}, the camera {camera.width}x{camera.height}.")
    u, v = np.meshgrid(np.arange(w, dtype=np.float64), np.arange(h, dtype=np.float64))
    # Each pinhole pixel takes its colour from where the lens put it.
    source = distort(np.column_stack([u.ravel(), v.ravel()]), camera.lens_k, w, h)
    map_x = source[:, 0].reshape(h, w).astype(np.float32)
    map_y = source[:, 1].reshape(h, w).astype(np.float32)
    out = cv2.remap(image, map_x, map_y, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    return PinholeFrame(out, camera, (map_x, map_y))


def refine_masks(boxes: np.ndarray, masks: list[np.ndarray | None]) -> list[np.ndarray | None]:
    """Each person's mask without the pixels of people nearer the camera
    (larger box bottom) and outside their grown box (see the module
    docstring). ``None`` stays ``None``; a mask left too small becomes
    ``None``."""
    boxes = np.asarray(boxes, np.float64).reshape(-1, 4)
    out: list[np.ndarray | None] = []
    for i, mask in enumerate(masks):
        if mask is None:
            out.append(None)
            continue
        refined = mask.astype(bool).copy()
        for j, other in enumerate(masks):
            if j != i and other is not None and boxes[j, 3] > boxes[i, 3]:
                refined &= ~other.astype(bool)
        x0, y0, x1, y1 = boxes[i]
        margin = MASK_BOX_MARGIN * (y1 - y0)
        h, w = refined.shape
        keep = np.zeros_like(refined)
        keep[max(0, int(y0 - margin)):min(h, int(np.ceil(y1 + margin)) + 1),
             max(0, int(x0 - margin)):min(w, int(np.ceil(x1 + margin)) + 1)] = True
        refined &= keep
        out.append(refined if int(refined.sum()) >= MIN_MASK_PIXELS else None)
    return out

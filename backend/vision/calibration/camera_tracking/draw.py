"""The pitch drawn through a tracked frame's camera, for checking by eye."""

from __future__ import annotations

import cv2
import numpy as np

from ..camera_model.solve import projected_goal_frames
from ..models import PitchDimensions, ProjectedLandmark, ProjectedMarking
from ..pitch_model import DEFAULT_PITCH
from .models import CameraTrack, TrackedFrame, camera_at

#: Colours (BGR) by how the frame's camera was found.
COLOURS = {
    "keyframe": (60, 220, 255),
    "tracked": (80, 255, 80),
    "extrapolated": (255, 200, 60),
    "interpolated": (60, 120, 255),
}


def frame_overlay(track: CameraTrack, frame: TrackedFrame, dims: PitchDimensions | None = None
                  ) -> tuple[list[ProjectedMarking], list[ProjectedLandmark], list[ProjectedMarking]]:
    """Template markings, landmarks in view and goal frames, through the
    frame's camera (lens included)."""
    from ..hybrid_calibration.calibrator import project_template

    d = dims or track.dimensions or DEFAULT_PITCH
    cam = camera_at(track, frame)
    markings, landmarks = project_template(cam.ground_homography(), cam.lens_k, cam.width, cam.height, d)
    return markings, landmarks, projected_goal_frames(cam, d)


def draw(bgr: np.ndarray, track: CameraTrack, frame: TrackedFrame, label: bool = True) -> np.ndarray:
    """``bgr`` (the frame's image) with the pitch drawn through its camera."""
    out = bgr.copy()
    colour = COLOURS.get(frame.source, (255, 255, 255))
    markings, _, goals = frame_overlay(track, frame)
    for m in markings + goals:
        for line in m.polylines:
            pts = np.round(np.array(line) * 4).astype(np.int32)
            cv2.polylines(out, [pts], False, colour, 1, cv2.LINE_AA, shift=2)
    if label:
        text = (f"{frame.index} {frame.source}  f={frame.focal_px:.0f}px  fov={frame.fov_deg[0]:.1f}  "
                f"pan={frame.pan_deg:.1f}  tilt={frame.tilt_deg:.1f}")
        cv2.putText(out, text, (10, out.shape[0] - 12), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 3, cv2.LINE_AA)
        cv2.putText(out, text, (10, out.shape[0] - 12), cv2.FONT_HERSHEY_SIMPLEX, 0.5, colour, 1, cv2.LINE_AA)
    return out

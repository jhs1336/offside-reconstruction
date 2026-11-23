"""The full camera behind a calibrated frame: ``p ~ K [R | t] P``.

The calibrations of ``hybrid_calibration`` and of the manual tool map the
ground plane (a homography, plus a lens coefficient for the automatic one).
This package recovers the camera that produced the view, so points above
the ground (a player's head, the crossbar) can be projected too, in six
steps (see ``solve``):

1. the ground homography, from either calibration;
2. a first estimate of the intrinsics (``intrinsics``): square pixels, no
   skew and a centred principal point are assumed, and the focal length is
   estimated from the homography, the goal posts, or a broadcast prior;
3. the pose, from the homography decomposed with that estimate (``pose``);
4. refinement with the goal posts and crossbars, which stand above the
   ground (``goal_frame``), and
5. a joint fit of focal length, pose, lens and pitch size minimising
   reprojection error over every piece of evidence (``refine``);
6. the uncertainty of every parameter and of where points on and above the
   pitch land in the image, what the frame measured and what was assumed,
   and a rating (``quality``).

One planar view from an unknown camera does not determine every
parameter: a long lens shows the pitch with little perspective, and then
the focal length and the camera's distance trade off. The model says so
(``CameraModel.focal_source``) rather than hiding it, and reports the
uncertainty that matters downstream: where a 1.8 m vertical lands.
World axes are those of the 3D scene (``camera``).
"""

from .camera import Camera, look_at
from .goal_frame import GOAL_HEIGHT_M, goal_segments, landmark_3d_map, landmarks_3d
from .intrinsics import FocalPrior, focal_candidates, focal_from_homography
from .models import CameraModel, camera_of
from .pose import decompose
from .quality import QualityRules
from .refine import CameraPrior, CameraSettings, Click, landmark_world
from .solve import camera_for_hybrid, camera_for_points

__all__ = [
    "GOAL_HEIGHT_M",
    "Camera",
    "CameraModel",
    "CameraPrior",
    "CameraSettings",
    "Click",
    "FocalPrior",
    "QualityRules",
    "camera_for_hybrid",
    "camera_for_points",
    "camera_of",
    "decompose",
    "focal_candidates",
    "focal_from_homography",
    "goal_segments",
    "landmark_3d_map",
    "landmark_world",
    "landmarks_3d",
    "look_at",
]

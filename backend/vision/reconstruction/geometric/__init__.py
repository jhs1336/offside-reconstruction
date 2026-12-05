"""Approach B, geometry first: the person's 2D landmarks fitted as a 3D
skeleton to the calibrated camera, the pitch and approximate human
proportions, over the incident frame and its neighbours.

The aim is body landmarks in the right world positions, even where the
result looks less like a person. The steps:

1. **2D landmarks** of the incident frame (``pose_landmarks.json``) and of
   the neighbouring frames along the person's track
   (``player_track_poses.json``), each frame with its own camera (the
   calibration, the camera track).
2. **Feet to the ground position**: the feet's horizontal centre is held
   at the person's ground position (``ground_positions``, or the user's
   placement), within its covariance; a foot known to be planted is on
   the pitch; one known to be airborne is at its height.
3. **First skeleton** (``initial``): standing where they stand, facing the
   way the torso's landmarks say, each seen joint put on its camera ray at
   its bone's template length from its parent.
4. **The fit** (``problem``, ``solve``): ``E = w_r E_reprojection + w_b
   E_bone + w_g E_ground + w_p E_pose + w_t E_temporal`` minimised over
   every frame's joints, the stature and the bone lengths.
5. **Uncertainty kept**: other solutions that fit nearly as well (a limb
   flipped in depth, the 2D's left and right swapped) are kept with their
   energies, and every joint has a Laplace spread and an ambiguity.

Depth is the weak point and the constraints do not remove it: see
``solve`` for what decides it. The mannequin (``mannequin``) draws the
joints that were not measured, or are ambiguous, as thin wires.
"""

from .problem import FrameObservation, GeometricSettings, GroundEvidence, PersonWindow, Weights
from .frame import GeometricResult, reconstruct

__all__ = ["FrameObservation", "GeometricResult", "GeometricSettings", "GroundEvidence", "PersonWindow", "Weights",
           "reconstruct"]

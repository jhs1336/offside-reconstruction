"""3D human body reconstruction of the incident frame's people.

Two aims pull apart here: a body that looks like a real person in the right
pose, and a body that agrees exactly with the footage and the calibrated
pitch. The reconstruction styles are kept side by side so they can be
compared:

- ``appearance`` (approach A, ``appearance``): SAM 3D Body's mesh for each
  person, prompted with their 2D landmarks and mask, placed on the pitch
  through the calibration.
- ``geometric`` (approach B, ``geometric``): each person's 2D landmarks
  fitted as a 3D skeleton to the calibrated camera, the pitch, human
  proportions and neighbouring frames, with its uncertainty kept.
- ``hybrid`` (approach C, ``hybrid``): approach A's mesh fitted to the
  geometry; ``temporal`` fits it over neighbouring frames.

Every approach's people are then summarised the same way (``summary``):
method, ground position, scale, orientation, each landmark's confidence
(``confidence``: seen, behind the own body or another person, outside the
frame) and a quality score; each mesh vertex carries its part's
confidence (``parts``).

Shared parts: ``inputs`` (lens-free frame, refined masks), ``prompts``,
``placement`` (camera frame to pitch), ``scoring`` (reprojection,
silhouette), ``glb`` (the meshes as glTF), ``mhr`` (the body model's
keypoints), ``models`` (the stored result).
"""

"""3D human body reconstruction of the incident frame's people.

Two aims pull apart here: a body that looks like a real person in the right
pose, and a body that agrees exactly with the footage and the calibrated
pitch. The reconstruction styles are kept side by side so they can be
compared:

- ``appearance`` (approach A, ``appearance``): SAM 3D Body's mesh for each
  person, prompted with their 2D landmarks and mask, placed on the pitch
  through the calibration.

Shared parts: ``inputs`` (lens-free frame, refined masks), ``prompts``,
``placement`` (camera frame to pitch), ``scoring`` (reprojection,
silhouette), ``glb`` (the meshes as glTF), ``mhr`` (the body model's
keypoints), ``models`` (the stored result).
"""

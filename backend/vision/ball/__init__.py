"""The ball: detection and tracking.

- ``heatmap``: the ball-only network (``HeatmapBallDetector``), the app's
  ball detector; ``train``: its training;
- ``detector``: the ``BallDetector`` interface, and an RF-DETR network's
  ball class (``RFDetrBallDetector``), optionally on tiles;
- ``path``: the app's tracker, the best path through the candidates over the
  whole clip (with ``kalman``, a motion filter with the camera's motion taken
  out), labelling every point detected or interpolated;
- ``tracker``, ``flow``: the frame-by-frame tracker it replaced, with optical
  flow, kept to compare with;
- ``pipeline``: detector and tracker over video frames, giving a
  ``BallTrack`` (``models``);
- ``metrics``: scoring by centre distance.

Measured in docs/experiments/ball-detection.md and ball-tracking.md.
"""

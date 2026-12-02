"""The ball: detection and tracking.

- ``heatmap``: the ball-only network (``HeatmapBallDetector``), the app's
  ball detector; ``train``: its training;
- ``detector``: the ``BallDetector`` interface, and an RF-DETR network's
  ball class (``RFDetrBallDetector``), optionally on tiles;
- ``kalman``, ``flow``, ``tracker``: following the ball from frame to frame
  (motion filter with the camera's motion taken out, optical flow,
  association, smoothing), labelling every point detected, flow,
  interpolated or predicted;
- ``pipeline``: detector and tracker over video frames, giving a
  ``BallTrack`` (``models``);
- ``metrics``: scoring by centre distance.

Measured in docs/experiments/ball-detection.md and ball-tracking.md.
"""

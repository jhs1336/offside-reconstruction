"""Which image line is which pitch line, from geometry.

The semantic network names markings by appearance. This package names them
by the pitch's geometry, so the calibration has a second, independent way
to establish correspondences, and can calibrate where the network's names
are missing or wrong:

- ``lines``: classical segments merged into lines and grouped into the
  pitch's two directions by vanishing point (parallelism);
- ``matcher``: named homography hypotheses from the known spacings of
  parallel markings, their lengths and where they meet, goal locations,
  clicked landmarks and the camera position from other frames, checked for
  a plausible camera and scored on the evidence without names;
- ``symmetry``: the pitch's end-for-end symmetry, renaming a detection to
  its twin, and choosing the end from other frames of the same camera.

``hybrid_calibration`` uses the matcher's hypotheses as extra starting
points, and on its own when the network names too little to start from.
"""

from .lines import ImageLine, families, merge_lines
from .matcher import Anchors, Hypothesis, hypotheses, match_lines, support_score
from .symmetry import choose_end, turned, turned_detection, turned_evidence, turned_homography

__all__ = [
    "Anchors",
    "Hypothesis",
    "ImageLine",
    "choose_end",
    "families",
    "hypotheses",
    "match_lines",
    "merge_lines",
    "support_score",
    "turned",
    "turned_detection",
    "turned_evidence",
    "turned_homography",
]

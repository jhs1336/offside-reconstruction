"""Reconstruction over consecutive frames: a person's 3D body made
consistent along their track instead of from one frame.

Every method starts from the same inputs per frame along the person's
track (``sequence``: camera, box, 2D landmarks, tracked ground evidence)
and gives the same output (``sequence.BodySequence``: world landmarks per
frame), so they can be compared on the same measures (``metrics``):

- **per frame** (the baseline): SAM 3D Body in each frame on its own,
  placed by approach A's contact, or fitted by approach C, frame by frame;
- **smoothed** (``smoothing``; SAM-Body4D's recipe): the per-frame
  estimates with their shape locked to the sequence's mean, their joint
  angles and orientation smoothed over time, one size per person and the
  depth along the camera ray smoothed (``placement``);
- **temporal fit** (``fit``): approach C over the whole sequence, one size
  per person, with the landmarks' acceleration and planted feet's sliding
  as energy terms.

``methods`` runs each of them. The evaluation is
``backend.vision.evaluation.temporal_body_benchmark``.
"""

from .fit import SequenceStart, TemporalSettings, fit_sequences
from .placement import PlacementSettings, place_sequence
from .sequence import BodySequence, FrameInput, PersonSequence
from .smoothing import SmoothingSettings

__all__ = ["BodySequence", "FrameInput", "PersonSequence", "PlacementSettings", "SequenceStart",
           "SmoothingSettings", "TemporalSettings", "fit_sequences", "place_sequence"]

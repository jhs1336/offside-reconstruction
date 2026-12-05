"""Approach C, hybrid: approach A's realistic mesh, corrected by approach
B's geometry.

Approach A (``appearance``) gives a body that looks like a person, but its
size, place and lean are what one crop and a size prior suggest. Approach B
(``geometric``) puts landmarks where the camera, the pitch and human
proportions say, and looks like a mannequin. C keeps A's body (its shape,
proportions and, mostly, its pose) and fits where it is:

1. **Body** (A's steps 1-3): SAM 3D Body's MHR mesh, prompted with the 2D
   landmarks and the mask.
2. **Start** (A's ``contact`` placement): into pitch axes through the
   calibration, scaled along the camera's rays until the lowest point
   touches the pitch.
3. **The body's parts** (``fit``): its root (the hips' middle, the pivot of
   every change), its feet (the vertices near each foot's ankle, heel and
   toes) and its landmarks (MHR70 as the canonical landmarks).
4. **The fit** (``fit``): the whole body moved, scaled and turned, and its
   joints' rotations changed a little, to meet the 2D landmarks through
   the calibrated camera, the ground (the lower foot on the pitch, a
   planted foot on it, the feet's centre at the person's ground position),
   a stature prior, an upright trunk, and the model's own pose as the
   prior. Shape and proportions are never changed.
5. **What moved, and how surely** (``frame``): the start (A) and the fit
   side by side, the corrections (place, size, facing, lean, pose), and
   the Laplace spread of the height and the body's place.

The aim: A's visual quality, with the global position and scale as right
as the evidence allows. Where the evidence is thin (no 2D landmarks, no
ground position), the fit moves little and says so.
"""

from .fit import FitTarget, HybridSettings, Start, Weights, fit
from .frame import HybridResult, reconstruct

__all__ = ["FitTarget", "HybridResult", "HybridSettings", "Start", "Weights", "fit", "reconstruct"]

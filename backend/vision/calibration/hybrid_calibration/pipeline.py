"""From both detectors' outputs to one checked calibration.

``fit_frame`` takes what the classical and the semantic detector produced
for a frame (named evidence and the semantic detection), refines every
starting homography from ``hypotheses`` through the first, widest round of
``fit.refine``, carries the one that the most evidence agrees with through
the remaining rounds, and assesses it with ``verify``.
Running the detectors themselves is ``calibrator``'s job, so experiments
can feed cached detector outputs through exactly this code.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from ..models import PitchDimensions
from ..pitch_model import DEFAULT_PITCH, landmark_map
from ..semantic_markings.models import SemanticDetection
from .evidence import REFERENCE_WIDTH, Evidence
from .fit import FitResult, FitSettings, refine
from .hypotheses import circle_hypothesis, lines_hypothesis, network_hypothesis, refined_hypothesis, refit_lines
from .template import project, to_pitch
from .verify import AGREE_PX, CHECK_CONFIDENCE, CONTRADICT_PX, SUPPORT_PX, Assessment, assess

HYPOTHESES = ("network", "refined", "lines", "circle")
#: Score weights: a network landmark on the projection is worth this many
#: supporting points, and a confident one far from it costs this many.
KEYPOINT_BONUS = 5.0
KEYPOINT_PENALTY = 10.0


@dataclass(frozen=True)
class HybridSettings:
    fit: FitSettings = field(default_factory=FitSettings)
    hypotheses: tuple[str, ...] = HYPOTHESES


@dataclass
class Candidate:
    hypothesis: str
    result: FitResult
    score: float


@dataclass
class FrameFit:
    """The chosen fit, its assessment, and every candidate's score."""

    candidate: Candidate
    assessment: Assessment
    scores: dict[str, float]


def score(result: FitResult, detection: SemanticDetection) -> float:
    """Supporting evidence points, plus a bonus per network landmark on the
    projection and a penalty per confident one far from it."""
    w = result.width
    a = result.assignment
    support = int(((a.classes >= 0) & (a.distances <= SUPPORT_PX * w / REFERENCE_WIDTH)).sum())
    template = landmark_map(result.dimensions)
    kps = [k for k in detection.keypoints if k.landmark_id in template]
    if not kps:
        return float(support)
    proj, front = result.to_image(np.array([(template[k.landmark_id].x, template[k.landmark_id].z) for k in kps]))
    err = np.where(front, np.hypot(*(proj - np.array([(k.u, k.v) for k in kps])).T), np.inf)
    confident = np.array([k.confidence >= CHECK_CONFIDENCE for k in kps])
    agree = int((err <= AGREE_PX * w / REFERENCE_WIDTH).sum())
    contradict = int(((err > CONTRADICT_PX * w / REFERENCE_WIDTH) & confident).sum())
    return support + KEYPOINT_BONUS * agree - KEYPOINT_PENALTY * contradict


def _same(h1: np.ndarray, h2: np.ndarray, width: int, height: int, tol_px: float) -> bool:
    """True when two homographies put the frame's pitch in the same place."""
    corners = np.array([[0.1, 0.1], [0.9, 0.1], [0.1, 0.9], [0.9, 0.9], [0.5, 0.5]]) * [width, height]
    pitch, ok = to_pitch(h1, corners)
    back, front = project(h2, pitch)
    return bool(np.all(ok) and np.all(front) and np.all(np.hypot(*(back - corners).T) <= tol_px))


def starts(detection: SemanticDetection, ev: Evidence, settings: HybridSettings = HybridSettings(),
           dims: PitchDimensions = DEFAULT_PITCH) -> dict[str, np.ndarray]:
    """Distinct starting homographies by hypothesis name."""
    lines = refit_lines(ev, detection.image_width)
    makers = {
        "network": lambda: network_hypothesis(detection, dims),
        "refined": lambda: refined_hypothesis(detection, lines, dims),
        "lines": lambda: lines_hypothesis(detection, lines, dims),
        "circle": lambda: circle_hypothesis(detection, ev, lines, dims),
    }
    out: dict[str, np.ndarray] = {}
    for name in settings.hypotheses:
        h = makers[name]()
        if h is None:
            continue
        if any(_same(h, other, detection.image_width, detection.image_height, 2.0) for other in out.values()):
            continue
        out[name] = h
    return out


def fit_frame(detection: SemanticDetection, ev: Evidence, field: np.ndarray | None = None,
              settings: HybridSettings = HybridSettings(), dims: PitchDimensions = DEFAULT_PITCH) -> FrameFit | None:
    """Refine every start through the first round, carry the best scoring
    one through the remaining rounds, and assess it. ``None`` when no start
    can be made or refined."""
    gates = settings.fit.gates_px
    candidates = []
    for name, h0 in starts(detection, ev, settings, dims).items():
        result = refine(h0, ev, detection, settings.fit, dims, gates=gates[:1])
        if result is not None:
            candidates.append(Candidate(name, result, score(result, detection)))
    if not candidates:
        return None
    scores = {c.hypothesis: c.score for c in candidates}
    for c in sorted(candidates, key=lambda c: -c.score):
        r = c.result
        if len(gates) > 1:
            r = refine(r.homography, ev, detection, settings.fit, dims, k0=r.k, size0=r.layout.size_change(r.x),
                       gates=gates[1:])
        if r is not None:
            best = Candidate(c.hypothesis, r, score(r, detection))
            scores[c.hypothesis] = best.score
            return FrameFit(best, assess(r, detection, field), scores)
    return None

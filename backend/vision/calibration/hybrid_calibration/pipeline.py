"""From both detectors' outputs to one checked calibration.

``fit_frame`` takes what the classical and the semantic detector produced
for a frame (named evidence and the semantic detection), refines every
starting homography from ``hypotheses`` through the first, widest round of
``fit.refine``, carries the one that the most evidence agrees with through
the remaining rounds, and assesses it with ``verify``.
Running the detectors themselves is ``calibrator``'s job, so experiments
can feed cached detector outputs through exactly this code.

With user corrections (see ``fit.Corrections``), every start is refined
with the clicks as constraints, a start through the clicks themselves is
added, and the start whose fit lands on the most clicks wins before the
evidence score is compared.

With the classical segments, the geometric matcher (``correspondence``)
can add starts that name the lines by the pitch's geometry instead of the
network's names, anchored by the user's clicks. By default it does so only
when there are corrections: on the SoccerNet validation frames the network's
names were never worse than the geometry's where both calibrated a frame,
so without clicks the matcher added time but not accuracy (see the
experiment write-up). With ``name_free_fallback``, when no named start can
be refined at all, the matcher's starts are refined without names: every
line point may go to any marking, and the geometry alone decides. Such a
result is flagged (``FrameFit.names_from``) and rated at most medium. It
is off by default: on validation, the frames the network could not start
on were mostly ones the geometry got wrong too.

``given`` starts come from outside the frame, e.g. the camera track's
prediction for it (``"track"``). They are one more candidate: they win only
when the frame's own evidence agrees with their fit more than with any
other start's, so a poor prediction loses to the frame's own starts.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field, replace
from typing import Literal

import numpy as np

from ..correspondence.matcher import Anchors
from ..correspondence.matcher import hypotheses as geometric_hypotheses
from ..models import PitchDimensions
from ..pitch_model import DEFAULT_PITCH, landmark_map
from ..semantic_markings.models import SemanticDetection
from .evidence import REFERENCE_WIDTH, Evidence
from .fit import Corrections, FitResult, FitSettings, correction_errors, line_correction_errors, refine
from .hypotheses import (
    circle_hypothesis,
    corrections_hypothesis,
    lines_hypothesis,
    network_hypothesis,
    refined_hypothesis,
    refit_lines,
)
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
    #: Geometric starts tried (the matcher's best, distinct ones), always
    #: when ``"geometric"`` is in ``hypotheses`` and otherwise only with
    #: user corrections, which anchor them, if ``geometric_with_corrections``.
    geometric_starts: int = 2
    geometric_with_corrections: bool = True
    #: Refine the geometric starts without names when no named start works.
    name_free_fallback: bool = False


@dataclass
class Candidate:
    hypothesis: str
    result: FitResult
    score: float
    #: User corrections the fit lands on (within ``AGREE_PX``).
    agreeing: int = 0


@dataclass
class FrameFit:
    """The chosen fit, its assessment, and every candidate's score."""

    candidate: Candidate
    assessment: Assessment
    scores: dict[str, float]
    #: ``network`` when the network's names drove the fit, ``geometry`` when
    #: the lines were matched to the pitch by geometry alone.
    names_from: Literal["network", "geometry"] = "network"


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


def agreeing(result: FitResult, corrections: Corrections | None) -> int:
    """How many of the user's clicks and drawn lines the fit lands on."""
    _, errors = correction_errors(result, corrections)
    tol = AGREE_PX * result.width / REFERENCE_WIDTH
    return int((errors <= tol).sum()) + int((line_correction_errors(result, corrections) <= tol).sum())


def _candidate(name: str, result: FitResult, detection: SemanticDetection, corrections: Corrections | None
               ) -> Candidate:
    return Candidate(name, result, score(result, detection), agreeing(result, corrections))


def _same(h1: np.ndarray, h2: np.ndarray, width: int, height: int, tol_px: float) -> bool:
    """True when two homographies put the frame's pitch in the same place."""
    corners = np.array([[0.1, 0.1], [0.9, 0.1], [0.1, 0.9], [0.9, 0.9], [0.5, 0.5]]) * [width, height]
    pitch, ok = to_pitch(h1, corners)
    back, front = project(h2, pitch)
    return bool(np.all(ok) and np.all(front) and np.all(np.hypot(*(back - corners).T) <= tol_px))


def moved_px(start: np.ndarray, h: np.ndarray, width: int, height: int,
             start_dims: PitchDimensions | None = None, dims: PitchDimensions | None = None) -> float:
    """How far a fit ``h`` (for ``dims``) moved the frame's pitch from where
    ``start`` (for ``start_dims``) put it: the largest image distance (px at
    ``REFERENCE_WIDTH``) over a grid across the frame, at the grid points on
    the pitch plane's visible side for the start. A fitted pitch size is
    compared like for like (each point scaled with the pitch). ``inf`` when
    fewer than half the points are visible, or the fit puts one behind the
    camera."""
    u, v = np.meshgrid(np.linspace(0.1, 0.9, 5), np.linspace(0.1, 0.9, 5))
    grid = np.column_stack([u.ravel() * width, v.ravel() * height])
    pitch, ok = to_pitch(start, grid)
    if ok.sum() < len(grid) / 2:
        return float("inf")
    pitch = pitch[ok]
    if start_dims is not None and dims is not None:
        pitch = pitch * [dims.length / start_dims.length, dims.width / start_dims.width]
    back, front = project(h, pitch)
    if not np.all(front):
        return float("inf")
    return float(np.max(np.hypot(*(back - grid[ok]).T)) * REFERENCE_WIDTH / width)


def anchors_for(detection: SemanticDetection, corrections: Corrections | None = None,
                camera_xz_height: tuple[float, float, float] | None = None) -> Anchors:
    """The matcher's cues beyond the lines: where the network found goal-post
    feet (positions only), the user's clicks, and the camera position from
    other frames."""
    feet = [(k.u, k.v) for k in detection.keypoints if "_goal_post_" in k.landmark_id]
    clicks = () if corrections is None else tuple(
        (i, float(u), float(v)) for i, (u, v) in zip(corrections.landmark_ids, corrections.image))
    return Anchors(post_feet=tuple(feet), clicks=clicks, camera_xz_height=camera_xz_height)


def geometric_starts(segments: np.ndarray | None, detection: SemanticDetection, ev: Evidence,
                     field_mask: np.ndarray | None, dims: PitchDimensions, count: int,
                     anchors: Anchors | None = None) -> list[np.ndarray]:
    """The geometric matcher's best homographies for the classical segments."""
    if segments is None or not len(segments):
        return []
    found = geometric_hypotheses(segments, detection.image_width, detection.image_height, ev, field_mask, dims,
                                 anchors or anchors_for(detection), count)
    return [hyp.homography for hyp in found]


def starts(detection: SemanticDetection, ev: Evidence, settings: HybridSettings = HybridSettings(),
           dims: PitchDimensions = DEFAULT_PITCH, corrections: Corrections | None = None,
           segments: np.ndarray | None = None, field_mask: np.ndarray | None = None,
           anchors: Anchors | None = None, given: Mapping[str, np.ndarray] | None = None
           ) -> dict[str, np.ndarray]:
    """Distinct starting homographies by hypothesis name; ``given`` ones
    (pitch to undistorted image, for ``dims``) come last."""
    lines = refit_lines(ev, detection.image_width)
    geometric: list[np.ndarray] = []
    clicked = corrections is not None and len(corrections) > 0
    if "geometric" in settings.hypotheses or (clicked and settings.geometric_with_corrections):
        geometric = geometric_starts(segments, detection, ev, field_mask, dims, settings.geometric_starts, anchors)
    makers = {
        "network": lambda: network_hypothesis(detection, dims),
        "refined": lambda: refined_hypothesis(detection, lines, dims),
        "lines": lambda: lines_hypothesis(detection, lines, dims),
        "circle": lambda: circle_hypothesis(detection, ev, lines, dims),
        "corrections": lambda: corrections_hypothesis(corrections, dims),
    }
    for i, h in enumerate(geometric):
        makers["geometric" if i == 0 else f"geometric_{i + 1}"] = lambda h=h: h
    names = [n for n in settings.hypotheses if n != "geometric"]
    names += [n for n in makers if n.startswith("geometric")]
    if corrections is not None and len(corrections):
        names.append("corrections")
    for name, h in (given or {}).items():
        makers[name] = lambda h=h: np.asarray(h, np.float64)
        names.append(name)
    out: dict[str, np.ndarray] = {}
    for name in names:
        h = makers[name]()
        if h is None:
            continue
        if any(_same(h, other, detection.image_width, detection.image_height, 2.0) for other in out.values()):
            continue
        out[name] = h
    return out


def _carry(candidates: list[Candidate], ev: Evidence, detection: SemanticDetection, field_mask: np.ndarray | None,
           fit: FitSettings, dims: PitchDimensions, corrections: Corrections | None) -> FrameFit | None:
    gates = fit.gates_px
    scores = {c.hypothesis: c.score for c in candidates}
    for c in sorted(candidates, key=lambda c: (-c.agreeing, -c.score)):
        r = c.result
        if len(gates) > 1:
            r = refine(r.homography, ev, detection, fit, dims, k0=r.k, size0=r.layout.size_change(r.x),
                       gates=gates[1:], corrections=corrections)
        if r is not None:
            best = _candidate(c.hypothesis, r, detection, corrections)
            scores[c.hypothesis] = best.score
            return FrameFit(best, assess(r, detection, field_mask), scores)
    return None


def fit_frame(detection: SemanticDetection, ev: Evidence, field: np.ndarray | None = None,
              settings: HybridSettings = HybridSettings(), dims: PitchDimensions = DEFAULT_PITCH,
              corrections: Corrections | None = None, segments: np.ndarray | None = None,
              anchors: Anchors | None = None, given: Mapping[str, np.ndarray] | None = None
              ) -> FrameFit | None:
    """Refine every start through the first round, carry the best one
    through the remaining rounds, and assess it. The best lands on the most
    user corrections, then has the highest evidence score. ``segments`` are
    the classical segments (source pixels) for the geometric starts and the
    name-free fallback; ``given`` are starts from outside the frame (see the
    module docs). ``None`` when no start can be made or refined."""
    gates = settings.fit.gates_px
    candidates = []
    found = starts(detection, ev, settings, dims, corrections, segments, field, anchors, given)
    for name, h0 in found.items():
        result = refine(h0, ev, detection, settings.fit, dims, gates=gates[:1], corrections=corrections)
        if result is not None:
            candidates.append(_candidate(name, result, detection, corrections))
    if candidates:
        return _carry(candidates, ev, detection, field, settings.fit, dims, corrections)
    if not settings.name_free_fallback:
        return None
    return name_free_fit(detection, ev, field, settings, dims, corrections, segments, anchors,
                         [h for n, h in found.items() if n.startswith("geometric")])


def name_free_fit(detection: SemanticDetection, ev: Evidence, field: np.ndarray | None, settings: HybridSettings,
                  dims: PitchDimensions, corrections: Corrections | None, segments: np.ndarray | None,
                  anchors: Anchors | None = None, starts_: list[np.ndarray] | None = None) -> FrameFit | None:
    """Refine the geometric starts with no names: every line point may go to
    any marking. The network's own landmarks and lines are left out too, so
    the result rests on geometry alone."""
    if starts_ is None:
        starts_ = geometric_starts(segments, detection, ev, field, dims, settings.geometric_starts, anchors)
    if not starts_:
        return None
    unnamed = replace(settings.fit, semantic_threshold=0.0, mirror_names=False)
    bare = detection.model_copy(update={"keypoints": [], "lines": []})
    candidates = []
    for i, h0 in enumerate(starts_):
        result = refine(h0, ev, bare, unnamed, dims, gates=unnamed.gates_px[:1], corrections=corrections)
        if result is not None:
            candidates.append(_candidate("geometric" if i == 0 else f"geometric_{i + 1}", result, bare,
                                         corrections))
    if not candidates:
        return None
    ff = _carry(candidates, ev, bare, field, unnamed, dims, corrections)
    if ff is not None:
        ff.names_from = "geometry"
    return ff

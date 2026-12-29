"""Run both detectors on a frame and return one rated calibration.

:class:`HybridCalibrator` runs the classical detector (``marking_detection``)
for precise line pixels and the semantic network (``semantic_markings``)
for names, fuses them (``evidence``), fits (``pipeline``) and rates the
result (:func:`rate`). It returns a :class:`~.models.HybridCalibration`.

Detecting (:meth:`HybridCalibrator.prepare`, about half a second) and
fitting (:func:`fit_prepared`) are separate, so a frame can be refitted
cheaply each time a user adds a correction.

:func:`fit_prepared` also recovers the camera (``camera_model``), turns the
pitch end for end when the user asks or when other frames of the same
camera say so (``correspondence.symmetry``), and falls back on the
geometric matcher's names when the network's are too few.
"""

from __future__ import annotations

import time
from collections.abc import Sequence
from dataclasses import dataclass, field, replace
from pathlib import Path

import numpy as np

from .. import homography as hg
from ..camera_model.refine import CameraPrior, Click, LineClick
from ..camera_model.solve import camera_for_hybrid
from ..correspondence.symmetry import choose_end, turned_detection, turned_evidence
from ..marking_detection import DEFAULT_SETTINGS as CLASSICAL_DEFAULTS
from ..marking_detection import DetectionSettings, run_stages
from ..models import PitchDimensions, Point2, ProjectedLandmark, ProjectedMarking
from ..pitch_model import DEFAULT_PITCH, landmark_map, landmarks, markings, straight_line_map
from ..semantic_markings.classes import LINE_BY_ID, LINE_IDS
from ..semantic_markings.detector import DEFAULT_CHECKPOINT, SemanticMarkingDetector
from ..semantic_markings.models import SemanticDetection
from . import evidence
from .evidence import REFERENCE_WIDTH, Evidence
from .fit import Corrections, correction_errors, line_correction_errors
from .lens import distort, undistort
from .models import (
    Confidence,
    CorrectionResidual,
    HybridCalibration,
    HybridQuality,
    LineCorrectionResidual,
    MarkingEvidence,
)
from .pipeline import Candidate, FrameFit, HybridSettings, anchors_for, fit_frame, moved_px, score
from .verify import AGREE_PX, CONTRADICT_PX, MARKING_MIN_POINTS, SUPPORT_PX, Assessment, assess, visible_pitch

#: Spacing of samples when drawing template markings (m).
DRAW_STEP_M = 0.5
#: A correction the fit misses by more than this gets a warning (px at 960
#: wide). Missing one by more than ``AGREE_PX`` caps the rating at medium,
#: and by more than ``CONTRADICT_PX`` at low.
CORRECTION_WARN_PX = 3.0
#: A fit won by the camera track's start that moves the pitch further than
#: this from the track's prediction (px at 960 wide, worst point over the
#: frame) is dropped: the frame's evidence did not hold it, and it ran away.
#: Only a catastrophe limit: on SoccerNet GSR valid, good fits moved up to
#: about 180 px at the far edge of the frame (where the track is least sure),
#: so any tighter limit only threw away gains (docs/experiments/track-start.md).
TRACK_MAX_MOVE_PX = 200.0


@dataclass(frozen=True)
class ConfidenceRules:
    """Thresholds for :func:`rate`, tuned on the SoccerNet validation matches
    (see the experiment write-up). Pixel values are at 960 px wide."""

    high_uncertainty_px: float = 1.5
    high_markings: int = 4
    high_agreement: float = 0.8
    #: The axis-angle check is loose because it is poorly conditioned for
    #: long lenses (it measures the perspective, which telephoto views have
    #: little of).
    high_axis_angle_deg: float = 10.0
    medium_uncertainty_px: float = 3.0
    medium_markings: int = 3
    medium_agreement: float = 0.6
    medium_axis_angle_deg: float = 20.0
    max_lens_k: float = 0.1
    #: The camera must be at least this high above the pitch (m).
    min_camera_height_m: float = 1.0


def rate(a: Assessment, width: int, rules: ConfidenceRules = ConfidenceRules()) -> tuple[Confidence, list[str]]:
    """Confidence level, and the reasons it is not higher."""
    scale = width / REFERENCE_WIDTH
    reasons = []
    level = 2  # high

    def cap(to: int, reason: str) -> None:
        nonlocal level
        level = min(level, to)
        reasons.append(reason)

    unc = a.uncertainty_p90_px / scale
    if not np.isfinite(unc) or unc > rules.medium_uncertainty_px:
        cap(0, "The visible markings leave the calibration loose; positions far from them may be wrong.")
    elif unc > rules.high_uncertainty_px:
        cap(1, "The visible markings only just pin the calibration down.")
    seen = len(a.markings)
    if seen < rules.medium_markings:
        cap(0, f"Only {seen} pitch markings were recognised clearly.")
    elif seen < rules.high_markings:
        cap(1, f"Only {seen} pitch markings were recognised clearly.")
    agreement = min(a.keypoint_agreement, a.line_agreement)
    if agreement < rules.medium_agreement:
        cap(0, "Many of the markings the network recognised do not line up with the fit.")
    elif agreement < rules.high_agreement:
        cap(1, "Some of the markings the network recognised do not line up with the fit.")
    if a.keypoints_contradicting > 1:
        cap(0, f"{a.keypoints_contradicting} recognised landmarks are far from where the fit puts them.")
    elif a.keypoints_contradicting == 1:
        cap(1, "One recognised landmark is far from where the fit puts it.")
    if abs(a.lens_k) > rules.max_lens_k:
        cap(0, "The fit needs an implausibly strong lens distortion.")
    cam = a.camera
    if cam is None or cam.position_m[2] < rules.min_camera_height_m:
        cap(0, "No real camera above the pitch could produce this view; the markings are probably misnamed.")
    elif cam.axis_angle_error_deg > rules.medium_axis_angle_deg:
        cap(0, "The fit is not one a real camera produces; the markings are probably misnamed.")
    elif cam.axis_angle_error_deg > rules.high_axis_angle_deg:
        cap(1, "The fit is only roughly one a real camera produces.")
    return ("low", "medium", "high")[level], reasons


def _runs(points: np.ndarray, ok: np.ndarray) -> list[list[Point2]]:
    lines, run = [], []
    for good, (u, v) in zip(ok, points):
        if good:
            run.append((round(float(u), 2), round(float(v), 2)))
        elif run:
            lines.append(run)
            run = []
    if run:
        lines.append(run)
    return [line for line in lines if len(line) >= 2]


def _dense(points) -> np.ndarray:
    out = [np.asarray(points[0], dtype=float)]
    for a, b in zip(points, points[1:]):
        a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
        steps = max(1, int(np.ceil(np.hypot(*(b - a)) / DRAW_STEP_M)))
        out += [a + (b - a) * t for t in np.linspace(0, 1, steps + 1)[1:]]
    return np.array(out)


def project_template(h: np.ndarray, k: float, width: int, height: int, dims: PitchDimensions
                     ) -> tuple[list[ProjectedMarking], list[ProjectedLandmark]]:
    """Template markings and landmarks drawn through the calibration."""
    margin = 2.0 * max(width, height)
    out = []
    for m in markings(dims):
        pitch = _dense(m.points)
        hom = np.column_stack([pitch, np.ones(len(pitch))]) @ h.T
        with np.errstate(divide="ignore", invalid="ignore"):
            image = hom[:, :2] / hom[:, 2:3]
        ok = (hom[:, 2] > 1e-9) & np.all(np.isfinite(image), axis=1)
        ok &= (image[:, 0] > -margin) & (image[:, 0] < width + margin)
        ok &= (image[:, 1] > -margin) & (image[:, 1] < height + margin)
        image[~ok] = 0.0
        lines = _runs(distort(image, k, width, height), ok)
        if lines:
            out.append(ProjectedMarking(marking_id=m.id, polylines=lines))
    all_landmarks = landmarks(dims)
    pitch = np.array([(lm.x, lm.z) for lm in all_landmarks])
    hom = np.column_stack([pitch, np.ones(len(pitch))]) @ h.T
    with np.errstate(divide="ignore", invalid="ignore"):
        image = distort(hom[:, :2] / hom[:, 2:3], k, width, height)
    visible = [
        ProjectedLandmark(landmark_id=lm.id, u=float(u), v=float(v))
        for lm, (u, v), w in zip(all_landmarks, image, hom[:, 2])
        if w > 0 and 0 <= u <= width and 0 <= v <= height
    ]
    return out, visible


def _measured(ff: FrameFit, settings: HybridSettings) -> tuple[bool, bool]:
    """Whether the frame pinned the pitch's length, and its width, down well
    beyond their priors."""
    r = ff.candidate.result
    if not r.layout.size:
        return False, False
    i = 8 + r.layout.lens
    sd = np.sqrt(np.maximum(np.diag(r.covariance)[i:i + 2], 0))
    priors = (settings.fit.length_prior_m, settings.fit.width_prior_m)
    length, width = (bool(s < 0.5 * p) for s, p in zip(sd, priors))
    return length, width


#: A size known for the video is held this tightly (m): fitted, it cannot
#: move, and it never counts as measured.
KNOWN_SIZE_SIGMA_M = 0.01


def known_size_settings(settings: HybridSettings, length: bool, width: bool) -> HybridSettings:
    """``settings`` with the pitch's length and/or width held as given (their
    priors made tight), for a size the user entered for the video."""
    if not (length or width):
        return settings
    fit = replace(settings.fit,
                  length_prior_m=KNOWN_SIZE_SIGMA_M if length else settings.fit.length_prior_m,
                  width_prior_m=KNOWN_SIZE_SIGMA_M if width else settings.fit.width_prior_m)
    return replace(settings, fit=fit)


def _corrections(ff: FrameFit, corrections: Corrections | None, confidence: Confidence, warnings: list[str]
                 ) -> tuple[list[CorrectionResidual], list[LineCorrectionResidual], Confidence]:
    """Each correction's residual, clicked points and drawn lines; warnings
    and a lower rating for those the fit cannot follow."""
    r = ff.candidate.result
    fitted, errors = correction_errors(r, corrections)
    if corrections is None or not len(corrections):
        return [], [], confidence
    line_errors = line_correction_errors(r, corrections)
    scale = r.width / REFERENCE_WIDTH
    names = landmark_map(r.dimensions)
    out = []
    for i, landmark_id in enumerate(corrections.landmark_ids):
        u, v = (float(c) for c in corrections.image[i])
        ok = bool(np.isfinite(errors[i]))
        missed = bool(errors[i] > CORRECTION_WARN_PX * scale)
        out.append(CorrectionResidual(
            landmark_id=landmark_id, u=u, v=v,
            fitted_u=float(fitted[i, 0]) if ok else None, fitted_v=float(fitted[i, 1]) if ok else None,
            image_error_px=float(errors[i]) if ok else None, followed=not missed,
        ))
        if missed:
            warnings.append(
                f"The fitted pitch misses your point for the {names[landmark_id].name.lower()} by "
                f"{errors[i]:.0f} px: the painted lines near it, or your other points, disagree with it. "
                "Check that point, or add points around it.")
    lines_out = []
    line_names = straight_line_map(r.dimensions)
    for i, line_id in enumerate(corrections.line_ids):
        (u1, v1), (u2, v2) = (tuple(float(c) for c in end) for end in corrections.line_ends[i])
        ok = bool(np.isfinite(line_errors[i]))
        missed = bool(line_errors[i] > CORRECTION_WARN_PX * scale)
        lines_out.append(LineCorrectionResidual(line_id=line_id, u1=u1, v1=v1, u2=u2, v2=v2,
                                                image_error_px=float(line_errors[i]) if ok else None,
                                                followed=not missed))
        if missed:
            name = line_names[line_id].name.lower() if line_id in line_names else line_id
            warnings.append(
                f"The fitted pitch misses your line for the {name} by {line_errors[i]:.0f} px: the painted lines "
                "near it, or your other corrections, disagree with it. Check that line.")
    worst = float(np.concatenate([errors, line_errors]).max())
    if worst > CONTRADICT_PX * scale:
        confidence = "low"
    elif worst > AGREE_PX * scale and confidence == "high":
        confidence = "medium"
    return out, lines_out, confidence


def describe(ff: FrameFit | None, detection: SemanticDetection, field: np.ndarray | None = None,
             settings: HybridSettings = HybridSettings(), rules: ConfidenceRules = ConfidenceRules(),
             corrections: Corrections | None = None) -> HybridCalibration:
    """The public result for one frame's fit."""
    w, hgt = detection.image_width, detection.image_height
    if ff is None:
        return HybridCalibration(
            status="failed", image_width=w, image_height=hgt, model=detection.model,
            warnings=["Too few pitch markings were recognised to calibrate this frame. Calibrate it manually."],
        )
    r, a = ff.candidate.result, ff.assessment
    length_measured, width_measured = _measured(ff, settings)
    size = r.dimensions.model_copy(update={"length": round(r.dimensions.length, 2),
                                           "width": round(r.dimensions.width, 2)})
    seen = visible_pitch(r, field, r.dimensions)
    h = hg.orient(r.homography, seen) if len(seen) else r.homography
    h = h if h is not None else r.homography
    confidence, warnings = rate(a, w, rules)
    corrected, corrected_lines, confidence = _corrections(ff, corrections, confidence, warnings)
    projected, visible = project_template(h, r.k, w, hgt, r.dimensions)

    support_px = SUPPORT_PX * w / REFERENCE_WIDTH
    on = (r.assignment.classes >= 0) & (r.assignment.distances <= support_px)
    evidence_list = []
    for c, class_id in enumerate(LINE_IDS):
        if LINE_BY_ID[class_id].marking_id is None:
            continue
        sel = on & (r.assignment.classes == c)
        n = int(sel.sum())
        if n >= MARKING_MIN_POINTS:
            rms = float(np.sqrt(np.mean(r.assignment.distances[sel] ** 2)))
            evidence_list.append(MarkingEvidence(class_id=class_id, points=n, rms_px=rms, source="classical"))
        elif class_id in r.network_lines:
            evidence_list.append(MarkingEvidence(class_id=class_id, points=n, rms_px=None, source="network"))

    cam = a.camera
    if cam is not None and not (0 <= cam.position_m[0] <= size.length):
        warnings.append("The camera is behind a goal line, where the two ends of the pitch look alike; "
                        "check that the template is the right way round, and swap the ends if it is not.")
    if ff.names_from == "geometry":
        if confidence == "high":
            confidence = "medium"
        warnings.append("The network did not recognise enough markings, so the lines were matched to the pitch "
                        "by their spacing, lengths and crossings alone. Check that they are the right ones.")

    def finite(value: float) -> float | None:
        return float(value) if np.isfinite(value) else None

    return HybridCalibration(
        status="ok",
        confidence=confidence,
        image_width=w,
        image_height=hgt,
        homography_pitch_to_image=[[float(v) for v in row] for row in h],
        homography_image_to_pitch=[[float(v) for v in row] for row in np.linalg.inv(h)],
        lens_k=r.k,
        dimensions=size,
        dimensions_measured=length_measured or width_measured,
        length_measured=length_measured,
        width_measured=width_measured,
        names_from=ff.names_from,
        quality=HybridQuality(
            support_points=a.support, markings_seen=len(a.markings), residual_rms_px=finite(a.residual_rms_px),
            uncertainty_p90_px=finite(a.uncertainty_p90_px), uncertainty_max_px=finite(a.uncertainty_max_px),
            keypoint_agreement=a.keypoint_agreement, line_agreement=a.line_agreement,
            keypoints_contradicting=a.keypoints_contradicting,
            axis_angle_error_deg=None if cam is None else cam.axis_angle_error_deg,
        ),
        markings=evidence_list,
        projected_markings=projected,
        projected_landmarks=visible,
        corrections=corrected,
        line_corrections=corrected_lines,
        hypothesis=ff.candidate.hypothesis,
        model=detection.model,
        warnings=warnings,
    )


@dataclass
class HybridCalibrator:
    """Automatic calibration from one frame: classical candidates, named by
    the semantic network, fitted to the template and rated."""

    checkpoint: Path = DEFAULT_CHECKPOINT
    device: str | None = None
    settings: HybridSettings = field(default_factory=HybridSettings)
    classical: DetectionSettings = CLASSICAL_DEFAULTS
    rules: ConfidenceRules = field(default_factory=ConfidenceRules)

    def __post_init__(self) -> None:
        self.detector = SemanticMarkingDetector(self.checkpoint, device=self.device)

    def calibrate(self, bgr: np.ndarray, dims: PitchDimensions = DEFAULT_PITCH,
                  corrections: Corrections | None = None) -> HybridCalibration:
        if corrections is not None and len(corrections):
            return fit_prepared(self.prepare(bgr), dims, self.settings, self.rules, corrections)
        return self.calibrate_batch([bgr], dims)[0]

    def prepare(self, bgr: np.ndarray) -> PreparedFrame:
        """Run both detectors on one 8-bit BGR frame, ready for
        :func:`fit_prepared`."""
        tick = time.perf_counter()
        probs, scale = self.detector.heatmaps([bgr])[0]
        network_ms = (time.perf_counter() - tick) * 1000
        h, w = bgr.shape[:2]
        return prepare_from(bgr, probs, scale, self.detector.decode(probs, scale, w, h), self.classical,
                            network_ms)

    def prepare_batch(self, images: Sequence[np.ndarray]) -> list[PreparedFrame]:
        """:meth:`prepare` for same-sized frames, which share a network pass."""
        tick = time.perf_counter()
        heat = self.detector.heatmaps(images)
        network_ms = (time.perf_counter() - tick) * 1000 / max(len(images), 1)
        out = []
        for bgr, (probs, scale) in zip(images, heat):
            h, w = bgr.shape[:2]
            out.append(prepare_from(bgr, probs, scale, self.detector.decode(probs, scale, w, h), self.classical,
                                    network_ms))
        return out

    def calibrate_batch(self, images: Sequence[np.ndarray], dims: PitchDimensions = DEFAULT_PITCH
                        ) -> list[HybridCalibration]:
        """Calibrate 8-bit BGR frames. Same-sized frames share one network pass."""
        tick = time.perf_counter()
        if len({im.shape for im in images}) == 1:
            heat = self.detector.heatmaps(images)
        else:
            heat = [self.detector.heatmaps([im])[0] for im in images]
        network_ms = (time.perf_counter() - tick) * 1000 / max(len(images), 1)
        return [self._one(bgr, probs, scale, dims, network_ms) for bgr, (probs, scale) in zip(images, heat)]

    def _one(self, bgr: np.ndarray, probs: np.ndarray, scale: tuple[float, float], dims: PitchDimensions,
             network_ms: float) -> HybridCalibration:
        h, w = bgr.shape[:2]
        detection = self.detector.decode(probs, scale, w, h)
        return calibrate_from(bgr, probs, scale, detection, dims, self.settings, self.classical, self.rules,
                              network_ms)


@dataclass(frozen=True)
class PreparedFrame:
    """Both detectors' output for one frame, fused: everything the fit needs,
    so the frame can be refitted (say, with corrections) without running
    the detectors again."""

    detection: SemanticDetection
    evidence: Evidence
    #: The classical detector's playing-field mask, or ``None``.
    field: np.ndarray | None
    timings_ms: dict[str, float]
    #: The classical detector's straight segments ``(n, 4)``, source pixels
    #: (continuous), for the geometric matcher.
    segments: np.ndarray | None = None

    def turned(self) -> PreparedFrame:
        """The frame with every detected name replaced by its twin under the
        pitch's half turn, so the fit finds the other end."""
        return replace(self, detection=turned_detection(self.detection), evidence=turned_evidence(self.evidence))


def prepare_from(bgr: np.ndarray, probs: np.ndarray, scale: tuple[float, float], detection: SemanticDetection,
                 classical: DetectionSettings = CLASSICAL_DEFAULTS, network_ms: float = 0.0) -> PreparedFrame:
    """Classical detection and fusion for a frame whose heatmaps (and their
    decoded detection) exist."""
    w = bgr.shape[1]
    tick = time.perf_counter()
    stages, working_scale = run_stages(bgr, classical)
    points, orient = evidence.centreline_points(stages, working_scale)
    classical_ms = (time.perf_counter() - tick) * 1000
    tick = time.perf_counter()
    ev = evidence.build(points, orient, probs[: len(LINE_IDS)], scale, w)
    fusion_ms = (time.perf_counter() - tick) * 1000
    segments = (np.asarray(stages.segments, dtype=np.float64).reshape(-1, 4) + 0.5) * working_scale
    return PreparedFrame(detection, ev, stages.field, {"network": round(network_ms, 1),
                                                       "classical": round(classical_ms, 1),
                                                       "fusion": round(fusion_ms, 1)}, segments)


def _fit(frame: PreparedFrame, dims: PitchDimensions, settings: HybridSettings, corrections: Corrections | None,
         prior: CameraPrior | None, given: dict[str, np.ndarray] | None = None,
         max_move_px: float | None = None) -> FrameFit | None:
    """``fit_frame`` with the camera prior as the matcher's anchor. A fit won
    by a ``given`` start that moved the pitch more than ``max_move_px`` (at
    ``REFERENCE_WIDTH``) from that start is dropped, and the frame is fitted
    from its own starts only: the start was too far off, or the frame's
    evidence could not hold the fit near it."""
    xz_height = None
    if prior is not None:
        x, y, z = prior.position_m
        xz_height = (x, z, y)
    anchors = anchors_for(frame.detection, corrections, xz_height)
    ff = fit_frame(frame.detection, frame.evidence, frame.field, settings, dims, corrections, frame.segments,
                   anchors, given)
    if (ff is not None and given and max_move_px is not None and ff.candidate.hypothesis in given
            and moved_px(given[ff.candidate.hypothesis], ff.candidate.result.homography,
                         frame.detection.image_width, frame.detection.image_height, dims,
                         ff.candidate.result.dimensions) > max_move_px):
        ff = fit_frame(frame.detection, frame.evidence, frame.field, settings, dims, corrections, frame.segments,
                       anchors)
    return ff


def fit_prepared(frame: PreparedFrame, dims: PitchDimensions = DEFAULT_PITCH,
                 settings: HybridSettings = HybridSettings(), rules: ConfidenceRules = ConfidenceRules(),
                 corrections: Corrections | None = None, *, swap_ends: bool = False,
                 camera_prior: CameraPrior | None = None, goal_clicks: Sequence[Click] = (),
                 camera: bool = True, given_focal_px: float | None = None,
                 track_start: np.ndarray | None = None,
                 track_max_move_px: float | None = TRACK_MAX_MOVE_PX,
                 start_name: str = "track") -> HybridCalibration:
    """Fit, check and rate a prepared frame, with the user's corrections if
    any, and recover its camera.

    ``swap_ends`` turns the pitch end for end (the user's choice).
    ``camera_prior`` is where other frames of the same camera put it: it
    decides the end when the frame cannot, and helps fix the camera.
    ``goal_clicks`` are clicks on goal-frame landmarks (above the ground),
    which only the camera uses. ``track_start`` is where the camera track
    puts the pitch in this frame (pitch to undistorted image, for ``dims``):
    one more start (``"track"``), which wins only if the frame's evidence
    agrees with it best, and is dropped if its fit moved the pitch more than
    ``track_max_move_px`` (at ``REFERENCE_WIDTH``; ``None``: no limit) from
    the track's. It is not used when the user swaps the ends, since the track
    then disagrees with the user about which end is which. ``start_name``
    names that start (the result's ``hypothesis`` when it wins).
    """
    tick = time.perf_counter()
    used = frame.turned() if swap_ends else frame
    given = None if track_start is None or swap_ends else {start_name: track_start}
    ff = _fit(used, dims, settings, corrections, camera_prior, given, track_max_move_px)
    ends = "swapped_by_user" if swap_ends else "as_detected"
    if ff is not None and not swap_ends and camera_prior is not None and ff.assessment.camera is not None:
        x, z, height = ff.assessment.camera.position_m
        if choose_end(np.array([x, height, z]), ff.candidate.result.dimensions,
                      np.asarray(camera_prior.position_m)):
            turned_frame = frame.turned()
            turned_ff = _fit(turned_frame, dims, settings, corrections, camera_prior, given, track_max_move_px)
            if turned_ff is not None:
                used, ff, ends = turned_frame, turned_ff, "swapped_to_match_other_frames"
    result = describe(ff, used.detection, used.field, settings, rules, corrections)
    timings = {**frame.timings_ms, "fit": round((time.perf_counter() - tick) * 1000, 1)}
    update: dict = {"ends": ends}
    if camera and ff is not None:
        tick = time.perf_counter()
        clicks = list(goal_clicks)
        line_clicks: list[LineClick] = []
        if corrections is not None:
            ground = [Click(i, float(u), float(v)) for i, (u, v) in zip(corrections.landmark_ids, corrections.image)]
            clicks = ground + clicks
            line_clicks = [LineClick(i, *(float(c) for c in ends.ravel()))
                           for i, ends in zip(corrections.line_ids, corrections.line_ends)]
        model, _ = camera_for_hybrid(ff.candidate.result, dims, used.detection, used.evidence, used.field, clicks,
                                     camera_prior, given_focal_px, ground_rating=result.confidence,
                                     line_clicks=line_clicks)
        update["camera"] = model
        timings["camera"] = round((time.perf_counter() - tick) * 1000, 1)
    return result.model_copy(update={**update, "timings_ms": timings})


@dataclass(frozen=True)
class ShotView:
    """Where a camera fitted to the lines of the whole shot
    (``camera_tracking.shot_lines``) sees the pitch in one of its frames."""

    #: Pitch ``(x, z, 1)`` of size ``dimensions`` to the undistorted image.
    homography: np.ndarray
    lens_k: float
    dimensions: PitchDimensions
    #: The camera's centre (world m) and how far it may be off.
    centre: tuple[float, float, float]
    centre_sigma_m: float = 0.5
    #: Whether what holds it was enough, in the experiment, to rely on it.
    firm: bool = False


#: How closely the camera of a held frame keeps to the shot's mapping (px at
#: 960 wide).
HELD_SIGMA_PX = 0.5


def hold_prepared(frame: PreparedFrame, view: ShotView, settings: HybridSettings = HybridSettings(),
                  rules: ConfidenceRules = ConfidenceRules(), start_name: str = "track") -> HybridCalibration:
    """The frame's calibration as the shot sees it: nothing is fitted again.

    For a frame that shows too little to be calibrated alone. Its own line
    pixels were part of the shot's fit already; fitting it once more on them
    alone would only let it slide along whatever they leave free. The frame's
    evidence is still measured against the result, as for any other, but the
    rating is the shot's: what one frame's lines pin down says little about a
    camera that all of them hold."""
    from ..camera_model.solve import GroundSamples
    from .fit import refine
    from .template import to_pitch

    tick = time.perf_counter()
    w, hgt = frame.detection.image_width, frame.detection.image_height
    h, dims = np.asarray(view.homography, np.float64), view.dimensions
    # One evaluation moves nothing: it gives the residuals and what they say of the uncertainty.
    still = replace(settings.fit, max_evaluations=1)
    result = refine(h, frame.evidence, frame.detection, still, dims, k0=view.lens_k, gates=settings.fit.gates_px[-1:])
    if result is None:
        ff = None
    else:
        ff = FrameFit(Candidate(start_name, result, score(result, frame.detection)),
                      assess(result, frame.detection, frame.field), {})
    out = describe(ff, frame.detection, frame.field, settings, rules)
    if ff is None:
        return out
    grid = np.stack(np.meshgrid(np.linspace(0.05, 0.95, 9) * w, np.linspace(0.05, 0.95, 7) * hgt), -1).reshape(-1, 2)
    pitch, front = to_pitch(h, undistort(grid, view.lens_k, w, hgt))
    on = front & (pitch[:, 0] > -5) & (pitch[:, 0] < dims.length + 5) & (pitch[:, 1] > -5) & (pitch[:, 1] < dims.width + 5)
    samples = GroundSamples(np.column_stack([pitch[on, 0], np.zeros(on.sum()), pitch[on, 1]]), grid[on],
                            HELD_SIGMA_PX * w / REFERENCE_WIDTH) if on.sum() >= 4 else None
    camera, _ = camera_for_hybrid(result, dims, frame.detection, frame.evidence, frame.field,
                                  prior=CameraPrior(view.centre, view.centre_sigma_m, ("track",)),
                                  ground_rating="medium" if view.firm else "low", samples=samples)
    return out.model_copy(update={
        "confidence": "medium" if view.firm else "low", "camera": camera, "warnings": [],
        "timings_ms": {**frame.timings_ms, "fit": round((time.perf_counter() - tick) * 1000, 1)}})


def calibrate_from(bgr: np.ndarray, probs: np.ndarray, scale: tuple[float, float], detection: SemanticDetection,
                   dims: PitchDimensions = DEFAULT_PITCH, settings: HybridSettings = HybridSettings(),
                   classical: DetectionSettings = CLASSICAL_DEFAULTS, rules: ConfidenceRules = ConfidenceRules(),
                   network_ms: float = 0.0) -> HybridCalibration:
    """Everything after the network: classical detection, fusion, fit and
    rating, for a frame whose heatmaps (and their decoded detection) exist."""
    return fit_prepared(prepare_from(bgr, probs, scale, detection, classical, network_ms), dims, settings, rules)

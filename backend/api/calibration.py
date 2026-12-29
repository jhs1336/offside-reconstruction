"""Calibration routes: the pitch template, live fitting, and per-incident storage.

``POST /api/calibration/solve`` is stateless so the UI can refit on every
click; it returns the manual fit and the camera behind it. A manual fit
uses clicked landmarks and lines drawn over straight painted lines
(``lines``, see ``line_solver``), and measures the pitch's length or width
where they pin it down; a size entered for the video (``field_settings``)
is held as given, and is where an automatic calibration starts from.
``POST /api/incidents/{id}/calibration/solve`` does the same for a stored
frame, and validates the fit against the frame's detected lines. ``POST
/api/incidents/{id}/calibration/automatic`` calibrates the stored frame
automatically, refitted through any corrections the user has clicked; the
first call for a frame runs the detectors, later ones reuse them. ``PUT
/api/incidents/{id}/calibration`` fits again on the server, by either
method, and saves the result, camera and validation included, next to the
frame, with its debug image (``GET .../calibration/debug.png``).

When the video's ground settings choose line colours (``field_settings``),
the detectors behind the automatic calibration and every validation see
only those lines.

Every calibration returned carries its validation (``calibration_validation``):
its errors against the frame's detections and the user's clicks, and
whether the acceptance rule accepts it without a person checking it.

Other incidents from the same video that have a saved camera give a prior
on where the camera is (a broadcast camera pans and zooms but stays put):
it decides which end of the pitch is which when a frame cannot, and helps
fix the camera's distance when the view has little perspective.

When the frame's own automatic fit is rated low or fails, and the
incident's camera track can be trusted at the frame
(``camera_tracking.incident_track_start``), the frame is calibrated with
what the track knows. Where the track was fitted to the painted lines of the
whole shot (``camera_tracking.shot_lines``), the frame's calibration is what
that camera sees; its own few lines are part of that fit already
(docs/experiments/shot-lines.md). With the user's corrections, or an older
track, the frame is fitted again with the track's prediction as one more start,
and that result is used only when the track's start wins on the frame's own
evidence and the fit stays near it. Either is labelled (``hypothesis``
``"track"`` and a leading warning).
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
from fastapi import APIRouter, HTTPException, Request, status
from fastapi.responses import FileResponse

from backend.vision.calibration import (
    CalibrationFit,
    PitchKnowledge,
    Correspondence,
    LineCorrespondence,
    PitchDimensions,
    landmark_map,
    landmarks,
    markings,
    solve,
    straight_line_map,
    straight_lines,
)
from backend.vision.calibration.gridiron.template import Standard
from backend.vision.calibration.line_solver import MIN_LINE_PX, SizeFit
from backend.vision.calibration.camera_model.goal_frame import landmark_3d_map, landmarks_3d
from backend.vision.calibration.camera_model.models import CameraModel
from backend.vision.calibration.camera_model.refine import CameraPrior, Click
from backend.vision.calibration.camera_model.solve import camera_for_points, prior_from_positions
from backend.vision.calibration.hybrid_calibration.models import HybridCalibration

from .automatic_calibration import AutomaticCalibrationService, AutomaticCalibrationUnavailable
from .cached_models import same_but_for_time
from .calibration_models import (
    AutomaticCalibrationResult,
    AutomaticCalibrationStatus,
    AutomaticSolveRequest,
    CalibrationFrame,
    CalibrationLine,
    CalibrationLineInput,
    CalibrationPoint,
    CalibrationPointInput,
    CalibrationRecord,
    GoalLandmark,
    IncidentSolveRequest,
    ManualCalibration,
    PitchTemplate,
    SaveCalibrationRequest,
    SolveRequest,
)
from .calibration_validation import automatic_validation, debug_png, manual_validation, record_mapping, stored
from .camera_tracking import incident_shot_view, incident_track_start
from .field_settings import football_for, line_filter_for, pitch_for
from .incident_models import IncidentRecord
from .incident_store import IncidentNotFoundError, IncidentStore, now_utc

router = APIRouter(tags=["calibration"])
_UNPROCESSABLE = 422
#: Leads the warnings of an automatic calibration that started from the
#: camera track (see ``_calibrate_automatically``).
TRACK_START_NOTE = ("Started from the camera track: this frame alone could not place the pitch reliably, so the fit "
                    "began where the camera track puts it and then followed this frame's painted lines.")
#: Leads those of one taken from the camera fitted to the whole shot's lines.
SHOT_NOTE = ("Taken from the frames around it: this frame alone could not place the pitch reliably, so it is where the "
             "camera fitted to the painted lines of all of them together sees it.")
#: Ends the warnings of a low-rated one that the camera track did not better.
TRACK_TRIED_NOTE = ("The camera track was tried as a start too, but this frame's own lines agree more with the fit "
                    "it had without it.")


def _store(request: Request) -> IncidentStore:
    return request.app.state.incident_store


def _automatic(request: Request) -> AutomaticCalibrationService:
    return request.app.state.automatic_calibration


def _incident(request: Request, incident_id: str) -> IncidentRecord:
    try:
        return _store(request).get(incident_id)
    except IncidentNotFoundError:
        raise HTTPException(status.HTTP_404_NOT_FOUND, "Unknown incident id.") from None


def resolve_points(
    points: list[CalibrationPointInput], dimensions: PitchDimensions, width: int, height: int
) -> list[CalibrationPoint]:
    """Attach each landmark's world position and check the clicks."""
    known = landmark_map(dimensions)
    goal = landmark_3d_map(dimensions)
    seen: set[str] = set()
    out = []
    for point in points:
        landmark = known.get(point.landmark_id)
        above = goal.get(point.landmark_id)
        if landmark is None and above is None:
            raise ValueError(f"Unknown landmark {point.landmark_id!r}.")
        if point.landmark_id in seen:
            raise ValueError(f"Landmark {point.landmark_id!r} is used more than once.")
        if not (0 <= point.u <= width and 0 <= point.v <= height):
            raise ValueError(f"Point ({point.u}, {point.v}) is outside the {width}x{height} frame.")
        seen.add(point.landmark_id)
        if landmark is not None:
            out.append(CalibrationPoint(**point.model_dump(), x=landmark.x, z=landmark.z))
        else:
            out.append(CalibrationPoint(**point.model_dump(), x=above.x, z=above.z, y=above.y))
    return out


def resolve_lines(
    lines: list[CalibrationLineInput], dimensions: PitchDimensions, width: int, height: int,
    football: str | None = None,
) -> list[CalibrationLine]:
    """Attach each drawn line's pitch line and check the drawing. With a
    ``football`` standard (the video's soccer pitch is on a football field)
    the football field's lines can be drawn too, at its starting offset."""
    known = dict(straight_line_map(dimensions))
    football_ids: set[str] = set()
    if football is not None:
        from backend.vision.calibration.gridiron.template import field, pitch_lines

        for line in pitch_lines(field(football), dimensions):
            known[line.id] = line
            football_ids.add(line.id)
    seen: set[str] = set()
    out = []
    for line in lines:
        pitch = known.get(line.line_id)
        if pitch is None:
            raise ValueError(f"Unknown line {line.line_id!r}.")
        if line.line_id in seen:
            raise ValueError(f"Line {line.line_id!r} is drawn more than once.")
        for u, v in ((line.u1, line.v1), (line.u2, line.v2)):
            if not (0 <= u <= width and 0 <= v <= height):
                raise ValueError(f"Line end ({u}, {v}) is outside the {width}x{height} frame.")
        if float(np.hypot(line.u2 - line.u1, line.v2 - line.v1)) < MIN_LINE_PX:
            raise ValueError(f"The line drawn for {pitch.name.lower()} is too short; draw along more of it.")
        seen.add(line.line_id)
        out.append(CalibrationLine(**line.model_dump(), x1=pitch.a[0], z1=pitch.a[1], x2=pitch.b[0], z2=pitch.b[1],
                                   football=line.line_id in football_ids))
    return out


def _fit(points: list[CalibrationPoint], width: int, height: int, d: PitchDimensions,
         lines: list[CalibrationLine] = (), size: SizeFit | None = None) -> CalibrationFit:
    """The manual homography, from the ground landmarks and drawn lines, and
    the pitch's length or width where ``size`` lets them be measured."""
    pairs = [Correspondence(landmark_id=p.landmark_id, u=p.u, v=p.v, x=p.x, z=p.z) for p in points if p.y == 0]
    drawn = [LineCorrespondence(**line.model_dump()) for line in lines]
    return solve(pairs, width, height, d, drawn, size)


def _manual_fit(points_in: list[CalibrationPointInput], lines_in: list[CalibrationLineInput], dims: PitchDimensions,
                size: SizeFit, width: int, height: int, prior: CameraPrior | None = None, football: str | None = None
                ) -> tuple[CalibrationFit, list[CalibrationPoint], list[CalibrationLine], PitchDimensions,
                           CameraModel | None]:
    """A manual fit, with the pitch size measured where the clicks and lines
    pin it down: the fit, the points and lines with their positions at the
    size it settled on, that size, and the camera behind it."""
    try:
        points = resolve_points(points_in, dims, width, height)
        lines = resolve_lines(lines_in, dims, width, height, football)
    except ValueError as exc:
        raise HTTPException(_UNPROCESSABLE, str(exc)) from None
    fit = _fit(points, width, height, dims, lines, size)
    fitted = fit.dimensions or dims
    if fitted != dims:
        points = resolve_points(points_in, fitted, width, height)
        lines = resolve_lines(lines_in, fitted, width, height, football)
    return fit, points, lines, fitted, _manual_camera(fit, points, width, height, fitted, prior)


def _manual_camera(fit: CalibrationFit, points: list[CalibrationPoint], width: int, height: int,
                   d: PitchDimensions, prior: CameraPrior | None = None) -> CameraModel | None:
    """The camera behind a manual fit: its homography over the visible pitch
    (so it agrees with the fitted pitch, drawn lines included, where nobody
    clicked), the ground clicks the fit kept as inliers, and every goal-frame
    click."""
    if fit.status != "ok" or fit.homography_pitch_to_image is None:
        return None
    inlier = {r.landmark_id for r in fit.residuals if r.inlier}
    clicks = [Click(p.landmark_id, p.u, p.v) for p in points if p.y != 0 or p.landmark_id in inlier]
    rating = None if fit.quality is None else fit.quality.rating
    model, _ = camera_for_points(np.array(fit.homography_pitch_to_image), width, height, d, clicks, prior,
                                 ground_rating=None if rating == "unchecked" else rating)
    return model


@router.get("/api/calibration/template")
def pitch_template(length: float | None = None, width: float | None = None,
                   football: Standard | None = None) -> PitchTemplate:
    """Landmarks and markings in pitch metres for the given pitch size, and
    the goal-frame landmarks above the ground; with a ``football`` standard,
    the football field's lines too, at its starting offset (the two fields
    centred, which is not measured)."""
    try:
        d = PitchDimensions(**{k: v for k, v in (("length", length), ("width", width)) if v is not None})
    except ValueError as exc:
        raise HTTPException(_UNPROCESSABLE, str(exc)) from None
    goal = [GoalLandmark(id=g.id, name=g.name, group=g.group, x=g.x, y=g.y, z=g.z) for g in landmarks_3d(d)]
    lines = list(straight_lines(d))
    if football is not None:
        from backend.vision.calibration.gridiron.template import field, pitch_lines

        lines += pitch_lines(field(football), d)
    return PitchTemplate(dimensions=d, landmarks=list(landmarks(d)), markings=list(markings(d)), goal_landmarks=goal,
                         lines=lines)


@router.post("/api/calibration/solve")
def solve_calibration(body: SolveRequest) -> ManualCalibration:
    fit, points, lines, dims, camera = _manual_fit(body.points, body.lines, body.dimensions, SizeFit(), body.width,
                                                   body.height)
    validation = None
    if points or lines:
        validation = manual_validation(None, None, None, fit.homography_pitch_to_image if fit.status == "ok" else None,
                                       dims, body.width, body.height, camera, points)
    return ManualCalibration(**fit.model_dump(), camera=camera, validation=validation)


def _frame_path(request: Request, incident_id: str) -> Path:
    try:
        return _store(request).frame_path(incident_id)
    except IncidentNotFoundError:
        raise HTTPException(status.HTTP_404_NOT_FOUND, "The incident's frame image is missing.") from None


@router.post("/api/incidents/{incident_id}/calibration/solve")
def solve_incident_calibration(incident_id: str, body: IncidentSolveRequest, request: Request) -> ManualCalibration:
    """Fit a manual calibration of the stored frame, with the camera behind
    it, and validate it against the frame's detected lines (found by the
    classical detector even when the automatic model is not installed).
    Nothing is saved."""
    incident = _incident(request, incident_id)
    w, h = incident.frame_image.width, incident.frame_image.height
    start, size = pitch_for(request, incident, body.dimensions)
    prior = camera_prior(_store(request), incident)
    football = _football_standard(request, incident)
    fit, points, lines, dims, camera = _manual_fit(body.points, body.lines, start, size, w, h, prior, football)
    validation = None
    if points or lines:
        homography = fit.homography_pitch_to_image if fit.status == "ok" else None
        validation = manual_validation(_automatic(request), incident.id, _frame_path(request, incident.id), homography,
                                       dims, w, h, camera, points, line_filter_for(request, incident),
                                       classical=football_for(request, incident) is not None)
    return ManualCalibration(**fit.model_dump(), camera=camera, validation=validation)


@router.get("/api/incidents/{incident_id}/calibration")
def get_calibration(incident_id: str, request: Request) -> CalibrationRecord:
    try:
        return _store(request).get_calibration(incident_id)
    except IncidentNotFoundError:
        raise HTTPException(status.HTTP_404_NOT_FOUND, "No calibration for this incident.") from None


@router.get("/api/calibration/automatic")
def automatic_calibration_status(request: Request) -> AutomaticCalibrationStatus:
    """Whether automatic calibration can run (its model is installed)."""
    return _automatic(request).status()


@router.post("/api/calibration/automatic/warm-up")
def warm_up_automatic_calibration(request: Request) -> AutomaticCalibrationStatus:
    """Start loading the automatic calibration's model in the background, so
    the first incident does not wait for it. Returns at once."""
    return _automatic(request).warm_up()


def camera_prior(store: IncidentStore, incident: IncidentRecord) -> CameraPrior | None:
    """Where other incidents from the same video put the camera, from their
    saved cameras rated good or usable; ``None`` when there are none."""
    positions, sources = [], []
    for summary in store.list():
        if summary.id == incident.id:
            continue
        try:
            record = store.get_calibration(summary.id)
        except (IncidentNotFoundError, ValueError):
            continue
        cam = record.camera
        if (record.frame.video_id != incident.video.video_id or cam is None or cam.status != "ok"
                or cam.pose is None or cam.quality is None or cam.quality.rating not in ("good", "usable")):
            continue
        positions.append(cam.pose.position_m)
        sources.append(summary.id)
    return prior_from_positions(positions, sources)


def _football_standard(request: Request, incident: IncidentRecord) -> str | None:
    football = football_for(request, incident)
    return None if football is None else football.standard


FOOTBALL_MANUAL = ("Automatic calibration is not available on a football field (the network takes yard lines for "
                   "soccer markings): calibrate manually; the line tool has the football lines.")


def _poor(result: HybridCalibration) -> bool:
    return result.status != "ok" or result.confidence == "low"


def _calibrate_automatically(
    request: Request, incident: IncidentRecord, dimensions: PitchDimensions, points: list[CalibrationPointInput],
    swap_ends: bool = False, lines_in: list[CalibrationLineInput] = (),
) -> tuple[HybridCalibration, list[CalibrationPoint], list[CalibrationLine]]:
    """The automatic calibration of the incident's frame, through the
    user's corrections (clicked landmarks, and straight lines drawn over
    where they really run), started from the camera track where the frame
    alone rates low (see the module docs). Not when the user swaps the
    ends: the track then disagrees with them.

    A length or width known for the video is held as given. On a football
    field (the video's setting) the football finder is used instead of the
    network (``gridiron``).
    """
    w, h = incident.frame_image.width, incident.frame_image.height
    store = _store(request)
    dimensions, size = pitch_for(request, incident, dimensions)
    known = (not size.length, not size.width)
    try:
        corrections = resolve_points(points, dimensions, w, h)
        # Soccer lines only: automatic calibration is not used on a football field.
        lines = resolve_lines(list(lines_in), dimensions, w, h)
    except ValueError as exc:
        raise HTTPException(_UNPROCESSABLE, str(exc)) from None
    try:
        frame = store.frame_path(incident.id)
        prior = camera_prior(store, incident)
        line_filter = line_filter_for(request, incident)
        service = _automatic(request)
        on_football = football_for(request, incident) is not None
        if on_football:
            # A football field: its own finder, never the network (which
            # takes yard lines for soccer markings).
            result = HybridCalibration(status="failed", image_width=w, image_height=h, model="none",
                                       warnings=[FOOTBALL_MANUAL])
        else:
            result = service.calibrate(incident.id, frame, dimensions, corrections, swap_ends=swap_ends,
                                       camera_prior=prior, line_filter=line_filter, known_size=known, lines=lines)
        marked = bool(corrections or lines)
        view = incident_shot_view(store, incident) if _poor(result) and not (swap_ends or on_football or marked) else None
        if view is not None:
            held = service.calibrate_from_shot(incident.id, frame, view, line_filter)
            if held.status == "ok":
                return held.model_copy(update={"warnings": [SHOT_NOTE, *held.warnings]}), corrections, lines
        if _poor(result) and not swap_ends and not on_football:
            start = incident_track_start(store, incident, dimensions)
            if start is not None:
                from_track = service.calibrate(incident.id, frame, dimensions, corrections, camera_prior=prior,
                                               track_start=start, line_filter=line_filter, known_size=known,
                                               lines=lines)
                if from_track.status == "ok" and from_track.hypothesis == "track":
                    result = from_track.model_copy(update={"warnings": [TRACK_START_NOTE, *from_track.warnings]})
                elif result.status == "ok":
                    result = result.model_copy(update={"warnings": [*result.warnings, TRACK_TRIED_NOTE]})
    except IncidentNotFoundError:
        raise HTTPException(status.HTTP_404_NOT_FOUND, "The incident's frame image is missing.") from None
    except AutomaticCalibrationUnavailable as exc:
        raise HTTPException(status.HTTP_503_SERVICE_UNAVAILABLE, str(exc)) from None
    except OSError as exc:
        raise HTTPException(status.HTTP_500_INTERNAL_SERVER_ERROR, f"Cannot read the frame: {exc}") from None
    return result, corrections, lines


@router.post("/api/incidents/{incident_id}/calibration/automatic")
def automatic_calibration(
    incident_id: str, body: AutomaticSolveRequest, request: Request
) -> AutomaticCalibrationResult:
    """Calibrate the incident's frame automatically, through the user's
    corrections if any, recover its camera and validate it. Nothing is
    saved."""
    incident = _incident(request, incident_id)
    result, corrections, _ = _calibrate_automatically(request, incident, body.dimensions, body.points,
                                                      body.swap_ends, body.lines)
    validation = automatic_validation(_automatic(request), incident.id, _frame_path(request, incident.id), result,
                                      _corrections_at(result, corrections, incident), line_filter_for(request, incident),
                                      classical=football_for(request, incident) is not None)
    return AutomaticCalibrationResult(**dict(result), validation=validation)


def _corrections_at(result: HybridCalibration, corrections: list[CalibrationPoint], incident: IncidentRecord
                    ) -> list[CalibrationPoint]:
    """The corrections' world positions at the pitch size the fit settled on."""
    if result.dimensions is None:
        return corrections
    return resolve_points([CalibrationPointInput(landmark_id=p.landmark_id, u=p.u, v=p.v) for p in corrections],
                          result.dimensions, incident.frame_image.width, incident.frame_image.height)


def _lines_at(result: HybridCalibration, lines: list[CalibrationLine], incident: IncidentRecord
              ) -> list[CalibrationLine]:
    """The drawn lines' pitch lines at the pitch size the fit settled on."""
    if result.dimensions is None or not lines:
        return lines
    return resolve_lines([CalibrationLineInput(**ln.model_dump(include={"line_id", "u1", "v1", "u2", "v2"}))
                          for ln in lines], result.dimensions, incident.frame_image.width,
                         incident.frame_image.height)


def _frame(incident: IncidentRecord) -> CalibrationFrame:
    return CalibrationFrame(
        video_id=incident.video.video_id,
        pts=incident.timing.pts,
        time_exact=incident.timing.time_exact,
        frame_index=incident.timing.frame_index,
        width=incident.frame_image.width,
        height=incident.frame_image.height,
    )


def _knowledge(image_to_pitch, dims: PitchDimensions, length_known: bool, width_known: bool,
               incident: IncidentRecord) -> PitchKnowledge:
    """What the calibration knows of the pitch's size, and which end the
    frame looks at: the goal line nearer the pitch under the bottom middle
    of the frame (``None`` when that is above the horizon)."""
    anchor = None
    if image_to_pitch is not None:
        w, h = incident.frame_image.width, incident.frame_image.height
        p = np.array(image_to_pitch) @ np.array([w / 2, 0.8 * h, 1.0])
        # Saved homographies give the visible pitch positive depth, which is
        # 1 / p[2] here: a point above the horizon has p[2] <= 0.
        if p[2] > 0 and np.isfinite(p).all():
            anchor = "left" if p[0] / p[2] < dims.length / 2 else "right"
    return PitchKnowledge(length_known=length_known, width_known=width_known, anchor_end=anchor)


def _stored_camera(camera: CameraModel | None) -> CameraModel | None:
    return None if camera is None else camera.model_copy(update={"projected_goal_frames": []})


def _automatic_record(request: Request, incident: IncidentRecord, body: SaveCalibrationRequest) -> CalibrationRecord:
    result, corrections, lines = _calibrate_automatically(request, incident, body.dimensions, body.points,
                                                          body.swap_ends, body.lines)
    if result.status != "ok" or result.dimensions is None:
        raise HTTPException(_UNPROCESSABLE, " ".join(result.warnings) or "No automatic calibration was found.")
    corrections = _corrections_at(result, corrections, incident)
    lines = _lines_at(result, lines, incident)
    validation = automatic_validation(_automatic(request), incident.id, _frame_path(request, incident.id), result,
                                      corrections, line_filter_for(request, incident),
                                      classical=football_for(request, incident) is not None)
    _, size = pitch_for(request, incident, body.dimensions)
    pitch = _knowledge(result.homography_image_to_pitch, result.dimensions,
                       bool(result.length_measured) or not size.length, bool(result.width_measured) or not size.width,
                       incident)
    return CalibrationRecord(
        incident_id=incident.id,
        method="automatic",
        pitch=pitch,
        updated_at=now_utc(),
        frame=_frame(incident),
        dimensions=result.dimensions,
        points=corrections,
        lines=lines,
        homography_pitch_to_image=result.homography_pitch_to_image,
        homography_image_to_pitch=result.homography_image_to_pitch,
        lens_k=result.lens_k,
        automatic=result.model_copy(update={"projected_markings": [], "projected_landmarks": [], "camera": None}),
        camera=_stored_camera(result.camera),
        validation=validation,
        models=getattr(_automatic(request), "models", list)(),
    )


def _manual_record(request: Request, incident: IncidentRecord, body: SaveCalibrationRequest) -> CalibrationRecord:
    w, h = incident.frame_image.width, incident.frame_image.height
    start, size = pitch_for(request, incident, body.dimensions)
    prior = camera_prior(_store(request), incident)
    football = _football_standard(request, incident)
    fit, points, lines, dims, camera = _manual_fit(body.points, body.lines, start, size, w, h, prior, football)
    if fit.status != "ok":
        raise HTTPException(_UNPROCESSABLE, " ".join(fit.warnings) or "The calibration could not be fitted.")
    fitted = fit.size
    pitch = _knowledge(fit.homography_image_to_pitch, dims,
                       fitted is not None and (fitted.length_measured or fitted.length_fixed),
                       fitted is not None and (fitted.width_measured or fitted.width_fixed), incident)
    validation = manual_validation(_automatic(request), incident.id, _frame_path(request, incident.id),
                                   fit.homography_pitch_to_image, dims, w, h, camera, points,
                                   line_filter_for(request, incident),
                                   classical=football_for(request, incident) is not None)
    return CalibrationRecord(
        incident_id=incident.id,
        updated_at=now_utc(),
        frame=_frame(incident),
        dimensions=dims,
        pitch=pitch,
        points=points,
        lines=lines,
        homography_pitch_to_image=fit.homography_pitch_to_image,
        homography_image_to_pitch=fit.homography_image_to_pitch,
        fit=fit.model_copy(update={"projected_markings": [], "projected_landmarks": []}),
        camera=_stored_camera(camera),
        validation=validation,
    )


def check_marks(request: Request, incident: IncidentRecord, body: SaveCalibrationRequest) -> None:
    """A 422 for points and lines that cannot be used (unknown, given twice,
    outside the frame), before anything is fitted to them."""
    w, h = incident.frame_image.width, incident.frame_image.height
    football = None if body.method == "automatic" else _football_standard(request, incident)
    try:
        resolve_points(body.points, body.dimensions, w, h)
        resolve_lines(body.lines, body.dimensions, w, h, football)
    except ValueError as exc:
        raise HTTPException(_UNPROCESSABLE, str(exc)) from None


@router.put("/api/incidents/{incident_id}/calibration")
def save_calibration(
    incident_id: str, body: SaveCalibrationRequest, request: Request
) -> CalibrationRecord:
    incident = _incident(request, incident_id)
    if body.method == "automatic":
        record = _automatic_record(request, incident, body)
    else:
        record = _manual_record(request, incident, body)
    return _save(request, incident, record)


def refit_video_calibrations(request: Request, video_id: str) -> tuple[list[str], list[str]]:
    """After the video's pitch size changed: fit each manual calibration of
    the video again from its points and lines, and save it (what was built
    on it is then out of date, as after any save); and list the automatic
    ones whose size no longer matches, to be calibrated again. Returns
    ``(refitted, outdated)`` incident IDs."""
    store = _store(request)
    refitted, outdated = [], []
    for summary in store.list():
        try:
            incident = store.get(summary.id)
            if incident.video.video_id != video_id:
                continue
            record = store.get_calibration(summary.id)
        except (IncidentNotFoundError, ValueError):
            continue
        if record.method == "automatic":
            known, _ = pitch_for(request, incident, record.dimensions)
            if (known.length, known.width) != (record.dimensions.length, record.dimensions.width):
                outdated.append(incident.id)
            continue
        body = SaveCalibrationRequest(
            points=[CalibrationPointInput(landmark_id=p.landmark_id, u=p.u, v=p.v) for p in record.points],
            lines=[CalibrationLineInput(**line.model_dump(include={"line_id", "u1", "v1", "u2", "v2"}))
                   for line in record.lines])
        try:
            _save(request, incident, _manual_record(request, incident, body))
        except HTTPException:
            outdated.append(incident.id)
            continue
        refitted.append(incident.id)
    return refitted, outdated


def _save(request: Request, incident: IncidentRecord, record: CalibrationRecord) -> CalibrationRecord:
    # The debug image is drawn with the overlay; the record keeps the numbers.
    validation = record.validation
    record = record.model_copy(update={"validation": None if validation is None else stored(validation)})
    try:
        before = _store(request).get_calibration(incident.id)
    except (IncidentNotFoundError, ValueError):
        before = None
    if before is not None and same_but_for_time(before, record):
        # The same pitch again keeps its time, so that nothing made from it is taken for out of date.
        record = record.model_copy(update={"updated_at": before.updated_at})
    saved = _store(request).save_calibration(record)
    if validation is not None:
        try:
            png = debug_png(_frame_path(request, incident.id), record_mapping(record), validation)
            _store(request).save_debug_image(incident.id, png)
        except OSError:
            pass  # the calibration is saved; only its picture is missing
    return saved


@router.get("/api/incidents/{incident_id}/calibration/debug.png")
def calibration_debug_image(incident_id: str, request: Request) -> FileResponse:
    """The saved calibration's debug image: detected and predicted lines,
    landmarks, world grid and residuals over the frame, with the decision
    and the reprojection errors."""
    try:
        path = _store(request).debug_image_path(incident_id)
    except IncidentNotFoundError:
        raise HTTPException(status.HTTP_404_NOT_FOUND, "No debug image for this incident.") from None
    return FileResponse(path, media_type="image/png", headers={"Cache-Control": "no-cache"})

"""Calibration routes: the pitch template, live fitting, and per-incident storage.

``POST /api/calibration/solve`` is stateless so the UI can refit on every
click. ``POST /api/incidents/{id}/calibration/automatic`` calibrates the
stored frame automatically, refitted through any corrections the user has
clicked; the first call for a frame runs the detectors, later ones reuse
them. ``PUT /api/incidents/{id}/calibration`` fits again on the server, by
either method, and saves the result next to the frame.
"""

from __future__ import annotations

from fastapi import APIRouter, HTTPException, Request, status

from backend.vision.calibration import (
    CalibrationFit,
    Correspondence,
    PitchDimensions,
    landmark_map,
    landmarks,
    markings,
    solve,
)
from backend.vision.calibration.hybrid_calibration.models import HybridCalibration

from .automatic_calibration import AutomaticCalibrationService, AutomaticCalibrationUnavailable
from .calibration_models import (
    AutomaticCalibrationStatus,
    AutomaticSolveRequest,
    CalibrationFrame,
    CalibrationPoint,
    CalibrationPointInput,
    CalibrationRecord,
    PitchTemplate,
    SaveCalibrationRequest,
    SolveRequest,
)
from .incident_models import IncidentRecord
from .incident_store import IncidentNotFoundError, IncidentStore, now_utc

router = APIRouter(tags=["calibration"])
_UNPROCESSABLE = 422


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
    """Attach each landmark's pitch position and check the clicks."""
    known = landmark_map(dimensions)
    seen: set[str] = set()
    out = []
    for point in points:
        landmark = known.get(point.landmark_id)
        if landmark is None:
            raise ValueError(f"Unknown landmark {point.landmark_id!r}.")
        if point.landmark_id in seen:
            raise ValueError(f"Landmark {point.landmark_id!r} is used more than once.")
        if not (0 <= point.u <= width and 0 <= point.v <= height):
            raise ValueError(f"Point ({point.u}, {point.v}) is outside the {width}x{height} frame.")
        seen.add(point.landmark_id)
        out.append(CalibrationPoint(**point.model_dump(), x=landmark.x, z=landmark.z))
    return out


def _fit(points: list[CalibrationPoint], width: int, height: int, d: PitchDimensions) -> CalibrationFit:
    pairs = [Correspondence(landmark_id=p.landmark_id, u=p.u, v=p.v, x=p.x, z=p.z) for p in points]
    return solve(pairs, width, height, d)


@router.get("/api/calibration/template")
def pitch_template(length: float | None = None, width: float | None = None) -> PitchTemplate:
    """Landmarks and markings in pitch metres for the given pitch size."""
    try:
        d = PitchDimensions(**{k: v for k, v in (("length", length), ("width", width)) if v is not None})
    except ValueError as exc:
        raise HTTPException(_UNPROCESSABLE, str(exc)) from None
    return PitchTemplate(dimensions=d, landmarks=list(landmarks(d)), markings=list(markings(d)))


@router.post("/api/calibration/solve")
def solve_calibration(body: SolveRequest) -> CalibrationFit:
    try:
        points = resolve_points(body.points, body.dimensions, body.width, body.height)
    except ValueError as exc:
        raise HTTPException(_UNPROCESSABLE, str(exc)) from None
    return _fit(points, body.width, body.height, body.dimensions)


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


def _calibrate_automatically(
    request: Request, incident: IncidentRecord, dimensions: PitchDimensions, points: list[CalibrationPointInput]
) -> tuple[HybridCalibration, list[CalibrationPoint]]:
    w, h = incident.frame_image.width, incident.frame_image.height
    try:
        corrections = resolve_points(points, dimensions, w, h)
    except ValueError as exc:
        raise HTTPException(_UNPROCESSABLE, str(exc)) from None
    try:
        frame = _store(request).frame_path(incident.id)
        result = _automatic(request).calibrate(incident.id, frame, dimensions, corrections)
    except IncidentNotFoundError:
        raise HTTPException(status.HTTP_404_NOT_FOUND, "The incident's frame image is missing.") from None
    except AutomaticCalibrationUnavailable as exc:
        raise HTTPException(status.HTTP_503_SERVICE_UNAVAILABLE, str(exc)) from None
    except OSError as exc:
        raise HTTPException(status.HTTP_500_INTERNAL_SERVER_ERROR, f"Cannot read the frame: {exc}") from None
    return result, corrections


@router.post("/api/incidents/{incident_id}/calibration/automatic")
def automatic_calibration(
    incident_id: str, body: AutomaticSolveRequest, request: Request
) -> HybridCalibration:
    """Calibrate the incident's frame automatically, through the user's
    corrections if any. Nothing is saved."""
    result, _ = _calibrate_automatically(request, _incident(request, incident_id), body.dimensions, body.points)
    return result


def _frame(incident: IncidentRecord) -> CalibrationFrame:
    return CalibrationFrame(
        video_id=incident.video.video_id,
        pts=incident.timing.pts,
        time_exact=incident.timing.time_exact,
        frame_index=incident.timing.frame_index,
        width=incident.frame_image.width,
        height=incident.frame_image.height,
    )


def _automatic_record(request: Request, incident: IncidentRecord, body: SaveCalibrationRequest) -> CalibrationRecord:
    result, corrections = _calibrate_automatically(request, incident, body.dimensions, body.points)
    if result.status != "ok" or result.dimensions is None:
        raise HTTPException(_UNPROCESSABLE, " ".join(result.warnings) or "No automatic calibration was found.")
    w, h = incident.frame_image.width, incident.frame_image.height
    # The corrections' pitch positions at the pitch size the fit settled on.
    corrections = resolve_points(
        [CalibrationPointInput(landmark_id=p.landmark_id, u=p.u, v=p.v) for p in corrections],
        result.dimensions, w, h,
    )
    return CalibrationRecord(
        incident_id=incident.id,
        method="automatic",
        updated_at=now_utc(),
        frame=_frame(incident),
        dimensions=result.dimensions,
        points=corrections,
        homography_pitch_to_image=result.homography_pitch_to_image,
        homography_image_to_pitch=result.homography_image_to_pitch,
        lens_k=result.lens_k,
        automatic=result.model_copy(update={"projected_markings": [], "projected_landmarks": []}),
    )


def _manual_record(incident: IncidentRecord, body: SaveCalibrationRequest) -> CalibrationRecord:
    w, h = incident.frame_image.width, incident.frame_image.height
    try:
        points = resolve_points(body.points, body.dimensions, w, h)
    except ValueError as exc:
        raise HTTPException(_UNPROCESSABLE, str(exc)) from None
    fit = _fit(points, w, h, body.dimensions)
    if fit.status != "ok":
        raise HTTPException(_UNPROCESSABLE, " ".join(fit.warnings) or "The calibration could not be fitted.")
    return CalibrationRecord(
        incident_id=incident.id,
        updated_at=now_utc(),
        frame=_frame(incident),
        dimensions=body.dimensions,
        points=points,
        homography_pitch_to_image=fit.homography_pitch_to_image,
        homography_image_to_pitch=fit.homography_image_to_pitch,
        fit=fit.model_copy(update={"projected_markings": [], "projected_landmarks": []}),
    )


@router.put("/api/incidents/{incident_id}/calibration")
def save_calibration(
    incident_id: str, body: SaveCalibrationRequest, request: Request
) -> CalibrationRecord:
    incident = _incident(request, incident_id)
    if body.method == "automatic":
        record = _automatic_record(request, incident, body)
    else:
        record = _manual_record(incident, body)
    return _store(request).save_calibration(record)

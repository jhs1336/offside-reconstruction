"""Calibration routes: the pitch template, live fitting, and per-incident storage.

``POST /api/calibration/solve`` is stateless so the UI can refit on every
click. ``PUT /api/incidents/{id}/calibration`` fits again on the server
against the stored frame size and saves the result next to the frame.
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

from .calibration_models import (
    CalibrationFrame,
    CalibrationPoint,
    CalibrationPointInput,
    CalibrationRecord,
    PitchTemplate,
    SaveCalibrationRequest,
    SolveRequest,
)
from .incident_store import IncidentNotFoundError, IncidentStore, now_utc

router = APIRouter(tags=["calibration"])
_UNPROCESSABLE = 422


def _store(request: Request) -> IncidentStore:
    return request.app.state.incident_store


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


@router.put("/api/incidents/{incident_id}/calibration")
def save_calibration(
    incident_id: str, body: SaveCalibrationRequest, request: Request
) -> CalibrationRecord:
    store = _store(request)
    try:
        incident = store.get(incident_id)
    except IncidentNotFoundError:
        raise HTTPException(status.HTTP_404_NOT_FOUND, "Unknown incident id.") from None
    w, h = incident.frame_image.width, incident.frame_image.height
    try:
        points = resolve_points(body.points, body.dimensions, w, h)
    except ValueError as exc:
        raise HTTPException(_UNPROCESSABLE, str(exc)) from None
    fit = _fit(points, w, h, body.dimensions)
    if fit.status != "ok":
        raise HTTPException(_UNPROCESSABLE, " ".join(fit.warnings) or "The calibration could not be fitted.")
    record = CalibrationRecord(
        incident_id=incident.id,
        updated_at=now_utc(),
        frame=CalibrationFrame(
            video_id=incident.video.video_id,
            pts=incident.timing.pts,
            time_exact=incident.timing.time_exact,
            frame_index=incident.timing.frame_index,
            width=w,
            height=h,
        ),
        dimensions=body.dimensions,
        points=points,
        fit=fit.model_copy(update={"projected_markings": [], "projected_landmarks": []}),
    )
    return store.save_calibration(record)

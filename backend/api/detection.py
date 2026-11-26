"""Detection routes: find the people and the ball in a stored incident frame.

``POST /api/incidents/{id}/detection`` runs the detector on the incident's
stored frame (the original video frame at full resolution) and saves the
result beside it as ``detections.json``, with a debug image (``GET
.../detection/debug.png``). Running it again replaces both. Every box and
mask is in the frame's original pixels.
"""

from __future__ import annotations

from fastapi import APIRouter, HTTPException, Request, status
from fastapi.responses import FileResponse

from backend.vision.detection.overlay import png

from .automatic_calibration import read_frame
from .detection_models import DetectionFrame, DetectionRecord, DetectionStatus
from .detection_service import DetectionService, DetectionUnavailable
from .incident_store import DETECTIONS_DEBUG_NAME, IncidentNotFoundError, IncidentStore, now_utc

router = APIRouter(tags=["detection"])


def _store(request: Request) -> IncidentStore:
    return request.app.state.incident_store


def _service(request: Request) -> DetectionService:
    return request.app.state.detection


@router.get("/api/detection")
def detection_status(request: Request) -> DetectionStatus:
    """Whether detection can run here, and whether it identifies roles."""
    return _service(request).status()


@router.post("/api/detection/warm-up")
def warm_up_detection(request: Request) -> DetectionStatus:
    """Start loading the detector in the background, so the first frame does
    not wait for it."""
    return _service(request).warm_up()


@router.post("/api/incidents/{incident_id}/detection")
def detect_incident(incident_id: str, request: Request) -> DetectionRecord:
    store = _store(request)
    try:
        incident = store.get(incident_id)
        frame_path = store.frame_path(incident_id)
    except IncidentNotFoundError:
        raise HTTPException(status.HTTP_404_NOT_FOUND, "Unknown incident id.") from None
    try:
        result = _service(request).detect(frame_path)
    except DetectionUnavailable as exc:
        raise HTTPException(status.HTTP_503_SERVICE_UNAVAILABLE, str(exc)) from None
    if result.image.pixel_sha256 != incident.frame_image.pixel_sha256:
        # The stored PNG is lossless, so this means the file was changed.
        raise HTTPException(status.HTTP_409_CONFLICT,
                            "The stored frame image does not match the incident's pixel hash.")
    record = DetectionRecord(
        incident_id=incident_id,
        created_at=now_utc(),
        frame=DetectionFrame(pts=incident.timing.pts, time_exact=incident.timing.time_exact,
                             frame_index=incident.timing.frame_index,
                             pixel_sha256=incident.frame_image.pixel_sha256),
        result=result,
    )
    debug = png(read_frame(frame_path), result)
    return store.save_detections(record, debug)


@router.get("/api/incidents/{incident_id}/detection")
def get_detections(incident_id: str, request: Request) -> DetectionRecord:
    try:
        return _store(request).get_detections(incident_id)
    except IncidentNotFoundError:
        raise HTTPException(status.HTTP_404_NOT_FOUND, "No detections for this incident.") from None


@router.get("/api/incidents/{incident_id}/detection/debug.png")
def detection_debug_image(incident_id: str, request: Request) -> FileResponse:
    """The saved detections drawn over the frame: boxes, masks, classes and scores."""
    try:
        path = _store(request).debug_image_path(incident_id, DETECTIONS_DEBUG_NAME)
    except IncidentNotFoundError:
        raise HTTPException(status.HTTP_404_NOT_FOUND, "No detections for this incident.") from None
    return FileResponse(path, media_type="image/png")

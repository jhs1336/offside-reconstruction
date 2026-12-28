"""Detection routes: find the people and the ball in a stored incident frame.

``POST /api/incidents/{id}/detection`` runs the detector on the incident's
stored frame (the original video frame at full resolution) and saves the
result beside it as ``detections.json``, with a debug image (``GET
.../detection/debug.png``). Running it again replaces both, keeping the
user's role corrections on the people they still match. Every box and mask
is in the frame's original pixels.

When the incident has a calibration of this same frame, the detector gets
each person's pitch position, which tells goalkeepers (in a penalty area)
from referees. Calibrating after detecting does not change saved
detections: detect again.

``PUT .../detection/detections/{detection_id}/role`` sets a person's role
by hand (player, goalkeeper, referee or other person); ``DELETE`` on the
same path goes back to the automatic role (``detection_corrections``).

A player merged into whoever they stand behind comes back when the tracks around
the frame show both (``put_back``): here when there are tracks already, else when
tracking ends.

``POST .../detection/by-hand`` is the way on when the detector cannot run
here or fails: it saves that nobody was looked for, so that everyone and the
ball can be placed by hand (``selection``). It never replaces what was found.
"""

from __future__ import annotations

from fastapi import APIRouter, Depends, HTTPException, Request, status
from fastapi.responses import FileResponse

from backend.vision.detection import DetectorInfo, FrameDetections, ImageInfo
from backend.vision.detection.overlay import png

from .automatic_calibration import read_frame
from .cached_models import same_but_for_time
from .calibration_models import CalibrationRecord
from .detection_corrections import CorrectionError, carry_over, set_role
from .detection_models import DetectionFrame, DetectionRecord, DetectionStatus, RoleChange
from .detection_service import DetectionService, DetectionUnavailable, pitch_frame
from .gpu import bodies_aside
from .incident_models import IncidentRecord
from .incident_store import DETECTIONS_DEBUG_NAME, IncidentNotFoundError, IncidentStore, now_utc
from .put_back import after_detecting, follow_on_tracks, take_over
from . import verdict
from .workspace import follow_people, new_keys

router = APIRouter(tags=["detection"])

#: The detector's name in a record nothing was looked for in.
BY_HAND = "by hand"


def _store(request: Request) -> IncidentStore:
    return request.app.state.incident_store


def _service(request: Request) -> DetectionService:
    return request.app.state.detection


@router.get("/api/detection")
def detection_status(request: Request) -> DetectionStatus:
    """Whether detection can run here, and whether it identifies roles."""
    return _service(request).status()


@router.post("/api/detection/warm-up", dependencies=[Depends(bodies_aside)])
def warm_up_detection(request: Request) -> DetectionStatus:
    """Start loading the detector in the background, so the first frame does
    not wait for it."""
    return _service(request).warm_up()


@router.post("/api/incidents/{incident_id}/detection", dependencies=[Depends(bodies_aside)])
def detect_incident(incident_id: str, request: Request) -> DetectionRecord:
    store = _store(request)
    try:
        incident = store.get(incident_id)
        frame_path = store.frame_path(incident_id)
    except IncidentNotFoundError:
        raise HTTPException(status.HTTP_404_NOT_FOUND, "Unknown incident id.") from None
    calibration = _calibration_of_frame(store, incident)
    try:
        result = _service(request).detect(frame_path, pitch_frame(calibration) if calibration else None)
    except DetectionUnavailable as exc:
        raise HTTPException(status.HTTP_503_SERVICE_UNAVAILABLE, str(exc)) from None
    if result.image.pixel_sha256 != incident.frame_image.pixel_sha256:
        # The stored PNG is lossless, so this means the file was changed.
        raise HTTPException(status.HTTP_409_CONFLICT,
                            "The stored frame image does not match the incident's pixel hash.")
    with store.people:
        saved = _save_found(store, request, incident, calibration, result)
    follow_on_tracks(store, incident_id)
    return saved


def _save_found(store: IncidentStore, request: Request, incident: IncidentRecord, calibration: CalibrationRecord | None,
                result: FrameDetections) -> DetectionRecord:
    """What was found, with what the user said about the people found before,
    and the players the tracks bring back."""
    incident_id, corrected_at = incident.id, None
    previous = _previous(store, incident_id, incident)
    lost = 0
    if previous is not None:
        result, lost = carry_over(previous.result, result)
    result, instead = after_detecting(store, incident_id, incident.timing.frame_index, result)
    if previous is not None:
        if any(d.source == "corrected" for d in result.detections):
            corrected_at = previous.corrected_at or now_utc()
        if lost:
            note = (f"{lost} earlier role correction{'s' if lost > 1 else ''} could not be matched to the new "
                    f"detections and {'were' if lost > 1 else 'was'} dropped.")
            result = result.model_copy(update={"warnings": [*result.warnings, note]})
        moved = {**new_keys(previous.result, result), **{p.key: d.id for p, d in instead}}
        request.app.state.answer_history.follow_people(incident_id, moved)
        verdict.follow_people(store, incident_id, moved)
        nameless = follow_people(store, incident_id, moved)
        if nameless:
            result = result.model_copy(update={"warnings": [*result.warnings, (
                f"{nameless} name{'s' if nameless > 1 else ''} you gave could not be matched to anyone found now and "
                f"{'were' if nameless > 1 else 'was'} dropped.")]})
    record = DetectionRecord(
        incident_id=incident_id,
        created_at=now_utc(),
        frame=DetectionFrame(pts=incident.timing.pts, time_exact=incident.timing.time_exact,
                             frame_index=incident.timing.frame_index,
                             pixel_sha256=incident.frame_image.pixel_sha256),
        calibration_updated_at=calibration.updated_at if calibration is not None else None,
        corrected_at=corrected_at,
        result=result,
    )
    if previous is not None and same_but_for_time(
            previous, record.model_copy(update={"calibration_updated_at": previous.calibration_updated_at})):
        # The same people again keep their time, so that nothing made from them is taken for out of date.
        record = record.model_copy(update={"created_at": previous.created_at})
    saved = store.save_detections(record, png(read_frame(store.frame_path(incident_id)), record.result))
    take_over(store, incident_id, instead)
    return saved


@router.post("/api/incidents/{incident_id}/detection/by-hand")
def place_by_hand(incident_id: str, request: Request) -> DetectionRecord:
    """Go on without the detector: nobody is found, and everyone is added by
    hand. What was found in this frame before stays."""
    store = _store(request)
    try:
        incident = store.get(incident_id)
        frame_path = store.frame_path(incident_id)
    except IncidentNotFoundError:
        raise HTTPException(status.HTTP_404_NOT_FOUND, "Unknown incident id.") from None
    previous = _previous(store, incident_id, incident)
    if previous is not None:
        return previous
    frame, now = incident.frame_image, now_utc()
    result = FrameDetections(
        created_at=now, image=ImageInfo(width=frame.width, height=frame.height, pixel_sha256=frame.pixel_sha256),
        detector=DetectorInfo(name=BY_HAND, package="none", package_version=None, device="none", models=[],
                              keep_threshold=1.0, classes=[]), detections=[], elapsed_s=0.0)
    record = DetectionRecord(
        incident_id=incident_id, created_at=now, frame=DetectionFrame(
            pts=incident.timing.pts, time_exact=incident.timing.time_exact, frame_index=incident.timing.frame_index,
            pixel_sha256=frame.pixel_sha256), result=result)
    return store.save_detections(record, png(read_frame(frame_path), result))


def _calibration_of_frame(store: IncidentStore, incident: IncidentRecord) -> CalibrationRecord | None:
    """The incident's calibration, if it has one of this same frame."""
    try:
        calibration = store.get_calibration(incident.id)
    except IncidentNotFoundError:
        return None
    frame = calibration.frame
    if (frame.pts != incident.timing.pts or frame.width != incident.frame_image.width
            or frame.height != incident.frame_image.height):
        return None
    return calibration


def _previous(store: IncidentStore, incident_id: str, incident: IncidentRecord) -> DetectionRecord | None:
    """The saved detections of this same frame, if any."""
    try:
        record = store.get_detections(incident_id)
    except (IncidentNotFoundError, ValueError):
        return None
    return record if record.frame.pixel_sha256 == incident.frame_image.pixel_sha256 else None


def _change_role(incident_id: str, detection_id: str, role, request: Request) -> DetectionRecord:
    store = _store(request)
    with store.people:
        try:
            record = store.get_detections(incident_id)
            frame_path = store.frame_path(incident_id)
        except IncidentNotFoundError:
            raise HTTPException(status.HTTP_404_NOT_FOUND, "No detections for this incident.") from None
        try:
            result = set_role(record.result, detection_id, role)
        except KeyError:
            raise HTTPException(status.HTTP_404_NOT_FOUND, "No such detection.") from None
        except CorrectionError as exc:
            raise HTTPException(422, str(exc)) from None
        now, corrected = now_utc(), any(d.source == "corrected" for d in result.detections)
        others = {d.id for d in result.detections} != {d.id for d in record.result.detections}
        # Somebody more, or fewer: their feet and landmarks are still to be found.
        saved = store.save_detections(record.model_copy(update={
            "result": result, "corrected_at": now if corrected else None,
            "created_at": now if others else record.created_at}), png(read_frame(frame_path), result))
    if others:
        follow_on_tracks(store, incident_id)
    return saved


@router.put("/api/incidents/{incident_id}/detection/detections/{detection_id}/role")
def correct_role(incident_id: str, detection_id: str, body: RoleChange, request: Request) -> DetectionRecord:
    """Set a detected person's role by hand."""
    return _change_role(incident_id, detection_id, body.class_name, request)


@router.delete("/api/incidents/{incident_id}/detection/detections/{detection_id}/role")
def reset_role(incident_id: str, detection_id: str, request: Request) -> DetectionRecord:
    """Undo a hand correction: back to the automatic role."""
    return _change_role(incident_id, detection_id, None, request)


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

"""Incident routes: store a selected frame with its timing and annotations,
then reopen it and check it against the source video.

The client sends only a video ID and a PTS. Every timing value in the record
comes from the backend's frame index, so original timing is never rounded.
"""

from __future__ import annotations

import os
from fractions import Fraction
from typing import Annotated

import numpy as np
from fastapi import APIRouter, HTTPException, Query, Request, Response, status
from fastapi.responses import FileResponse
from PIL import Image

from backend.vision.video import (
    FrameDecodeError,
    FrameNotFoundError,
    Rational,
    encode_image,
    fingerprint_file,
    pixel_sha256,
    thumbnail,
)

from .chosen_videos import readable
from .features import features_of
from .incident_models import (
    AnnotationsInput,
    CandidateReceiver,
    CandidateRecord,
    CreateIncidentRequest,
    FrameImageRecord,
    IncidentRecord,
    IncidentSummary,
    IncidentVerification,
    TimingRecord,
    VideoRecord,
)
from .incident_store import (
    IncidentNotFoundError,
    IncidentStore,
    build_annotations,
    new_incident_id,
    now_utc,
)
from .media import MediaAccessError, MediaPathError, find_video, resolve_local_path
from .schemas import VideoSummary
from .video_registry import VideoEntry, VideoNotFoundError, VideoNotReadyError, VideoRegistry
from .videos import video_summary

router = APIRouter(prefix="/api/incidents", tags=["incidents"])
_UNPROCESSABLE = 422


def _store(request: Request) -> IncidentStore:
    return request.app.state.incident_store


def _registry(request: Request) -> VideoRegistry:
    return request.app.state.video_registry


def _record(request: Request, incident_id: str) -> IncidentRecord:
    try:
        return _store(request).get(incident_id)
    except IncidentNotFoundError:
        raise HTTPException(status.HTTP_404_NOT_FOUND, "Unknown incident id.") from None


def _exact(value: Fraction) -> str:
    return f"{value.numerator}/{value.denominator}"


def _ready_entry(request: Request, video_id: str) -> VideoEntry:
    try:
        return _registry(request).ready(video_id)
    except VideoNotFoundError:
        raise HTTPException(status.HTTP_404_NOT_FOUND, "Unknown video id.") from None
    except VideoNotReadyError as exc:
        raise HTTPException(status.HTTP_409_CONFLICT, str(exc)) from None


def _candidate(request: Request, body: CreateIncidentRequest, position: int) -> CandidateRecord | None:
    """The scan's touch the frame was chosen from, as stored (not as the
    client says)."""
    if body.candidate is None:
        return None
    from .video_store import ScanNotFoundError

    store = request.app.state.video_store
    try:
        chunks = store.chunks(body.video_id, body.candidate.scan_id)
    except ScanNotFoundError:
        chunks = []
    touch = next((t for c in chunks for t in c.touches if t.id == body.candidate.touch_id), None)
    if touch is None:
        raise HTTPException(_UNPROCESSABLE, "That suggested touch is not in the video's scans.")
    refined = touch.refinement
    frame = next((f for f in refined.frames if f.frame_index == position), None) if refined is not None else None
    seen = frame is not None and frame.ball is not None and frame.ball_source in ("detected", "weak")
    return CandidateRecord(scan_id=body.candidate.scan_id, touch_id=touch.id,
                           suggested_frame_index=touch.frame_index, suggested_pts=touch.pts,
                           confidence=touch.confidence, kind=touch.kind, part=touch.part,
                           offset_frames=position - touch.frame_index,
                           stage1_frame_index=touch.stage1_frame_index,
                           candidate_frames=list(refined.candidates) if refined is not None else [],
                           chosen_probability=frame.probability if frame is not None else None,
                           ball=frame.ball if seen else None, ball_source=frame.ball_source if seen else None,
                           receiver=_receiver(chunks, touch.id))


def _know_receiver(request: Request, record: IncidentRecord) -> None:
    """An incident from before the scan's receiver was kept with it gets it from
    the scan, while that is still there."""
    c = record.candidate
    if c is None or c.receiver is not None:
        return
    from .video_store import ScanNotFoundError

    try:
        told = _receiver(request.app.state.video_store.chunks(record.video.video_id, c.scan_id), c.touch_id)
    except (ScanNotFoundError, OSError, ValueError):
        return
    if told is not None:
        _store(request).keep_receiver(record.id, told)


def _receiver(chunks, touch_id: str) -> CandidateReceiver | None:
    """Whom the scan had the pass that starts with this touch for."""
    played = next((p for c in chunks for p in c.passes or () if p.touch_id == touch_id), None)
    if played is None or played.receiver is None or played.receiver.box is None or played.receiver_probability is None:
        return None
    told = next((o for o in played.options if o.person == played.receiver), None)
    return CandidateReceiver(box=tuple(played.receiver.box), probability=played.receiver_probability,
                             angle_deg=told.angle_deg if told is not None else 0.0, miss_m=told.miss_m if told is not None else 0.0)


@router.post("", status_code=status.HTTP_201_CREATED)
def create_incident(body: CreateIncidentRequest, request: Request) -> IncidentRecord:
    entry = _ready_entry(request, body.video_id)
    probe, reader = entry.probe, entry.reader
    index = reader.index
    try:
        frame = reader.frame(body.pts)
    except FrameNotFoundError as exc:
        raise HTTPException(status.HTTP_404_NOT_FOUND, str(exc)) from None
    except FrameDecodeError as exc:
        raise HTTPException(status.HTTP_500_INTERNAL_SERVER_ERROR, str(exc)) from None

    # Refuse to store a frame from a file that changed after it was probed.
    try:
        stat = os.stat(entry.path)
        current = fingerprint_file(entry.path)
    except OSError as exc:
        raise HTTPException(status.HTTP_409_CONFLICT, f"Cannot read the video: {exc}") from None
    if current != entry.fingerprint:
        raise HTTPException(
            status.HTTP_409_CONFLICT,
            "The video file changed after it was loaded. Load it again before selecting.",
        )

    height, width = frame.image.shape[:2]
    try:
        annotations = build_annotations(body.annotations, width, height)
    except ValueError as exc:
        raise HTTPException(_UNPROCESSABLE, str(exc)) from None

    candidate = _candidate(request, body, frame.position)
    timing = probe.frame_timing
    record = IncidentRecord(
        id=new_incident_id(),
        created_at=now_utc(),
        selection_method="automatic_candidate_confirmed" if candidate is not None else "manual_frame_selection",
        candidate=candidate,
        video=VideoRecord(
            video_id=entry.id,
            source_path=str(entry.path),
            file_name=entry.path.name,
            size_bytes=stat.st_size,
            modified_time_ns=stat.st_mtime_ns,
            fingerprint=entry.fingerprint,
            container_format=probe.container.format_name,
            codec_name=probe.video.codec_name,
            pixel_format=probe.video.pixel_format,
            width=probe.video.width,
            height=probe.video.height,
            stream_index=probe.video.index,
            probe_tool=probe.tool,
        ),
        timing=TimingRecord(
            pts=frame.pts,
            time_base=Rational.from_fraction(index.time_base),
            time_exact=_exact(frame.time),
            time_s=frame.time_s,
            frame_index=frame.position,
            frame_count=len(index),
            stream_start_pts=probe.video.start_pts,
            first_frame_pts=index.first_pts,
            measured_frame_rate=timing.measured_frame_rate,
            is_variable_frame_rate=timing.is_variable_frame_rate,
        ),
        frame_image=FrameImageRecord(
            width=width, height=height, pixel_sha256=pixel_sha256(frame.image)
        ),
        annotations=annotations,
    )
    return _store(request).create(record, encode_image(frame.image, "png"))


@router.get("")
def list_incidents(request: Request) -> list[IncidentSummary]:
    names = request.app.state.projects.names()
    return [s.model_copy(update={"name": names.get(s.id)}) for s in _store(request).list()]


@router.get("/{incident_id}")
def get_incident(incident_id: str, request: Request) -> IncidentRecord:
    return _record(request, incident_id)


@router.get("/{incident_id}/frame", response_class=FileResponse)
def incident_frame(incident_id: str, request: Request) -> FileResponse:
    """The stored frame exactly as it was decoded (lossless PNG)."""
    try:
        path = _store(request).frame_path(incident_id)
    except IncidentNotFoundError:
        raise HTTPException(status.HTTP_404_NOT_FOUND, "Unknown incident id.") from None
    return FileResponse(path, media_type="image/png")


@router.get("/{incident_id}/thumbnail", response_class=Response)
def incident_thumbnail(
    incident_id: str, request: Request, size: Annotated[int, Query(ge=16, le=1024)] = 480
) -> Response:
    """The stored frame as a JPEG whose longer side is at most ``size`` pixels."""
    try:
        path = _store(request).frame_path(incident_id)
    except IncidentNotFoundError:
        raise HTTPException(status.HTTP_404_NOT_FOUND, "Unknown incident id.") from None
    with Image.open(path) as image:
        small = thumbnail(np.asarray(image.convert("RGB")), size)
    # A stored frame never changes.
    return Response(encode_image(small.image, "jpeg", 82), media_type="image/jpeg",
                    headers={"Cache-Control": "private, max-age=86400"})


@router.put("/{incident_id}/annotations")
def update_annotations(
    incident_id: str, body: AnnotationsInput, request: Request
) -> IncidentRecord:
    """Replace the incident's manual annotations. Timing and image never change."""
    try:
        return _store(request).update_annotations(incident_id, body)
    except IncidentNotFoundError:
        raise HTTPException(status.HTTP_404_NOT_FOUND, "Unknown incident id.") from None
    except ValueError as exc:
        raise HTTPException(_UNPROCESSABLE, str(exc)) from None


@router.post("/{incident_id}/open")
def open_incident_video(incident_id: str, request: Request) -> VideoSummary:
    """Load the incident's source video again so its frames can be inspected.

    Poll ``GET /api/videos/{id}`` until ready, then call ``verify``. A video
    that was moved or renamed within the allowed folders is found again.
    """
    record = _record(request, incident_id)
    roots = readable(request.app.state)
    try:
        path = resolve_local_path(record.video.source_path, roots)
    except (MediaAccessError, MediaPathError) as exc:
        path = find_video(roots, record.video.video_id, record.video.source_path, record.video.size_bytes)
        if path is None:
            # Where the user can show where it is, that is what they need to hear of it.
            why = (f"{record.video.file_name} is not where it was ({record.video.source_path})."
                   if features_of(request.app).choose_files else None)
            if isinstance(exc, MediaAccessError):
                raise HTTPException(status.HTTP_403_FORBIDDEN, why or str(exc)) from None
            raise HTTPException(status.HTTP_409_CONFLICT, why or f"Source video unavailable: {exc}") from None
        _store(request).move_video(incident_id, path)
    _know_receiver(request, record)
    try:
        return video_summary(_registry(request).register(path, "local_path"))
    except OSError as exc:
        raise HTTPException(status.HTTP_409_CONFLICT, f"Cannot read the video: {exc}") from None


@router.get("/{incident_id}/verify")
def verify_incident(incident_id: str, video_id: str, request: Request) -> IncidentVerification:
    """Check a reopened video against the stored incident.

    Compares the content ID, the frame index of the stored PTS, and the
    pixels of the re-decoded frame with the stored pixel hash.
    """
    record = _record(request, incident_id)
    try:
        entry = _registry(request).get(video_id)
    except VideoNotFoundError:
        raise HTTPException(status.HTTP_404_NOT_FOUND, "Unknown video id.") from None

    same_video = entry.id == record.video.video_id
    if entry.status == "probing":
        return IncidentVerification(
            status="probing", video_id=entry.id, same_video=same_video,
            same_pixels=None, frame_index=None, messages=[],
        )
    if entry.status == "failed" or entry.reader is None:
        return IncidentVerification(
            status="failed", video_id=entry.id, same_video=same_video, same_pixels=None,
            frame_index=None, messages=[entry.error or "The video could not be probed."],
        )

    messages: list[str] = []
    if not same_video:
        messages.append(
            "The file at the stored path has different content from the one the "
            "incident was taken from. Timing and pixels may not match."
        )
    index = entry.reader.index
    if Fraction(index.time_base) != record.timing.time_base.to_fraction():
        messages.append("The reopened video has a different time base.")

    frame_index: int | None = None
    same_pixels: bool | None = None
    try:
        frame = entry.reader.frame(record.timing.pts)
    except FrameNotFoundError:
        messages.append(f"No frame with PTS {record.timing.pts} exists in the reopened video.")
    except FrameDecodeError as exc:
        messages.append(f"Decoding the stored PTS failed: {exc}")
    else:
        frame_index = frame.position
        same_pixels = pixel_sha256(frame.image) == record.frame_image.pixel_sha256
        if frame_index != record.timing.frame_index:
            messages.append(
                f"The stored PTS is now frame index {frame_index}, "
                f"not {record.timing.frame_index}."
            )
        if not same_pixels:
            messages.append("The re-decoded frame's pixels differ from the stored image.")

    ok = same_video and same_pixels is True and frame_index == record.timing.frame_index
    return IncidentVerification(
        status="matches" if ok and not messages else "mismatch",
        video_id=entry.id,
        same_video=same_video,
        same_pixels=same_pixels,
        frame_index=frame_index,
        messages=messages,
    )

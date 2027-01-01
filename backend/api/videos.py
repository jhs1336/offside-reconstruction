"""Video routes: register a video, look up frames, and serve frame images.

Routes are plain ``def`` functions so FastAPI runs them in its thread pool;
decoding blocks and must not run on the event loop.
"""

from __future__ import annotations

from decimal import Decimal, InvalidOperation
from typing import Annotated, Literal

from fastapi import APIRouter, Depends, HTTPException, Query, Request, Response, status

from backend.vision.video import (
    FrameDecodeError,
    FrameNotFoundError,
    Rational,
    encode_image,
    resize_image,
    thumbnail,
)

from . import file_dialog
from .chosen_videos import readable
from .features import needs_local_files, needs_the_dialog
from .file_dialog import DialogOpen
from .media import MediaAccessError, MediaPathError, list_video_files, resolve_local_path
from .schemas import ChosenVideo, FramePtsList, FrameRef, RegisterVideoRequest, VideoDetails, VideoFile, VideoSummary
from .video_registry import VideoEntry, VideoNotFoundError, VideoNotReadyError, VideoRegistry

router = APIRouter(prefix="/api/videos", tags=["videos"])

MaxSide = Annotated[int | None, Query(ge=16, le=7680)]
Quality = Annotated[int, Query(ge=1, le=100)]
ImageFormatParam = Annotated[Literal["jpeg", "png"], Query()]
_MEDIA_TYPES = {"jpeg": "image/jpeg", "png": "image/png"}

#: Requested times are bounded and rounded to 1 ns before exact conversion.
#: Without this, a short string such as "1e-999999999" would build a huge
#: Fraction. 1 ns is far finer than any video time base.
_MAX_TIME_S = Decimal(10**9)
_TIME_QUANTUM = Decimal("1e-9")
_UNPROCESSABLE = 422


def _registry(request: Request) -> VideoRegistry:
    return request.app.state.video_registry


def video_summary(entry: VideoEntry) -> VideoSummary:
    details = None
    if entry.status == "ready" and entry.probe is not None and entry.reader is not None:
        probe, index = entry.probe, entry.reader.index
        timing = probe.frame_timing
        details = VideoDetails(
            width=probe.video.width,
            height=probe.video.height,
            codec_name=probe.video.codec_name,
            pixel_format=probe.video.pixel_format,
            time_base=timing.time_base,
            frame_count=len(index),
            first_pts=index.first_pts,
            last_pts=index.last_pts,
            first_time_s=index.seconds_of(index.first_pts),
            last_time_s=index.seconds_of(index.last_pts),
            presented_duration_s=timing.presented_duration_s,
            measured_frame_rate=timing.measured_frame_rate,
            average_frame_rate=probe.video.average_frame_rate,
            is_variable_frame_rate=timing.is_variable_frame_rate,
            has_audio=bool(probe.audio),
            warnings=probe.warnings,
        )
    return VideoSummary(
        id=entry.id,
        status=entry.status,
        source_kind=entry.source_kind,
        file_name=entry.path.name,
        error=entry.error,
        details=details,
    )


def _ready(request: Request, video_id: str) -> VideoEntry:
    try:
        return _registry(request).ready(video_id)
    except VideoNotFoundError:
        raise HTTPException(status.HTTP_404_NOT_FOUND, "Unknown video id.") from None
    except VideoNotReadyError as exc:
        raise HTTPException(status.HTTP_409_CONFLICT, str(exc)) from None


def _frame_ref(entry: VideoEntry, pts: int) -> FrameRef:
    index = entry.reader.index
    return FrameRef(
        pts=pts,
        time_s=index.seconds_of(pts),
        position=index.position_of(pts),
        previous_pts=index.step(pts, -1),
        next_pts=index.step(pts, 1),
    )


def _parse_time(raw: str) -> Decimal:
    try:
        seconds = Decimal(raw)
    except InvalidOperation:
        raise HTTPException(_UNPROCESSABLE, "time must be a number of seconds.") from None
    # copy_abs() ignores the decimal context, so it cannot overflow the way
    # abs() does on inputs such as "1e999999999".
    if not seconds.is_finite() or seconds.copy_abs() > _MAX_TIME_S:
        raise HTTPException(_UNPROCESSABLE, "time must be a finite number of seconds.")
    return seconds.quantize(_TIME_QUANTUM)


@router.get("", dependencies=[Depends(needs_local_files)])
def list_videos(request: Request) -> list[VideoFile]:
    """The video files in the allowed media folders, to choose one to open,
    after those the user chose elsewhere (the last one first)."""
    folders = request.app.state.media_roots
    chosen = request.app.state.chosen_videos.paths()
    out = []
    for path in list_video_files([*chosen, *folders]):
        root = next((r for r in folders if path.is_relative_to(r)), None)
        folder = path.parent.as_posix() if root is None else path.parent.relative_to(root).as_posix()
        try:
            size = path.stat().st_size
        except OSError:
            continue  # gone since it was listed
        out.append(VideoFile(path=str(path), file_name=path.name, folder="" if folder == "." else folder,
                             size_bytes=size))
    return out


@router.post("/choose", dependencies=[Depends(needs_local_files), Depends(needs_the_dialog)])
def choose_video(request: Request) -> ChosenVideo:
    """Show Windows' own dialog to choose a video, and wait for the answer.
    The one that is chosen can be opened from then on, wherever it is."""
    try:
        picked = file_dialog.ask("video", "Choose a video", "Open")
        if picked is None:
            return ChosenVideo(path=None)
        path = picked.resolve(strict=True)
    except DialogOpen:
        raise HTTPException(status.HTTP_409_CONFLICT, "The window to choose a video is open already.") from None
    except OSError as exc:
        raise HTTPException(status.HTTP_409_CONFLICT, str(exc)) from None
    if not any(path.is_relative_to(folder) for folder in request.app.state.media_roots):
        request.app.state.chosen_videos.add(path)
    return ChosenVideo(path=str(path))


@router.post("", status_code=status.HTTP_202_ACCEPTED, dependencies=[Depends(needs_local_files)])
def register_video(body: RegisterVideoRequest, request: Request) -> VideoSummary:
    """Start probing a video. Poll ``GET /api/videos/{id}`` until it is ready."""
    try:
        path = resolve_local_path(body.source.path, readable(request.app.state))
    except MediaAccessError as exc:
        raise HTTPException(status.HTTP_403_FORBIDDEN, str(exc)) from None
    except MediaPathError as exc:
        raise HTTPException(status.HTTP_400_BAD_REQUEST, str(exc)) from None
    try:
        entry = _registry(request).register(path, body.source.kind)
    except OSError as exc:
        raise HTTPException(status.HTTP_400_BAD_REQUEST, f"Cannot read {path.name}: {exc}") from None
    return video_summary(entry)


@router.get("/{video_id}")
def get_video(video_id: str, request: Request) -> VideoSummary:
    try:
        return video_summary(_registry(request).get(video_id))
    except VideoNotFoundError:
        raise HTTPException(status.HTTP_404_NOT_FOUND, "Unknown video id.") from None


@router.get("/{video_id}/frames")
def list_frames(video_id: str, request: Request) -> FramePtsList:
    index = _ready(request, video_id).reader.index
    return FramePtsList(time_base=Rational.from_fraction(index.time_base), pts=list(index.pts))


@router.get("/{video_id}/frames/at")
def frame_at_time(
    video_id: str, request: Request, time: Annotated[str, Query(max_length=64)]
) -> FrameRef:
    """The frame on screen at ``time`` seconds (exact decimal, e.g. 12.36)."""
    entry = _ready(request, video_id)
    return _frame_ref(entry, entry.reader.index.frame_at_time(_parse_time(time)))


@router.get("/{video_id}/frames/{pts}")
def frame_info(video_id: str, pts: int, request: Request) -> FrameRef:
    entry = _ready(request, video_id)
    try:
        return _frame_ref(entry, pts)
    except FrameNotFoundError as exc:
        raise HTTPException(status.HTTP_404_NOT_FOUND, str(exc)) from None


def _image_response(
    entry: VideoEntry,
    pts: int,
    fmt: str,
    quality: int,
    max_width: int | None,
    max_height: int | None,
    *,
    as_thumbnail: bool = False,
) -> Response:
    try:
        frame = entry.reader.frame(pts)
    except FrameNotFoundError as exc:
        raise HTTPException(status.HTTP_404_NOT_FOUND, str(exc)) from None
    except FrameDecodeError as exc:
        raise HTTPException(status.HTTP_500_INTERNAL_SERVER_ERROR, str(exc)) from None
    if as_thumbnail:
        resized = thumbnail(frame.image, max_width or 320)
    else:
        resized = resize_image(frame.image, max_width, max_height)
    return Response(
        content=encode_image(resized.image, fmt, quality),
        media_type=_MEDIA_TYPES[fmt],
        headers={
            # Video ids come from the file's content, so a frame image for a
            # given id and PTS does not change.
            "Cache-Control": "private, max-age=3600",
            "X-Frame-Pts": str(frame.pts),
            "X-Frame-Time": repr(frame.time_s),
            "X-Frame-Scale": f"{resized.scale_x!r},{resized.scale_y!r}",
        },
    )


@router.get("/{video_id}/frames/{pts}/image", response_class=Response)
def frame_image(
    video_id: str,
    pts: int,
    request: Request,
    format: ImageFormatParam = "jpeg",
    quality: Quality = 85,
    max_width: MaxSide = None,
    max_height: MaxSide = None,
) -> Response:
    """The decoded frame as an image, optionally resized with its aspect ratio kept."""
    entry = _ready(request, video_id)
    return _image_response(entry, pts, format, quality, max_width, max_height)


@router.get("/{video_id}/frames/{pts}/thumbnail", response_class=Response)
def frame_thumbnail(
    video_id: str,
    pts: int,
    request: Request,
    size: Annotated[int, Query(ge=16, le=1024)] = 320,
) -> Response:
    """JPEG thumbnail whose longer side is at most ``size`` pixels."""
    entry = _ready(request, video_id)
    return _image_response(entry, pts, "jpeg", 80, size, size, as_thumbnail=True)

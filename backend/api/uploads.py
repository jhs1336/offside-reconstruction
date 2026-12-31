"""Files sent to the backend in parts.

``PUT /api/uploads/{id}?offset=N`` adds a part where the last one ended, and
answers with how much is there. The sender makes up the ID, so that a part
can be sent again when nobody knows whether it arrived: one that does not fit
on what is there is refused (409) with where to go on. Hosts in front of the
backend limit how much one request can carry, and the sender can say how far
it is.

``POST /api/uploads/{id}/video`` then makes it a video to choose a moment in,
and ``POST /api/projects/import`` takes a project's file that came this way.

What this copy of the app takes is in ``features``: how large a video can be
and how long.
"""

from __future__ import annotations

import re
import shutil
import threading
from fractions import Fraction
from pathlib import Path
from typing import Annotated

import av
from av.error import FFmpegError
from fastapi import APIRouter, HTTPException, Query, Request, status
from fastapi import Path as InPath
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import JSONResponse
from pydantic import BaseModel, ConfigDict, Field

from .features import Features, features_of
from .media import MediaPathError, resolve_local_path, store_upload
from .schemas import VideoSummary
from .videos import video_summary

router = APIRouter(prefix="/api/uploads", tags=["uploads"])

ID = r"^upl_[0-9a-f]{32}$"
UploadId = Annotated[str, InPath(pattern=ID)]
#: The most one part can be. The interface sends 8 MB.
LARGEST_PART = 16 << 20
#: A project's file has more in it than its video (the largest saved incident is 37 MB).
BESIDE_THE_VIDEO = 100_000_000
#: A clip cut to so many seconds is often some frames longer.
LENGTH_SLACK_S = 1.0


class UploadNotFoundError(KeyError):
    pass


class WrongPlace(Exception):
    """A part that does not go on where the file ends."""

    def __init__(self, received: int) -> None:
        super().__init__(received)
        self.received = received


class TooLarge(Exception):
    pass


class Uploads:
    """The files on their way, each in one file until it is taken."""

    def __init__(self, folder: Path, largest: int | None = None) -> None:
        self._folder, self._largest, self._lock = folder, largest, threading.Lock()
        shutil.rmtree(folder, ignore_errors=True)  # left behind when the backend last stopped

    def _file(self, upload_id: str) -> Path:
        if re.match(ID, upload_id) is None:  # it would be a path to anywhere
            raise UploadNotFoundError(upload_id)
        return self._folder / upload_id

    def path(self, upload_id: str) -> Path:
        path = self._file(upload_id)
        if not path.is_file():
            raise UploadNotFoundError(upload_id)
        return path

    def add(self, upload_id: str, offset: int, part: bytes) -> int:
        """Put a part at the end; how much is there then."""
        path = self._file(upload_id)
        with self._lock:
            there = path.stat().st_size if path.is_file() else 0
            if offset != there:
                raise WrongPlace(there)
            if self._largest is not None and there + len(part) > self._largest:
                path.unlink(missing_ok=True)
                raise TooLarge
            self._folder.mkdir(parents=True, exist_ok=True)
            with path.open("ab") as out:
                out.write(part)
            return there + len(part)

    def drop(self, upload_id: str) -> None:
        self._file(upload_id).unlink(missing_ok=True)


def uploads_for(features: Features, media_root: Path) -> Uploads:
    """In a hidden folder, so that a half-sent video is not listed."""
    largest = None if features.largest_video_mb is None else int(features.largest_video_mb * 1e6) + BESIDE_THE_VIDEO
    return Uploads(media_root / "uploads" / ".parts", largest)


def uploads_of(request: Request) -> Uploads:
    if not features_of(request.app).uploads:
        raise HTTPException(status.HTTP_403_FORBIDDEN, "Files cannot be uploaded here. Open one from its folder.")
    return request.app.state.uploads


def seconds_of(path: Path) -> float:
    """How long a video is, by the times of its frames: what its file says of
    itself can be missing or wrong. Nothing is decoded."""
    try:
        with av.open(str(path)) as container:
            stream = container.streams.best("video")
            if stream is None:
                raise MediaPathError("There is no video in this file.")
            times = [p.pts for p in container.demux(stream) if p.pts is not None]
            return float((max(times) - min(times)) * Fraction(stream.time_base)) if times else 0.0
    except FFmpegError as exc:
        raise MediaPathError("This file could not be read as a video.") from exc


def check_video(request: Request, path: Path) -> None:
    """Refuse a video that is larger or longer than this copy of the app takes."""
    f = features_of(request.app)
    if f.largest_video_mb is not None and path.stat().st_size > f.largest_video_mb * 1e6:
        raise HTTPException(status.HTTP_413_CONTENT_TOO_LARGE, f"A video can be at most {f.largest_video_mb:g} MB here. "
                                                               "Cut it to the seconds around the pass.")
    if f.longest_video_s is not None and (seconds := seconds_of(path)) > f.longest_video_s + LENGTH_SLACK_S:
        raise HTTPException(status.HTTP_413_CONTENT_TOO_LARGE, f"This video is {seconds:.0f} seconds long. It can be at "
                            f"most {f.longest_video_s:g} here: cut it to the seconds around the pass.")


class Received(BaseModel):
    model_config = ConfigDict(extra="forbid")

    #: Bytes that are there: where the next part starts.
    received: int


class UploadedVideo(BaseModel):
    model_config = ConfigDict(extra="forbid")

    file_name: Annotated[str, Field(min_length=1, max_length=255)]


async def _part(request: Request) -> bytes:
    data = bytearray()
    async for piece in request.stream():
        data += piece
        if len(data) > LARGEST_PART:
            raise HTTPException(status.HTTP_413_CONTENT_TOO_LARGE, f"A part can be at most {LARGEST_PART >> 20} MB.")
    return bytes(data)


@router.put("/{upload_id}", response_model=Received, responses={409: {"model": Received}})
async def add_part(upload_id: UploadId, offset: Annotated[int, Query(ge=0)], request: Request):
    """Add the next part of a file, as the request's body."""
    uploads, part = uploads_of(request), await _part(request)
    try:
        return Received(received=await run_in_threadpool(uploads.add, upload_id, offset, part))
    except WrongPlace as exc:
        return JSONResponse({"detail": "This part does not go on where the file ends.", "received": exc.received},
                            status.HTTP_409_CONFLICT)
    except TooLarge:
        raise HTTPException(status.HTTP_413_CONTENT_TOO_LARGE, "This file is too large for here.") from None


@router.post("/{upload_id}/video", status_code=status.HTTP_202_ACCEPTED)
def use_as_video(upload_id: UploadId, body: UploadedVideo, request: Request) -> VideoSummary:
    """The whole file has been sent, and is a video: open it. Poll ``GET
    /api/videos/{id}`` until it is ready. An incident made from it before
    finds it again, by what is in it."""
    uploads = uploads_of(request)
    roots = request.app.state.media_roots
    try:
        path = uploads.path(upload_id)
        with path.open("rb") as source:
            stored = store_upload(source, body.file_name, roots[0] / "uploads" / upload_id,
                                  lambda candidate: check_video(request, candidate))
        entry = request.app.state.video_registry.register(resolve_local_path(str(stored), roots), "local_path")
    except UploadNotFoundError:
        raise HTTPException(status.HTTP_404_NOT_FOUND, "Nothing was sent under this id.") from None
    except MediaPathError as exc:
        raise HTTPException(status.HTTP_400_BAD_REQUEST, str(exc)) from None
    except OSError as exc:
        raise HTTPException(status.HTTP_500_INTERNAL_SERVER_ERROR, f"The video could not be saved or read: {exc}"
                            ) from None
    finally:
        uploads.drop(upload_id)
    return video_summary(entry)

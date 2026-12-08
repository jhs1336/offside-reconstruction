"""Routes for a video's ground settings: which line colours calibrate, and
the pitch size when it is known.

``GET``/``PUT /api/videos/{video_id}/field-settings`` read and save them
(every incident from the video shares them; a ``PUT`` changes only the
fields it sends). Two helpers choose and check
the colours on an incident's frame:

- ``POST /api/incidents/{id}/line-colours/sample`` gives the colour of the
  line at a clicked pixel (or just beside it);
- ``GET /api/incidents/{id}/line-colours/preview.jpg?colours=...&tolerance=...``
  is the frame as the line detectors would see it with those colours,
  saved or not, so a user can check the choice before saving it.

Saving changes what automatic calibration, validation and camera tracking
detect from then on; calibrations already saved are kept as they are.
"""

from __future__ import annotations

import cv2
from fastapi import APIRouter, HTTPException, Request, status
from fastapi.responses import Response
from pydantic import ValidationError

from backend.vision.calibration import PitchDimensions
from backend.vision.calibration.line_solver import SizeFit
from backend.vision.calibration.line_colours import (
    DEFAULT_TOLERANCE,
    LineColourFilter,
    SampledColour,
    apply_line_colours,
    sample_line_colour,
)

from .automatic_calibration import read_frame
from .field_settings_models import (
    FieldSettings,
    FieldSettingsInput,
    FieldSettingsSaved,
    LineColourSampleRequest,
    VideoCamera,
)
from .fixed_camera import video_camera_prior
from .incident_models import IncidentRecord
from .incident_store import IncidentNotFoundError, now_utc

router = APIRouter(tags=["field settings"])
_UNPROCESSABLE = 422
#: The preview's JPEG quality: enough to judge thin lines.
PREVIEW_QUALITY = 88


def _saved(request: Request, incident: IncidentRecord) -> FieldSettings | None:
    store = getattr(request.app.state, "video_store", None)
    if store is None:
        return None
    try:
        return store.get_field_settings(incident.video.video_id)
    except (ValueError, OSError, ValidationError):
        return None


def line_filter_for(request: Request, incident: IncidentRecord) -> LineColourFilter | None:
    """The line colours saved for the incident's video, or ``None`` (the
    usual white lines) when none are saved or they cannot be read."""
    settings = _saved(request, incident)
    return None if settings is None else settings.line_colours


def fixed_camera_for(request: Request, incident: IncidentRecord) -> bool:
    """Whether the incident's video is set to a fixed camera."""
    settings = _saved(request, incident)
    return settings is not None and settings.fixed_camera


def pitch_for(request: Request, incident: IncidentRecord, dims: PitchDimensions
              ) -> tuple[PitchDimensions, SizeFit]:
    """The pitch size to start from for the incident: ``dims`` with any
    length or width saved for its video, and which of the two a manual fit
    may still measure (the saved ones are held as given)."""
    settings = _saved(request, incident)
    length = None if settings is None else settings.pitch_length
    width = None if settings is None else settings.pitch_width
    known = {k: v for k, v in (("length", length), ("width", width)) if v is not None}
    return (PitchDimensions(**{**dims.model_dump(), **known}) if known else dims,
            SizeFit(length=length is None, width=width is None))


def _settings(request: Request, video_id: str) -> FieldSettings:
    try:
        return request.app.state.video_store.get_field_settings(video_id)
    except ValueError:
        raise HTTPException(status.HTTP_404_NOT_FOUND, "Unknown video id.") from None
    except ValidationError:
        raise HTTPException(status.HTTP_500_INTERNAL_SERVER_ERROR, "The saved field settings are unreadable.") from None


@router.get("/api/videos/{video_id}/field-settings")
def get_field_settings(video_id: str, request: Request) -> FieldSettings:
    """The video's ground settings; the defaults when none are saved."""
    return _settings(request, video_id)


@router.put("/api/videos/{video_id}/field-settings")
def save_field_settings(video_id: str, body: FieldSettingsInput, request: Request) -> FieldSettingsSaved:
    """Change the fields sent (``null`` clears one); the others are kept.
    A change of pitch size fits the video's manual calibrations again (from
    their points and lines), and lists the automatic ones made for another
    size."""
    from .calibration import refit_video_calibrations

    current = _settings(request, video_id)
    changes = {name: getattr(body, name) for name in body.model_fields_set}
    record = current.model_copy(update={**changes, "updated_at": now_utc()})
    saved = request.app.state.video_store.save_field_settings(FieldSettings.model_validate(record.model_dump()))
    refitted, outdated = [], []
    size_changed = (saved.pitch_length, saved.pitch_width) != (current.pitch_length, current.pitch_width)
    if size_changed:
        refitted, outdated = refit_video_calibrations(request, video_id)
    return FieldSettingsSaved(**saved.model_dump(), refitted=refitted, outdated=outdated)


@router.get("/api/videos/{video_id}/camera")
def video_camera(video_id: str, request: Request) -> VideoCamera:
    """Where the video's calibrated frames put the camera (nothing is assumed
    before one has)."""
    settings = _settings(request, video_id)
    prior = video_camera_prior(request.app.state.incident_store, video_id, fixed=settings.fixed_camera)
    if prior is None:
        return VideoCamera(video_id=video_id, fixed_camera=settings.fixed_camera, found=False)
    x, y, z = prior.position_m
    return VideoCamera(video_id=video_id, fixed_camera=settings.fixed_camera, found=True,
                       position_m=(round(x, 2), round(y, 2), round(z, 2)), height_m=round(y, 2),
                       sigma_m=round(prior.sigma_m, 2), sources=list(prior.sources))


def _frame(request: Request, incident_id: str):
    store = request.app.state.incident_store
    try:
        return read_frame(store.frame_path(incident_id))
    except IncidentNotFoundError:
        raise HTTPException(status.HTTP_404_NOT_FOUND, "Unknown incident, or its frame is missing.") from None
    except OSError as exc:
        raise HTTPException(status.HTTP_500_INTERNAL_SERVER_ERROR, f"Cannot read the frame: {exc}") from None


@router.post("/api/incidents/{incident_id}/line-colours/sample")
def sample_colour(incident_id: str, body: LineColourSampleRequest, request: Request) -> SampledColour:
    """The colour of the painted line at the clicked pixel, or beside it."""
    image = _frame(request, incident_id)
    h, w = image.shape[:2]
    if not (0 <= body.u <= w and 0 <= body.v <= h):
        raise HTTPException(_UNPROCESSABLE, f"Point ({body.u}, {body.v}) is outside the {w}x{h} frame.")
    return sample_line_colour(image, body.u, body.v)


@router.get("/api/incidents/{incident_id}/line-colours/preview.jpg")
def preview(incident_id: str, request: Request, colours: str, tolerance: float = DEFAULT_TOLERANCE) -> Response:
    """The frame with only lines of ``colours`` (comma-separated ``rrggbb``,
    with or without ``#``) kept, painted white, as the detectors would see
    it."""
    try:
        line_filter = LineColourFilter(
            colours=tuple("#" + c.strip().lstrip("#") for c in colours.split(",") if c.strip()),
            tolerance=tolerance)
    except ValidationError as exc:
        raise HTTPException(_UNPROCESSABLE, exc.errors()[0]["msg"]) from None
    image = apply_line_colours(_frame(request, incident_id), line_filter)
    ok, data = cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, PREVIEW_QUALITY])
    if not ok:
        raise HTTPException(status.HTTP_500_INTERNAL_SERVER_ERROR, "Could not encode the preview.")
    return Response(data.tobytes(), media_type="image/jpeg", headers={"Cache-Control": "no-cache"})

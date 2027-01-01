"""Project routes: from a video to an offside margin, one step after another.

| Step | Route | Answers |
|---|---|---|
| 1 | ``POST /api/projects`` | the new project |
| 2 | ``POST /api/projects/{id}/video`` | the project; its frames are then timed in the background |
| 3 | ``GET /api/projects/{id}/frames`` | every frame's timestamp |
| 4 | ``PUT /api/projects/{id}/moment`` | the project, with the frame the ball is played at |
| 5 | ``POST /api/projects/{id}/calibration`` | a job |
| 6 | ``POST /api/projects/{id}/detection`` | a job |
| 7 | ``POST /api/projects/{id}/tracking`` | a job; it tells who is in the air, and how high the ball is |
| 8 | ``POST /api/projects/{id}/reconstruction`` | a job |
| 9 | ``GET /api/projects/{id}/analysis`` | the offside margins |
| 10 | ``GET /api/projects/{id}/scene`` | the 3D scene |

``GET /api/projects/{id}/export`` gives all of it as one file, and ``POST
/api/projects/import`` takes one in (``project_archive``).

``GET /api/projects`` lists the projects, ``GET /api/projects/{id}`` says how
far one has got, ``PATCH`` renames it and ``DELETE`` puts it in the trash,
from where ``/api/projects/deleted`` gives it back. ``POST
/api/projects/{id}/refresh`` makes again what a model made that has been
replaced since. ``POST /api/projects/{id}/preparation`` does the work of step 8
ahead of time. Whatever runs a model
answers 202 with a job at once and does the work in the background
(``jobs``): ask ``GET /api/jobs/{job_id}`` until it has ended. A step that
rests on one that is not done answers 409 and says which.

The routes only check and start things: the work is that of the incident's
own routes (``calibration``, ``detection``, ``camera_tracking``, ``bodies``,
``offside``, ``scene``...), which stay the way to correct any part of it by hand.
"""

from __future__ import annotations

import logging
import time
from collections.abc import Callable
from functools import partial
from pathlib import Path
from typing import Annotated
from urllib.parse import quote

from fastapi import APIRouter, File, Form, HTTPException, Query, Request, Response, UploadFile, status
from fastapi.responses import StreamingResponse

from backend.vision.video import Rational, fingerprint_file
from backend.vision.world.models import AlignMode

from . import deleted_projects, model_versions
from . import offside as offside_api
from . import pipeline as pipeline_api
from . import project_archive
from . import scene as scene_api
from . import selection as selection_api
from .ball_tracking import start_ball_track
from .ball_tracking_models import BallTrackRequest
from .bodies import NOBODY_FOUND, frame_camera, reconstruct_bodies
from .bodies import made as bodies_made
from .calibration import check_marks, save_calibration
from .calibration_models import (
    CalibrationLineInput,
    CalibrationPointInput,
    CalibrationRecord,
    SaveCalibrationRequest,
)
from .camera_tracking import start_camera_track
from .camera_tracking_models import CameraTrackRequest
from .chosen_videos import readable
from .detection import detect_incident
from .dev_files import InUseError, TrashError, UnknownFileError
from .features import features_of, needs_local_files
from .gpu import bodies_aside, drop_bodies
from .ground_positions import estimate_ground_positions, estimate_track_positions
from .incident_models import CreateIncidentRequest, IncidentRecord
from .incident_store import PREVIEW_APPROACH, IncidentNotFoundError, IncidentStore, now_utc
from .incidents import create_incident
from .jobs import (
    MAKE_WAY_S,
    Job,
    JobCancelled,
    JobConflict,
    JobControl,
    JobError,
    JobKind,
    JobManager,
    Step,
    Steps,
    is_followed,
    is_left_alone,
)
from .media import MediaAccessError, MediaPathError, find_video, resolve_local_path, store_upload
from .offside_models import OffsideStatus
from .player_tracking import start_player_tracks
from .player_tracking_models import PlayerTrackRequest
from .pose_landmarks import estimate_landmarks
from .project_models import (
    CreateProjectRequest,
    MomentInput,
    Project,
    ProjectFrames,
    ProjectMoment,
    ProjectRecord,
    ProjectSummary,
    ProjectVideo,
    ReconstructionOptions,
    RenameRequest,
    TrackingOptions,
    TrackingPart,
)
from .project_store import UNTITLED, ProjectNotFoundError, ProjectStore, is_named, new_project_id, plain_name
from .scene_models import FinalSceneStatus, SceneApproach
from .schemas import VideoSummary
from .teams import classify_incident_teams
from .uploads import UploadNotFoundError, check_video, uploads_of
from .video_registry import VideoNotFoundError, VideoRegistry
from .videos import video_summary

router = APIRouter(prefix="/api/projects", tags=["projects"])
log = logging.getLogger(__name__)

#: Uploaded videos go here, in the first allowed media folder.
UPLOADS = "uploads"
#: How often a job looks how far the camera, the players or the ball are.
FOLLOW_POLL_S = 0.2
#: Jobs given with a project; ``GET /api/jobs`` has the rest.
JOBS_SHOWN = 20


def _projects(request: Request) -> ProjectStore:
    return request.app.state.projects


def _incidents(request: Request) -> IncidentStore:
    return request.app.state.incident_store


def _jobs(request: Request) -> JobManager:
    return request.app.state.jobs


def _conflict(message: str) -> HTTPException:
    return HTTPException(status.HTTP_409_CONFLICT, message)


def _project(request: Request, project_id: str) -> ProjectRecord:
    try:
        return _projects(request).get(project_id)
    except ProjectNotFoundError:
        raise HTTPException(status.HTTP_404_NOT_FOUND, "Unknown project id.") from None


def _incident(request: Request, project: ProjectRecord) -> IncidentRecord | None:
    """The project's moment; ``None`` when there is none (any more)."""
    if project.incident_id is None:
        return None
    try:
        return _incidents(request).get(project.incident_id)
    except IncidentNotFoundError:
        return None


def _with_moment(request: Request, project_id: str) -> tuple[ProjectRecord, IncidentRecord]:
    project = _project(request, project_id)
    incident = _incident(request, project)
    if incident is None:
        raise _conflict("Choose the frame the ball is played at first (PUT /api/projects/{id}/moment).")
    return project, incident


def _video(request: Request, project: ProjectRecord) -> VideoSummary | None:
    """The project's video, opened again if the backend has restarted since."""
    video = project.video
    if video is None:
        return None
    registry: VideoRegistry = request.app.state.video_registry
    try:
        return video_summary(registry.get(video.video_id))
    except VideoNotFoundError:
        pass
    roots = readable(request.app.state)
    try:
        path = resolve_local_path(video.path, roots)
        if fingerprint_file(path).video_id == video.video_id:
            return video_summary(registry.register(path, "local_path"))
        error = f"{path} is no longer the video this project was made with."
    except (MediaAccessError, MediaPathError, OSError) as exc:
        error = str(exc)
    try:
        incident = _incident(request, project)
        size = incident.video.size_bytes if incident is not None else None
        if (path := find_video(roots, video.video_id, video.path, size)) is not None:  # moved, or renamed
            _projects(request).update(project.id, video=video.model_copy(update={"path": str(path),
                                                                                 "file_name": path.name}))
            return video_summary(registry.register(path, "local_path"))
    except OSError as exc:
        error = str(exc)
    return VideoSummary(id=video.video_id, status="failed", source_kind="local_path", file_name=video.file_name,
                        error=error, details=None)


def _ready_video(request: Request, project: ProjectRecord) -> VideoSummary:
    video = _video(request, project)
    if video is None:
        raise _conflict("Add a video first (POST /api/projects/{id}/video).")
    if video.status == "probing":
        raise _conflict("The time of every frame in the video is still being read. Try again when the project's video "
                        "is ready.")
    if video.status == "failed":
        raise _conflict(f"The video could not be opened: {video.error}")
    return video


def _moment(incident: IncidentRecord | None) -> ProjectMoment | None:
    if incident is None:
        return None
    t = incident.timing
    return ProjectMoment(incident_id=incident.id, pts=t.pts, time_s=t.time_s, frame_index=t.frame_index)


def _view(request: Request, project: ProjectRecord) -> Project:
    incident = _incident(request, project)
    stages, jobs = [], []
    if incident is not None:
        stages = pipeline_api.build(_incidents(request), request.app.state.video_store, incident.id).stages
        jobs = _jobs(request).past(incident.id, JOBS_SHOWN)
    return Project(id=project.id, name=project.name, created_at=project.created_at, updated_at=project.updated_at,
                   video=_video(request, project), moment=_moment(incident), stages=stages, jobs=jobs)


# --- the project, its video and its moment --------------------------------------------


@router.post("", status_code=status.HTTP_201_CREATED, responses={200: {"description": "The incident's project"}})
def create_project(body: CreateProjectRequest, request: Request, response: Response) -> Project:
    """Make a project, empty or for an incident that was saved without one."""
    store, now = _projects(request), now_utc()
    if body.incident_id is None:
        return _view(request, store.save(ProjectRecord(id=new_project_id(), name=body.name or UNTITLED,
                                                       created_at=now, updated_at=now)))
    try:
        incident = _incidents(request).get(body.incident_id)
    except IncidentNotFoundError:
        raise HTTPException(status.HTTP_404_NOT_FOUND, "Unknown incident id.") from None
    video = incident.video
    project, new = store.for_incident(incident.id, lambda: ProjectRecord(
        id=new_project_id(), name=body.name or plain_name(video.file_name, incident.timing.time_s), created_at=now,
        updated_at=now, incident_id=incident.id,
        video=ProjectVideo(video_id=video.video_id, path=video.source_path, file_name=video.file_name,
                           origin="import", added_at=incident.created_at)))
    if not new:
        response.status_code = status.HTTP_200_OK
    return _view(request, project)


@router.get("")
def list_projects(request: Request) -> list[ProjectSummary]:
    """Every project, the newest first."""
    return [_summary(p, _incident(request, p)) for p in _projects(request).list()]


def _summary(p: ProjectRecord, incident: IncidentRecord | None) -> ProjectSummary:
    return ProjectSummary(id=p.id, name=p.name, named=is_named(p.name), created_at=p.created_at, updated_at=p.updated_at,
                          video_file_name=p.video.file_name if p.video is not None else None, moment=_moment(incident))


@router.post("/import", status_code=status.HTTP_201_CREATED)
def import_project(request: Request,
                   file: Annotated[UploadFile | None, File(description="A project's file, as ``export`` gives it")] = None,
                   upload: Annotated[str | None, Form(max_length=64, description="Or the ID it was sent in parts under "
                                                      "(``uploads``)")] = None) -> project_archive.ImportedProject:
    """Bring in a project saved as a file, here or on another computer. One
    that is here already comes in beside it, as a copy."""
    if (file is None) == (upload is None):
        raise HTTPException(422, "Send either file or upload.")
    try:
        if upload is None:
            return project_archive.read_in(request.app.state, file.file)
        uploads = uploads_of(request)
        try:
            sent = uploads.path(upload)
        except UploadNotFoundError:
            raise HTTPException(status.HTTP_404_NOT_FOUND, "Nothing was sent under this id.") from None
        try:
            with sent.open("rb") as source:
                return project_archive.read_in(request.app.state, source)
        finally:
            uploads.drop(upload)
    except project_archive.ArchiveError as exc:
        raise HTTPException(422, str(exc)) from None
    except OSError as exc:
        raise HTTPException(status.HTTP_500_INTERNAL_SERVER_ERROR, f"The project could not be saved: {exc}") from None


def _in_trash(act: Callable, *args):
    """``act`` on something in the trash, with what can go wrong said as the API says it."""
    try:
        return act(*args)
    except UnknownFileError:
        raise HTTPException(status.HTTP_404_NOT_FOUND, "It is not in the trash any more.") from None
    except (InUseError, TrashError) as exc:
        raise _conflict(str(exc)) from None


@router.get("/deleted")
def deleted(request: Request) -> list[deleted_projects.DeletedProject]:
    """The projects in the trash, the latest first."""
    return deleted_projects.listed(_incidents(request))


@router.post("/deleted/{entry_id}/restore")
def restore(entry_id: str, request: Request) -> list[deleted_projects.DeletedProject]:
    """Put one back as it was; the others there are."""
    _in_trash(deleted_projects.put_back, request.app.state, entry_id)
    return deleted(request)


@router.delete("/deleted/{entry_id}")
def delete_for_good(entry_id: str, request: Request) -> list[deleted_projects.DeletedProject]:
    """Delete one for good, with its earlier answers. Its video stays."""
    if not any(d.id == entry_id for d in deleted_projects.listed(_incidents(request))):
        raise HTTPException(status.HTTP_404_NOT_FOUND, "It is not in the trash any more.")
    _in_trash(deleted_projects.delete_for_good, request.app.state, entry_id)
    return deleted(request)


@router.get("/{project_id}/export", response_class=StreamingResponse)
def export_project(project_id: str, request: Request, video: bool = False,
                   have: Annotated[list[str] | None, Query(max_length=50, description="Entries of an earlier export, as "
                                                           "``name~crc32`` (hexadecimal)")] = None) -> StreamingResponse:
    """The project as one file: everything made for its moment, every
    correction, name and earlier answer, and with ``video`` its video too.
    Whoever has an earlier export can say what is in it: what is still the
    same is left out, and named in ``X-Offside-Unchanged``."""
    project = _project(request, project_id)
    if _incident(request, project) is None:
        project = project.model_copy(update={"incident_id": None})
    path = None
    if video:
        if project.video is None:
            raise _conflict("This project has no video yet.")
        path = find_video(readable(request.app.state), project.video.video_id, project.video.path)
        if path is None:
            raise _conflict(f"The video ({project.video.file_name}) is not where it was. Save the project without it, "
                            "or put the video back.")
    name = "".join("_" if c in '<>:"/\\|?*' or ord(c) < 32 else c for c in project.name).strip(" .") or "Project"
    same = project_archive.unchanged(request.app.state, project, _entries(have or []))
    return StreamingResponse(project_archive.write(request.app.state, project, path, same), media_type="application/zip",
                             headers={"Content-Disposition": "attachment; filename*=utf-8''"
                                                             + quote(name + project_archive.SUFFIX),
                                      "X-Offside-Unchanged": ",".join(same)})


def _entries(have: list[str]) -> dict[str, int]:
    try:
        return {name: int(crc, 16) for name, _, crc in (entry.rpartition("~") for entry in have)}
    except ValueError:
        raise HTTPException(422, "Give what you have as name~crc32.") from None


@router.get("/{project_id}")
def get_project(project_id: str, request: Request) -> Project:
    """The project: its video, its moment, what has been made and what runs.
    Its video is opened again if the backend has restarted."""
    return _view(request, _project(request, project_id))


@router.patch("/{project_id}")
def rename_project(project_id: str, body: RenameRequest, request: Request) -> ProjectSummary:
    """Call it something else."""
    project = _project(request, project_id)
    incident, name = _incident(request, project), (body.name or "").strip()
    if not name:
        name = UNTITLED if incident is None else plain_name(incident.video.file_name, incident.timing.time_s)
    project = _projects(request).update(project.id, name=name)
    return _summary(project, incident)


@router.delete("/{project_id}")
def delete_project(project_id: str, request: Request) -> deleted_projects.DeletedProject | None:
    """Delete a project. Its moment, with everything made for it, goes to the
    trash, from where it can be put back (``null``: it had none). Its video
    stays, an uploaded one too."""
    project = _project(request, project_id)
    incident = _incident(request, project)
    if incident is not None:
        if not is_left_alone(request.app, incident.id):
            raise _conflict("Something is still being made for this project. Cancel its jobs, or wait until they have "
                            "ended.")
    return _in_trash(deleted_projects.delete, request.app.state, project, incident.id if incident is not None else None)


@router.post("/{project_id}/video", status_code=status.HTTP_202_ACCEPTED)
def add_video(project_id: str, request: Request,
              file: Annotated[UploadFile | None, File(description="Upload: the video itself")] = None,
              path: Annotated[str | None, Form(max_length=4096, description="Import: the absolute path of a video "
                                               "already in an allowed media folder")] = None) -> Project:
    """Give the project its video: ``path`` reads one that is on this machine
    where it is, ``file`` uploads a copy. The time of every frame is then
    read in the background; ``video.status`` of the project becomes ``ready``.
    """
    project = _project(request, project_id)
    if (file is None) == (path is None):
        raise HTTPException(422, "Send either file (an upload) or path (a video on this machine).")
    if path is not None:
        needs_local_files(request)
    elif not features_of(request.app).uploads:
        raise HTTPException(status.HTTP_403_FORBIDDEN, "Videos cannot be uploaded here. Open one from its folder.")
    roots = readable(request.app.state)

    def check(candidate: Path) -> None:
        if file is not None:
            check_video(request, candidate)
        # Everything made so far belongs to a frame of the video it has.
        if (_incident(request, project) is not None and project.video is not None
                and fingerprint_file(candidate).video_id != project.video.video_id):
            raise _conflict("This project's moment was chosen in another video. Make a new project for this one.")

    try:
        if file is not None:
            stored = store_upload(file.file, file.filename or "", roots[0] / UPLOADS / project.id, check)
            found = resolve_local_path(str(stored), roots)
        else:
            found = resolve_local_path(path, roots)
            check(found)
        entry = request.app.state.video_registry.register(found, "local_path")
    except MediaAccessError as exc:
        raise HTTPException(status.HTTP_403_FORBIDDEN, str(exc)) from None
    except MediaPathError as exc:
        raise HTTPException(status.HTTP_400_BAD_REQUEST, str(exc)) from None
    except OSError as exc:
        raise HTTPException(status.HTTP_500_INTERNAL_SERVER_ERROR, f"The video could not be saved or read: {exc}"
                            ) from None
    project = _projects(request).update(project.id, video=ProjectVideo(
        video_id=entry.id, path=str(found), file_name=found.name, origin="import" if file is None else "upload",
        added_at=now_utc()))
    return _view(request, project)


@router.get("/{project_id}/frames")
def get_frames(project_id: str, request: Request) -> ProjectFrames:
    """The timestamp of every frame of the project's video, and where to get
    their pictures."""
    project = _project(request, project_id)
    video = _ready_video(request, project)
    index = request.app.state.video_registry.ready(video.id).reader.index
    incident, d = _incident(request, project), video.details
    return ProjectFrames(
        video_id=video.id, width=d.width, height=d.height, frame_count=d.frame_count,
        measured_frame_rate=d.measured_frame_rate, is_variable_frame_rate=d.is_variable_frame_rate,
        time_base=Rational.from_fraction(index.time_base), pts=list(index.pts),
        moment_pts=incident.timing.pts if incident is not None else None,
        image_url=f"/api/videos/{video.id}/frames/{{pts}}/image")


@router.put("/{project_id}/moment")
def choose_moment(project_id: str, body: MomentInput, request: Request) -> Project:
    """Choose the frame the ball is played at: everything after this is made
    for it. Another frame starts afresh; what was made for the one before
    stays saved with its incident."""
    project = _project(request, project_id)
    current = _incident(request, project)
    if current is not None and current.timing.pts == body.pts:
        return _view(request, project)
    video = _ready_video(request, project)
    if current is not None and not is_left_alone(request.app, current.id):
        raise _conflict("Something is still being made for the moment chosen now. Wait until it has ended.")
    incident = create_incident(CreateIncidentRequest(video_id=video.id, pts=body.pts, candidate=body.candidate),
                               request)
    return _view(request, _projects(request).update(project.id, incident_id=incident.id))


# --- what takes a model: jobs ---------------------------------------------------------


def _start(request: Request, kind: JobKind, project: ProjectRecord, incident: IncidentRecord,
           steps: Steps, result: str, settings: object = None) -> Job:
    """Queue ``steps``. They keep ``request`` only to reach the app's services."""
    if kind != "refresh" and any(j.active and j.kind == "refresh" for j in _jobs(request).list(incident.id)):
        raise _conflict("Everything here is being made again with the models in use now. Wait until that has ended, or "
                        "stop it.")
    # It rests on what most of these change, and is in the way of all but following the ball.
    if kind != "preparation" and not (kind == "tracking" and _is_the_ball(settings)):
        _jobs(request).make_way(besides=incident.id if kind == "reconstruction" else None)
    try:
        return _jobs(request).start(kind, project.id, incident.id, steps, f"/api/incidents/{incident.id}/{result}",
                                    settings)
    except JobConflict as exc:
        raise _conflict(str(exc)) from None


@router.post("/{project_id}/calibration", status_code=status.HTTP_202_ACCEPTED)
def submit_calibration(project_id: str, body: SaveCalibrationRequest, request: Request) -> Job:
    """Fit the pitch to the moment's frame and save it: ``manual_correspondences``
    from the landmarks and lines given, ``automatic`` by itself, with those
    given as corrections. Either is checked against the lines a model finds."""
    project, incident = _with_moment(request, project_id)
    check_marks(request, incident, body)
    return _start(request, "calibration", project, incident,
                  lambda control: [("Fitting the pitch", partial(_making, control, "pitch", partial(
                      save_calibration, incident.id, body, request)))],
                  "calibration", body)


@router.post("/{project_id}/detection", status_code=status.HTTP_202_ACCEPTED)
def start_detection(project_id: str, request: Request) -> Job:
    """Find the people and the ball in the moment's frame."""
    project, incident = _with_moment(request, project_id)

    def detect() -> None:
        bodies_aside(request)
        detect_incident(incident.id, request)

    return _start(request, "detection", project, incident, lambda control: [(
        "Finding everyone and the ball", partial(_making, control, "people", detect))], "detection")


FOLLOW_LABEL: dict[TrackingPart, str] = {
    "camera": "Following the camera", "tracks": "Following the players",
    "places": "Working out where everyone ran", "ball": "Following the ball",
}


def _making(control: JobControl, stage: pipeline_api.StageId, make: Callable[[], object]) -> None:
    """Make one part, saying which it is."""
    control.at(stage)
    make()


def _follow(request: Request, control: JobControl, name: str, incident_id: str, start: Callable[[], object]) -> None:
    """Start one of the tracking services and wait for it, passing on how far
    it is, and passing it the word to stop. The ball is followed beside a
    ``preparation``, and once more alone where that did not go well."""
    try:
        _follow_once(request, control, name, incident_id, start)
    except JobError:
        if name != "ball_tracking" or not _jobs(request).make_way(seconds=MAKE_WAY_S):
            raise
        log.warning("Following the ball beside the bodies did not work; trying it alone.")
        _follow_once(request, control, name, incident_id, start)


def _follow_once(request: Request, control: JobControl, name: str, incident_id: str, start: Callable[[], object]) -> None:
    service = getattr(request.app.state, name)
    (drop_bodies if name == "ball_tracking" else bodies_aside)(request)
    start()
    while (running := service.job(incident_id)).running:
        if control.closed:
            raise JobCancelled
        running.stop = control.cancelled
        p = running.progress
        control.progress(p.done, p.total, getattr(p, "stage", None))
        time.sleep(FOLLOW_POLL_S)
    if running.error is not None:
        raise JobCancelled if control.cancelled else JobError(running.error)


def _following(request: Request, control: JobControl, incident_id: str, window: dict, use_saved: bool
               ) -> dict[TrackingPart, Callable[[], object]]:
    """How each part of following the play is made. ``window``: the video,
    and the seconds of it."""
    follow = partial(_follow, request, control)
    return {
        "camera": partial(follow, "camera_tracking", incident_id, lambda: start_camera_track(
            incident_id, CameraTrackRequest(**window, use_saved=use_saved), request)),
        "tracks": partial(follow, "player_tracking", incident_id, lambda: start_player_tracks(
            incident_id, PlayerTrackRequest(**window), request)),
        "places": partial(estimate_track_positions, incident_id, request),
        "ball": partial(follow, "ball_tracking", incident_id, lambda: start_ball_track(
            incident_id, BallTrackRequest(**window), request)),
    }


@router.post("/{project_id}/tracking", status_code=status.HTTP_202_ACCEPTED)
def start_tracking(project_id: str, request: Request, options: TrackingOptions = TrackingOptions()) -> Job:
    """Follow the camera, the players and the ball through the seconds around
    the moment, and work out where everyone ran: it tells who is in the air,
    how high the ball is, and settles close calls between the teams. Makes
    what is missing or out of date, or the ``parts`` given. When one cannot
    be made the others still are, and the job ends ``failed`` with why."""
    project, incident = _with_moment(request, project_id)
    video = _ready_video(request, project)
    store, videos = _incidents(request), request.app.state.video_store
    window = {"video_id": video.id, "before_s": options.before_s, "after_s": options.after_s}

    def steps(control: JobControl) -> list[Step]:
        make = _following(request, control, incident.id, window, options.use_saved)
        parts = [part for part in make if options.parts is None or part in options.parts]
        problems: list[str] = []

        def due(part: TrackingPart) -> bool:
            # Asked when its turn comes: the parts before it can make it out of date, or make it too.
            stage = next(s for s in pipeline_api.build(store, videos, incident.id).stages if s.id == part)
            return stage.state in ("missing", "outdated") and not stage.needs

        def run(part: TrackingPart) -> None:
            # One that cannot be made does not keep the others from being made.
            try:
                if options.parts is not None or due(part):
                    _making(control, part, make[part])
            except HTTPException as exc:
                problems.append(str(exc.detail))
            except JobError as exc:
                problems.append(str(exc))
            if part == parts[-1] and problems:
                raise JobError(" ".join(problems))

        return [(FOLLOW_LABEL[part], partial(run, part)) for part in parts]

    return _start(request, "tracking", project, incident, steps, "pipeline", options)


@router.post("/{project_id}/reconstruction", status_code=status.HTTP_202_ACCEPTED)
def start_reconstruction(project_id: str, request: Request,
                         options: ReconstructionOptions = ReconstructionOptions()) -> Job:
    """Rebuild the people in 3D on the pitch. What the bodies rest on (teams,
    where everyone stands, heads, hands and feet) is made first where it is
    missing or out of date; one of those that cannot be made does not keep the
    bodies from being made, only from being as good, which ``pipeline`` says.
    Needs the calibration and the detection. Refused while tracking runs, as
    that tells who is in the air."""
    project, incident = _with_moment(request, project_id)
    store = _incidents(request)
    ctx = selection_api._ready(store, incident.id)
    frame_camera(ctx.calibration)
    if not ctx.people:
        raise _conflict(NOBODY_FOUND)
    if is_followed(request.app, incident.id):
        raise _conflict("The camera, the players or the ball are still being followed, which tells who is in the air. "
                        "Wait until that has ended, or cancel it.")

    def steps(control: JobControl) -> list[Step]:
        return _helped(request, control, incident.id, (BODIES_LABEL, _rebuilding(request, control, incident.id, options)))

    return _start(request, "reconstruction", project, incident, steps, f"bodies?approach={options.approach}", options)


def _before_the_bodies(project_id: str, request: Request) -> tuple[ProjectRecord, IncidentRecord]:
    """What is made before there are any bodies: refused where it cannot be, or
    is of no use."""
    project, incident = _with_moment(request, project_id)
    store = _incidents(request)
    ctx = selection_api._ready(store, incident.id)
    frame_camera(ctx.calibration)
    if not ctx.people:
        raise _conflict(NOBODY_FOUND)
    if bodies_made(store, incident.id):
        raise _conflict("The bodies have been made already.")
    if not request.app.state.bodies.quick():
        raise _conflict("This takes a graphics card, and the body model downloaded.")
    return project, incident


def _is_the_ball(options: object) -> bool:
    """Whether tracking with these options follows the ball alone."""
    return isinstance(options, TrackingOptions) and options.parts == ["ball"]


def _card_is_free(request: Request, incident_id: str) -> bool:
    """Whether bodies can be prepared now: nothing but the ball is being
    followed, for any incident. What tells who is in the air is then known."""
    jobs, state = _jobs(request), request.app.state
    return not any(j.active and (j.kind == "refresh" or j.kind == "tracking" and not _is_the_ball(jobs.settings_of(j.id)))
                   for j in jobs.list()) and not any(
        (job := getattr(state, name).job(incident_id)) is not None and job.running
        for name in ("camera_tracking", "player_tracking"))


@router.post("/{project_id}/preparation", status_code=status.HTTP_202_ACCEPTED)
def prepare_reconstruction(project_id: str, request: Request) -> Job:
    """Do the work of the first ``reconstruction`` ahead of time, while nothing
    else needs the graphics card, or beside following the ball. No bodies are
    saved, and nothing shows them:
    what the models found is kept (``cached_models``), so that the
    reconstruction takes seconds when it is asked for. Whoever is corrected in
    between is made again then. It stops for any other job that needs a model."""
    project, incident = _before_the_bodies(project_id, request)
    service, store = request.app.state.bodies, _incidents(request)
    if not service.keeps():
        raise _conflict("Nothing that is made ahead of time is kept: the cache is off.")
    if not _card_is_free(request, incident.id):
        raise _conflict("The play is being followed, which needs the graphics card too.")

    def make(control: JobControl) -> None:
        try:
            if not bodies_made(store, incident.id):  # made since it was asked for
                _rebuilding(request, control, incident.id, ReconstructionOptions(), save=False)()
        finally:
            service.release_models()  # nobody asked for it to fill the graphics card

    def steps(control: JobControl) -> list[Step]:
        return _helped(request, control, incident.id, ("Getting the 3D ready", partial(make, control)))

    return _start(request, "preparation", project, incident, steps, "pipeline")


@router.post("/{project_id}/preview", status_code=status.HTTP_202_ACCEPTED)
def start_preview(project_id: str, request: Request) -> Job:
    """Quick bodies from this frame alone (approach A), marked as a preview.
    The app does not use this: it is kept for what needs bodies fast.
    No verdict is given on them, and the first ``reconstruction`` takes their
    place; it starts from the same estimates, which are kept, so little is done
    twice. Refused where there are bodies already, while tracking runs, and where
    they would not be quick: without a GPU, or before the body model was ever
    downloaded."""
    project, incident = _before_the_bodies(project_id, request)
    store = _incidents(request)
    if is_followed(request.app, incident.id):
        raise _conflict("The play is being followed, which needs the graphics card too.")

    def make(control: JobControl) -> None:
        if not bodies_made(store, incident.id):  # made since it was asked for
            _rebuilding(request, control, incident.id, ReconstructionOptions(approach=PREVIEW_APPROACH), preview=True)()
            if control.cancelled:  # too late to stop it, but it is not wanted
                store.drop_preview(incident.id)

    def steps(control: JobControl) -> list[Step]:
        return _helped(request, control, incident.id, ("Building a 3D preview", partial(make, control)))

    return _start(request, "preview", project, incident, steps, f"bodies?approach={PREVIEW_APPROACH}")


@router.delete("/{project_id}/preview")
def drop_preview(project_id: str, request: Request) -> Project:
    """Do without it: stop one that is being made, and remove one that is there.
    For going on without bodies, which would otherwise be measured on it."""
    project, incident = _with_moment(request, project_id)
    for job in _jobs(request).list(incident.id):
        if job.active and job.kind == "preview":
            _jobs(request).cancel(job.id)
    _incidents(request).drop_preview(incident.id)
    return _view(request, project)


def _helped(request: Request, control: JobControl, incident_id: str, bodies: Step) -> list[Step]:
    """The bodies, after what they rest on in the frame that is missing or out of date."""
    making = partial(_making, control)
    made = pipeline_api.build(_incidents(request), request.app.state.video_store, incident_id)
    due = {s.id for s in made.stages if s.state in ("missing", "outdated")}
    label, work = bodies
    return [*((said, partial(making, stage, partial(_if_it_can, help_, incident_id, request)))
              for stage, said, help_ in BEFORE_BODIES if stage in due), (label, partial(making, "bodies", work))]


BEFORE_BODIES: tuple[tuple[pipeline_api.StageId, str, Callable[[str, Request], object]], ...] = (
    ("teams", "Telling the teams apart", classify_incident_teams),
    ("feet", "Working out where everyone stands", estimate_ground_positions),
    ("landmarks", "Finding heads, hands and feet", estimate_landmarks),
)
BODIES_LABEL = "Rebuilding everyone in 3D"


def _if_it_can(work: Callable[[str, Request], object], incident_id: str, request: Request) -> None:
    """Make something the bodies are better with, but can be made without."""
    try:
        work(incident_id, request)
    except JobCancelled:
        raise
    except Exception as exc:  # whatever is wrong with it, the bodies do not need it
        log.warning("The bodies of %s are made without a part of what helps them: %s", incident_id, getattr(exc, "detail", exc))


def _rebuilding(request: Request, control: JobControl, incident_id: str, options: ReconstructionOptions,
                preview: bool = False, save: bool = True) -> Callable[[], object]:
    def watch(part: str, done: int, total: int, share: float) -> None:
        control.go_on()
        control.progress(done, total, part, share)

    return partial(reconstruct_bodies, incident_id, request, approach=options.approach, people=options.people,
                   frames=options.frames, preview=preview, watch=watch, save=save)


@router.post("/{project_id}/refresh", status_code=status.HTTP_202_ACCEPTED)
def refresh(project_id: str, request: Request) -> Job:
    """Make again, with the models in use now, whatever a model made that has
    been replaced since (``pipeline``'s ``models_state``), and what rests on
    it. Only what there is: nothing is made that was not. The user's
    corrections are kept, and the pitch is fitted again from the same lines
    and points. The answer there was stays among the earlier ones."""
    project, incident = _with_moment(request, project_id)
    store, state = _incidents(request), request.app.state

    def plan() -> dict[str, pipeline_api.PipelineStage]:
        made = pipeline_api.build(store, state.video_store, incident.id, model_versions.now(state), state.stage_cache)
        return {s.id: s for s in made.stages if s.made_at is not None}

    before = plan()
    old = {s for s in before if before[s].models_state == "replaced"}
    if not old:
        raise _conflict("Everything here was made by the models in use now, as far as is known.")
    if not is_left_alone(request.app, incident.id):
        raise _conflict("Something is still being made for this incident. Wait until it has ended, or stop it.")
    # What rests on where the camera looked, or on who was followed, is followed again with it.
    video = _ready_video(request, project) if old & {"camera", "tracks", "ball"} else None
    offside_api.get_offside(incident.id, request)  # written down, so that the two can be set side by side

    def steps(control: JobControl) -> list[Step]:
        making = partial(_making, control)
        out: list[Step] = []

        def add(stage: pipeline_api.StageId, label: str, work: Callable[[], object], always: bool = True) -> None:
            def run() -> None:
                # Asked when its turn comes: what came before may have put it out of date, or left it as it was.
                if always or plan()[stage].state == "outdated":
                    making(stage, work)

            out.append((label, run))

        if "pitch" in old:
            add("pitch", "Fitting the pitch", partial(save_calibration, incident.id, _same_pitch_again(
                store.get_calibration(incident.id)), request))
        if "people" in old:
            def detect() -> None:
                bodies_aside(request)
                detect_incident(incident.id, request)

            add("people", "Finding everyone and the ball", detect)
        if video is not None:
            follow = _following(request, control, incident.id, _window_of(store, incident.id, video.id),
                                _used_saved(store, incident.id))
            for part, label in FOLLOW_LABEL.items():
                if part in before:
                    add(part, label, follow[part], part in old)
        for stage, label, work in BEFORE_BODIES:
            if stage in before:
                add(stage, label, partial(work, incident.id, request), stage in old)
        if "bodies" in before:
            # Always: only the people something changed for take a model.
            add("bodies", BODIES_LABEL, _rebuilding(request, control, incident.id, _same_bodies_again(
                store, incident.id)))
        return out

    return _start(request, "refresh", project, incident, steps, "pipeline")


def _same_pitch_again(record: CalibrationRecord) -> SaveCalibrationRequest:
    """What an automatic calibration was asked for."""
    swapped = record.automatic is not None and record.automatic.ends == "swapped_by_user"
    return SaveCalibrationRequest(
        method="automatic", dimensions=record.dimensions, swap_ends=swapped,
        points=[CalibrationPointInput(landmark_id=p.landmark_id, u=p.u, v=p.v) for p in record.points],
        lines=[CalibrationLineInput(line_id=n.line_id, u1=n.u1, v1=n.v1, u2=n.u2, v2=n.v2) for n in record.lines])


def _saved(read: Callable[[str], object], incident_id: str):
    try:
        return read(incident_id)
    except (IncidentNotFoundError, ValueError):
        return None


def _window_of(store: IncidentStore, incident_id: str, video_id: str) -> dict:
    """The seconds that were followed before."""
    made = (_saved(read, incident_id) for read in (store.get_camera_track, store.get_player_tracks, store.get_ball_track))
    asked = next((record.request for record in made if record is not None), TrackingOptions())
    return {"video_id": video_id, "before_s": asked.before_s, "after_s": asked.after_s}


def _used_saved(store: IncidentStore, incident_id: str) -> bool:
    camera = _saved(store.get_camera_track, incident_id)
    return camera is None or camera.request.use_saved


def _same_bodies_again(store: IncidentStore, incident_id: str) -> ReconstructionOptions:
    for approach in ("hybrid", "appearance", "geometric"):
        record = _saved(partial(store.get_bodies, approach=approach), incident_id)
        if record is not None and not record.preview:
            around = getattr(record.result, "sequence", None)
            return ReconstructionOptions(approach=approach, people=record.people,
                                         frames=min(8, around.frames) if around is not None and around.used else 0)
    return ReconstructionOptions()


# --- the answer -----------------------------------------------------------------------


@router.get("/{project_id}/analysis")
def get_analysis(project_id: str, request: Request, approach: SceneApproach = "auto",
            align: AlignMode = "image") -> OffsideStatus:
    """The offside line and each attacker's margin to it, from everything as
    it is saved now. No model runs. It is kept with the project, and worked
    out again only when something it is made from changed. The scene has it
    too. Without bodies, people are measured where they stand."""
    _, incident = _with_moment(request, project_id)
    report = offside_api.get_offside(incident.id, request, approach, align)
    if report.state == "unavailable":
        raise _conflict(report.reason)
    return report


@router.get("/{project_id}/scene")
def get_scene(project_id: str, request: Request, approach: SceneApproach = "auto",
              align: AlignMode = "image") -> FinalSceneStatus:
    """The 3D scene, with the pitch, the people, the ball, the camera and the
    offside line, as everything is saved now."""
    _, incident = _with_moment(request, project_id)
    return scene_api.final_scene(incident.id, request, approach, align)

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

import os
from pathlib import Path

from fastapi import FastAPI

from backend.vision.passes.spotter import shared_spotter

from .answer_history import AnswerHistory
from .answer_history import router as answer_history_router
from .answers import AnalysisStore
from .automatic_calibration import AutomaticCalibrationService
from .cache import router as cache_router
from .calibration import router as calibration_router
from .camera_tracking import CameraTrackingService
from .camera_tracking import router as camera_tracking_router
from .contact_labels import ContactLabelSource
from .contact_labels import router as contact_labels_router
from .exact_labels import router as exact_labels_router
from .detection import router as detection_router
from .detection_service import DetectionService
from .dev_access import DevAccess
from .dev_access import router as dev_access_router
from .dev_log import DevLog
from .dev_tools import router as dev_tools_router
from .field_settings import router as field_settings_router
from .ground_positions import CONTACT_NETWORK, PoseService
from .ground_positions import router as ground_positions_router
from .incident_store import IncidentStore
from .incidents import router as incidents_router
from .job_history import JobHistory
from .jobs import JobManager
from .jobs import router as jobs_router
from .pass_scan import PassScanService
from .pose_landmarks import LandmarkService
from .pose_landmarks import router as pose_landmarks_router
from .pose_labels import PoseLabelSource
from .pose_labels import router as pose_labels_router
from .pass_scan import router as pass_scan_router
from .media import REPO_ROOT, default_media_roots
from .model_versions import router as model_versions_router
from .ball_tracking import BallTrackingService
from .ball_tracking import router as ball_tracking_router
from .bodies import BodyService
from .bodies import router as bodies_router
from .player_tracking import PlayerTrackingService, default_embedder
from .offside import router as offside_router
from .pipeline import router as pipeline_router
from .confirmations import router as confirmations_router
from .quality import router as quality_router
from .player_tracking import router as player_tracking_router
from .project_store import ProjectStore
from .projects import router as projects_router
from .report import router as report_router
from .scene import router as scene_router
from .selection import router as selection_router
from .stage_cache import StageCache
from .teams import router as teams_router
from .track_corrections import router as track_corrections_router
from .video_index import VideoIndex
from .video_registry import VideoRegistry
from .video_store import VideoStore
from .verdict import router as verdict_router
from .videos import router as videos_router
from .workspace import router as workspace_router
from .world import router as world_router

INCIDENTS_DIR_ENV = "OFFSIDE_INCIDENTS_DIR"
VIDEOS_DIR_ENV = "OFFSIDE_VIDEOS_DIR"
PROJECTS_DIR_ENV = "OFFSIDE_PROJECTS_DIR"
CACHE_DIR_ENV = "OFFSIDE_CACHE_DIR"


def default_incidents_dir() -> Path:
    raw = os.environ.get(INCIDENTS_DIR_ENV, "").strip()
    return Path(raw).expanduser().resolve() if raw else REPO_ROOT / "data" / "incidents"


def default_videos_dir() -> Path:
    raw = os.environ.get(VIDEOS_DIR_ENV, "").strip()
    return Path(raw).expanduser().resolve() if raw else REPO_ROOT / "data" / "videos"


def default_projects_dir() -> Path:
    raw = os.environ.get(PROJECTS_DIR_ENV, "").strip()
    return Path(raw).expanduser().resolve() if raw else REPO_ROOT / "data" / "projects"


def default_cache_dir() -> Path:
    raw = os.environ.get(CACHE_DIR_ENV, "").strip()
    return Path(raw).expanduser().resolve() if raw else REPO_ROOT / "data" / "cache"


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    # The developer tools, where their key is set (dev_access). Elsewhere None, and nothing of them runs.
    app.state.dev_access = DevAccess.from_environment()
    app.state.dev_log = DevLog().start() if app.state.dev_access is not None else None
    app.state.media_roots = default_media_roots()
    app.state.incident_store = IncidentStore(default_incidents_dir())
    projects = app.state.projects = ProjectStore(default_projects_dir())
    app.state.analyses = AnalysisStore(projects.database)
    app.state.answer_history = AnswerHistory(projects.database)
    # What the models found, so that none is asked the same thing twice. Every service below looks there first.
    cache = app.state.stage_cache = StageCache(default_cache_dir())
    app.state.video_registry = VideoRegistry(known=VideoIndex(projects.database))
    # Runs what a project starts and does not wait for.
    app.state.job_history = JobHistory(projects.database)
    app.state.jobs = JobManager(history=app.state.job_history)
    # Loads its model on the first automatic calibration, not here.
    app.state.automatic_calibration = AutomaticCalibrationService(cache=cache)
    app.state.camera_tracking = CameraTrackingService(cache=cache)
    # Loads the detector on the first detection or warm-up, not here.
    app.state.detection = DetectionService(cache=cache)
    # Loads the pose network on the first ground positions or tracking job.
    app.state.poses = PoseService(cache=cache)
    # Pass detection's touch model was fitted on SynthPose's keypoints, so it
    # keeps that network whichever ground positions use (shared when the same).
    app.state.contact_poses = (app.state.poses if app.state.poses.network.name == CONTACT_NETWORK
                               else PoseService(network=CONTACT_NETWORK))
    # Loads each 2D landmark model on its first use.
    app.state.pose_landmarks = LandmarkService(cache=cache)
    # Loads each 3D body model on its first reconstruction.
    app.state.bodies = BodyService(cache=cache)
    # Loads its own detector (boxes only) and appearance embedder on the
    # first tracking job.
    app.state.player_tracking = PlayerTrackingService(poses=app.state.poses, embedder=default_embedder, cache=cache)
    app.state.ball_tracking = BallTrackingService(cache=cache)
    app.state.contact_labels = ContactLabelSource()
    app.state.pose_labels = PoseLabelSource()
    app.state.video_store = VideoStore(default_videos_dir())
    # Shares the ball and people detectors and the pose network; the
    # ball-action spotter is optional (used when it can load).
    app.state.pass_scans = PassScanService(ball_detector=app.state.ball_tracking.detector,
                                           player_detector=app.state.player_tracking.detector,
                                           poses=app.state.contact_poses, spotter=shared_spotter)
    try:
        yield
    finally:
        app.state.jobs.close()
        app.state.camera_tracking.close()
        app.state.player_tracking.close()
        app.state.ball_tracking.close()
        app.state.pass_scans.close()
        app.state.video_registry.close()
        projects.close()
        cache.close()
        if app.state.dev_log is not None:
            app.state.dev_log.close()


app = FastAPI(
    title="offside-reconstruction",
    version="0.1.0",
    description="Backend for the offside reconstruction pipeline.",
    lifespan=lifespan,
)
app.include_router(projects_router)
app.include_router(jobs_router)
app.include_router(cache_router)
app.include_router(videos_router)
app.include_router(incidents_router)
app.include_router(calibration_router)
app.include_router(field_settings_router)
app.include_router(camera_tracking_router)
app.include_router(detection_router)
app.include_router(player_tracking_router)
app.include_router(ball_tracking_router)
app.include_router(track_corrections_router)
app.include_router(teams_router)
app.include_router(ground_positions_router)
app.include_router(pose_landmarks_router)
app.include_router(selection_router)
app.include_router(confirmations_router)
app.include_router(bodies_router)
app.include_router(contact_labels_router)
app.include_router(exact_labels_router)
app.include_router(pose_labels_router)
app.include_router(pass_scan_router)
app.include_router(world_router)
app.include_router(scene_router)
app.include_router(offside_router)
app.include_router(answer_history_router)
app.include_router(workspace_router)
app.include_router(verdict_router)
app.include_router(report_router)
app.include_router(pipeline_router)
app.include_router(quality_router)
app.include_router(model_versions_router)
app.include_router(dev_access_router)
app.include_router(dev_tools_router)


@app.get("/health", tags=["meta"])
def health() -> dict[str, str]:
    """Liveness probe.

    Returns ``{"status": "ok"}`` with HTTP 200 whenever the process is
    serving requests. Intended for container/orchestrator health checks
    and smoke tests, not for deep dependency checks (DB, model load,
    etc.) which belong on a separate ``/ready`` endpoint later.
    """
    return {"status": "ok"}

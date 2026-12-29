"""Ground-position routes: where each person stands on the pitch.

Incident frame (``ground_positions.json``):

- ``POST /api/incidents/{id}/ground-positions`` estimates the keypoints of
  the saved detections of the incident frame and puts each person on the
  pitch through the frame's saved calibration (its camera when it has one),
  from the feet, else the mask, the hips or the box
  (``backend.vision.ground_positions``);
- ``GET`` on the same path reports whether there is a result and whether it
  is of the current detections and calibration (``FrameGroundStatus``).

Tracks (``player_track_positions.json``): the tracking job estimates every
tracked person's keypoints (``player_track_poses.json``) and, when the
incident has a camera track, their ground positions along each track, with
hidden feet filled in and jumps found. ``POST
/api/incidents/{id}/player-tracks/ground-positions`` computes them again
(after the camera track is made or remade); ``GET`` returns them.
"""

from __future__ import annotations

import importlib.util
import threading
import time
from datetime import datetime, timezone

import cv2
import numpy as np
from fastapi import APIRouter, HTTPException, Request, status

from backend.vision.calibration.camera_model.models import camera_of
from backend.vision.calibration.camera_tracking.models import CameraTrack, camera_at
from backend.vision.detection.behind import borrowed
from backend.vision.ground_positions import (
    GroundProjector,
    PoseEstimator,
    TrackGroundPositions,
    TrackInput,
    contact_for,
    covered,
    locate_frame,
    locate_tracks,
    over_someone,
    pose_network,
    temporal_for,
    to_models,
)
from backend.vision.ground_positions.models import ContactSettingsInfo
from backend.vision.ground_positions.skeleton import BOTH_FEET, KEYPOINTS

from .automatic_calibration import read_frame
from .cached_models import CachedKeypoints, keypoint_network_key
from .calibration_models import CalibrationRecord
from .camera_tracking_models import CameraTrackRecord
from .ground_position_models import (
    FrameGroundRecord,
    FrameGroundStatus,
    TrackGroundRecord,
    TrackGroundStatus,
    TrackPoseRecord,
)
from .incident_store import IncidentNotFoundError, IncidentStore, now_utc
from .model_use import ModelUse
from .model_versions import of_keypoints
from .player_tracking_models import PlayerTrackRecord
from .stage_cache import NO_CACHE, StageCache

router = APIRouter(tags=["ground positions"])

#: The network pass detection's touch model was fitted on.
CONTACT_NETWORK = "synthpose-b"


class PoseUnavailable(RuntimeError):
    """The pose network cannot run here; the message is for the user."""


class PoseService:
    """Holds the pose network, loaded on first use and shared by the frame
    route and the tracking job (one inference at a time)."""

    def __init__(self, factory=None, network: str | None = None, cache: StageCache = NO_CACHE) -> None:
        """``network``: ``ground_positions.networks``' name of one (default:
        the one in use); ``factory`` replaces it (tests). ``cache`` keeps the
        network's own answers."""
        self._cache = cache
        self.network = pose_network(network)
        self._factory = factory or self.network.factory
        self._estimator: PoseEstimator | None = None
        self.lock = threading.Lock()

    def release_models(self) -> list[str]:
        """Drop the loaded pose network when it is not estimating, so another model can use
        the GPU memory; it is loaded again on next use. Returns what was
        dropped."""
        if not self.lock.acquire(blocking=False):
            return []
        try:
            if self._estimator is None:
                return []
            self._estimator = None
            return ["ground-position pose network"]
        finally:
            self.lock.release()

    def models(self) -> list[ModelUse]:
        return of_keypoints(self.network) if self._factory is self.network.factory else []

    def available(self) -> str | None:
        """``None`` when it can run, else why not."""
        needs = self.network.needs
        if self._factory is self.network.factory and importlib.util.find_spec(needs) is None:
            return f"The {needs} package is not installed; run `uv sync`."
        return None

    def estimator(self) -> PoseEstimator:
        """The network. Behind the cache it loads when it is first needed, and
        says only then when it cannot (``PoseUnavailable``); ``load`` asks now."""
        if self._cache.on and self._factory is self.network.factory:
            key = keypoint_network_key(self.network)
            if key is not None:
                return CachedKeypoints(self._cache, key, self._loaded)
        return self._loaded()

    def load(self) -> None:
        """Load the network now, or raise ``PoseUnavailable``."""
        self._loaded()

    def _loaded(self) -> PoseEstimator:
        if self._estimator is None:
            reason = self.available()
            if reason:
                raise PoseUnavailable(reason)
            try:
                estimator = self._factory()
                estimator.load()
            except Exception as exc:  # missing download, no network
                raise PoseUnavailable(f"The pose network could not be loaded: {exc}") from exc
            self._estimator = estimator
        return self._estimator


def projector_of(calibration: CalibrationRecord) -> GroundProjector:
    """The calibration's camera when it has one, else its homography and lens."""
    camera = calibration.camera
    if camera is not None and camera.status == "ok":
        try:
            return GroundProjector.of_camera(camera_of(camera))
        except ValueError:
            pass
    return GroundProjector.of_homography(np.array(calibration.homography_pitch_to_image), calibration.lens_k,
                                         calibration.frame.width, calibration.frame.height)


def _store(request: Request) -> IncidentStore:
    return request.app.state.incident_store


def _poses(request: Request) -> PoseService:
    return request.app.state.poses


def _known(store: IncidentStore, incident_id: str) -> None:
    try:
        store.get(incident_id)
    except IncidentNotFoundError:
        raise HTTPException(status.HTTP_404_NOT_FOUND, "Unknown incident id.") from None


def _get(read, incident_id: str):
    try:
        return read(incident_id)
    except (IncidentNotFoundError, ValueError):
        return None


def is_current(record: FrameGroundRecord, detections, calibration: CalibrationRecord | None) -> bool:
    """Of these people and this pitch. A role corrected since moves nobody."""
    return (calibration is not None and record.calibration_updated_at == calibration.updated_at
            and record.detections_created_at == detections.created_at
            and record.pixel_sha256 == detections.frame.pixel_sha256)


@router.post("/api/incidents/{incident_id}/ground-positions")
def estimate_ground_positions(incident_id: str, request: Request) -> FrameGroundRecord:
    """Put every detected person of the incident frame on the pitch."""
    store = _store(request)
    _known(store, incident_id)
    detections = _get(store.get_detections, incident_id)
    if detections is None:
        raise HTTPException(status.HTTP_409_CONFLICT, "Detect the people in the incident frame first.")
    calibration = _get(store.get_calibration, incident_id)
    if calibration is None:
        raise HTTPException(status.HTTP_409_CONFLICT, "Calibrate the incident frame first.")
    service = _poses(request)
    image = cv2.cvtColor(read_frame(store.frame_path(incident_id)), cv2.COLOR_BGR2RGB)
    try:
        with service.lock:
            result = locate_frame(image, detections.result.detections, projector_of(calibration),
                                  service.estimator())
    except PoseUnavailable as exc:
        raise HTTPException(status.HTTP_503_SERVICE_UNAVAILABLE, str(exc)) from None
    record = FrameGroundRecord(
        incident_id=incident_id, created_at=now_utc(), detections_created_at=detections.created_at,
        detections_corrected_at=detections.corrected_at, pixel_sha256=detections.frame.pixel_sha256,
        calibration_updated_at=calibration.updated_at, result=result)
    return store.save_ground_positions(record)


@router.get("/api/incidents/{incident_id}/ground-positions")
def ground_positions(incident_id: str, request: Request) -> FrameGroundStatus:
    store = _store(request)
    _known(store, incident_id)
    record = _get(store.get_ground_positions, incident_id)
    if record is None:
        return FrameGroundStatus(state="none")
    detections = _get(store.get_detections, incident_id)
    calibration = _get(store.get_calibration, incident_id)
    current = detections is not None and is_current(record, detections, calibration)
    return FrameGroundStatus(state="current" if current else "stale", record=record)


# --- tracks ------------------------------------------------------------------


def _own_feet(tracks: PlayerTrackRecord, points: dict[tuple[int, int], np.ndarray]) -> None:
    """Take from whoever was put back from behind someone (``api.put_back``) the
    keypoints that are of the one in front, in every frame: their feet would be
    followed as the other's. Where none are left, the way they went is drawn across
    (``temporal``), which was 0.17 m off for a gap like that of 0.4 s."""
    back = {o.track_id for o in tracks.result.observations if o.detection.put_back is not None}
    if not back:
        return
    by_frame: dict[int, list] = {}
    for o in tracks.result.observations:
        if (o.track_id, o.frame_index) in points:
            by_frame.setdefault(o.frame_index, []).append(o)
    for frame_index, seen in by_frame.items():
        # As the network gave them: whoever is in front may have been put back too.
        given = {o.track_id: points[(o.track_id, frame_index)] for o in seen}
        for o in seen:
            if o.track_id not in back:
                continue
            theirs = borrowed(given[o.track_id], o.detection.box.as_list(),
                              [(given[q.track_id], q.detection.box.as_list()) for q in seen if q.track_id != o.track_id],
                              BOTH_FEET)
            if theirs.any():
                own = given[o.track_id].copy()
                own[theirs, 2] = 0.0
                points[(o.track_id, frame_index)] = own


def track_positions(tracks: PlayerTrackRecord, poses: TrackPoseRecord, camera: CameraTrack) -> TrackGroundPositions:
    """Ground positions of every tracked person with keypoints, through the
    camera of each frame of the camera track."""
    start = time.perf_counter()
    points = {(p.track_id, p.frame_index): np.array(p.points, np.float64) for p in poses.poses}
    _own_feet(tracks, points)
    projectors: dict[int, GroundProjector | None] = {}
    for f in tracks.result.frames:
        frame = camera.frame(f.frame_index) if camera.status == "ok" else None
        projectors[f.frame_index] = GroundProjector.of_camera(camera_at(camera, frame)) if frame else None
    inputs = []
    hidden: dict[tuple[int, int], np.ndarray] = {}
    mixed: dict[tuple[int, int], bool] = {}
    by_frame: dict[int, list] = {}
    for o in tracks.result.observations:
        by_frame.setdefault(o.frame_index, []).append(o)
    for frame_index, seen in by_frame.items():
        # Theirs may be the points of whoever stands in front of them.
        boxes = np.array([o.detection.box.as_list() for o in seen], np.float64)
        theirs = [points.get((o.track_id, frame_index)) for o in seen]
        theirs = np.array([np.zeros((len(KEYPOINTS), 3)) if p is None else p for p in theirs])
        hidden.update({(o.track_id, frame_index): h for o, h in zip(seen, covered(boxes, theirs))})
        mixed.update({(o.track_id, frame_index): bool(m) for o, m in zip(seen, over_someone(boxes, theirs))})
    for o in tracks.result.observations:
        inputs.append(TrackInput(
            track_id=o.track_id, frame_index=o.frame_index, time_s=o.time_s,
            box=np.array(o.detection.box.as_list(), np.float64), points=points.get((o.track_id, o.frame_index)),
            projector=projectors.get(o.frame_index), key=o.detection.id,
            hidden=hidden[(o.track_id, o.frame_index)], mixed=mixed[(o.track_id, o.frame_index)]))
    contact, temporal = contact_for(poses.pose_model), temporal_for(poses.pose_model)
    results = locate_tracks(inputs, contact, temporal)
    positions, jumps = to_models(results)
    calibrated = sum(p is not None for p in projectors.values())
    warnings = []
    if calibrated < len(projectors):
        warnings.append(f"{len(projectors) - calibrated} of {len(projectors)} tracked frames are outside the camera "
                        "track (another shot, or not tracked) and have no ground positions.")
    return TrackGroundPositions(
        created_at=datetime.now(timezone.utc), width=tracks.result.width, height=tracks.result.height,
        pose_model=poses.pose_model,
        settings=ContactSettingsInfo(values={**contact.info().values, "temporal": temporal.info()}),
        calibrated_frames=calibrated, frames=len(projectors), positions=positions, airborne=jumps,
        warnings=warnings, elapsed_s=time.perf_counter() - start)


def compute_track_positions(store: IncidentStore, incident_id: str) -> TrackGroundRecord:
    """Ground positions of the saved tracks; raises ``LookupError`` with a
    message for the user when something they need is missing."""
    tracks = _get(store.get_player_tracks, incident_id)
    if tracks is None:
        raise LookupError("Track the people around the incident first.")
    poses = _get(store.get_track_poses, incident_id)
    if poses is None or poses.tracks_created_at != tracks.created_at:
        raise LookupError("The tracks have no keypoints; track the people again.")
    camera = _get(store.get_camera_track, incident_id)
    if camera is None or camera.track.status != "ok":
        raise LookupError("Track the camera first: each tracked frame needs its camera.")
    result = track_positions(tracks, poses, camera.track)
    return store.save_track_positions(TrackGroundRecord(
        incident_id=incident_id, created_at=now_utc(), tracks_created_at=tracks.created_at,
        camera_track_created_at=camera.created_at, result=result))


@router.post("/api/incidents/{incident_id}/player-tracks/ground-positions")
def estimate_track_positions(incident_id: str, request: Request) -> TrackGroundRecord:
    store = _store(request)
    _known(store, incident_id)
    try:
        return compute_track_positions(store, incident_id)
    except LookupError as exc:
        raise HTTPException(status.HTTP_409_CONFLICT, str(exc)) from None


@router.get("/api/incidents/{incident_id}/player-tracks/ground-positions")
def track_ground_positions(incident_id: str, request: Request) -> TrackGroundStatus:
    store = _store(request)
    _known(store, incident_id)
    record = _get(store.get_track_positions, incident_id)
    tracks = _get(store.get_player_tracks, incident_id)
    camera: CameraTrackRecord | None = _get(store.get_camera_track, incident_id)
    if record is None:
        poses = _get(store.get_track_poses, incident_id)
        if tracks is None or poses is None or poses.tracks_created_at != tracks.created_at:
            return TrackGroundStatus(state="unavailable", reason="Track the people around the incident first.")
        if camera is None or camera.track.status != "ok":
            return TrackGroundStatus(state="unavailable", reason="Track the camera first.")
        return TrackGroundStatus(state="none")
    current = (tracks is not None and camera is not None and record.tracks_created_at == tracks.created_at
               and record.camera_track_created_at == camera.created_at and record.jumps_by_gravity)
    return TrackGroundStatus(state="current" if current else "stale", record=record)

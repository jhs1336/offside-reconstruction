"""3D body routes: a body mesh for each person of the incident frame, put
on the pitch through the calibration (``backend.vision.reconstruction``).

- ``GET /api/body/models`` lists the body models that can be chosen, the
  default first, and whether each can run here;
- ``POST /api/incidents/{id}/bodies`` reconstructs the people and saves
  the result (``bodies_{approach}.json``) and their meshes
  (``bodies_{approach}.glb``). Query parameters:
  ``approach`` (``appearance``, approach A), ``model``, ``prompts``
  (``worst``, ``all`` or ``none``), ``placement`` (``contact`` or
  ``anchored``), ``people`` (``all`` or ``roles``: the offside selection's
  passer, attackers and defenders) and ``mask`` (give the refined mask);
- ``GET`` on the same path (``?approach=``) reports whether there is a
  result and whether it is of the current detections and calibration;
- ``GET .../bodies/{approach}.glb`` serves the meshes (glTF 2.0, world
  metres, one mesh per person named by their key).

It needs the saved detections and a calibration with a full camera. It
uses, when they are of the current detections, the 2D landmarks
(``pose_landmarks.json``, as keypoint prompts and to check the result)
and the offside selection's pitch positions (ground positions, or the
user's corrected placement), as the anchor of ``anchored`` placement.
"""

from __future__ import annotations

import importlib.util
import logging
import threading
from typing import Literal

import cv2
import numpy as np
from fastapi import APIRouter, HTTPException, Request, status
from fastapi.responses import FileResponse

from backend.vision.calibration.camera_model.models import camera_of
from backend.vision.detection.masks import decode
from backend.vision.reconstruction.appearance import AppearanceSettings, PersonInput, reconstruct
from backend.vision.reconstruction.glb import write_glb
from backend.vision.reconstruction.models import Approach
from backend.vision.reconstruction.placement import GroundAnchor
from backend.vision.reconstruction.prompts import PromptSettings
from backend.vision.reconstruction.sam3d import (
    DEFAULT_VARIANT,
    LICENCE,
    VARIANTS,
    BodyModelUnavailable,
    GpuMemoryError,
    SamBodyEstimator,
)

from . import selection as selection_api
from .automatic_calibration import read_frame
from .body_models import BodyModelEntry, BodyRecord, BodyStatus
from .incident_store import IncidentNotFoundError, IncidentStore, now_utc
from .pose_landmarks import is_current as landmarks_current

router = APIRouter(tags=["3D bodies"])

#: Packages the vendored SAM 3D Body code needs (the ``body3d`` extra).
_NEEDS = ("torch", "roma", "yacs", "omegaconf", "einops", "timm")
#: ``app.state`` services whose models share the GPU and can let them go
#: (each ``release_models()``; reloaded on their next use).
_GPU_SERVICES = ("detection", "poses", "pose_landmarks", "player_tracking", "ball_tracking",
                 "automatic_calibration")

log = logging.getLogger(__name__)


def release_gpu_models(app) -> list[str]:
    """Ask the app's other services to drop their idle models, so the body
    model fits on a small GPU. Returns what was dropped."""
    released: list[str] = []
    for name in _GPU_SERVICES:
        release = getattr(getattr(app.state, name, None), "release_models", None)
        if release is not None:
            released += release()
    return released


class BodyService:
    """Holds the body models, each loaded on first use (one reconstruction at a time)."""

    def __init__(self, factory=None) -> None:
        self._factory = factory or SamBodyEstimator
        self._models: dict[str, object] = {}
        self.lock = threading.Lock()

    def model(self, name: str):
        if name not in VARIANTS:
            raise KeyError(name)
        if name not in self._models:
            self._models[name] = self._factory(name)
        return self._models[name]


def _missing_packages() -> list[str]:
    return [p for p in _NEEDS if importlib.util.find_spec(p) is None]


def _cached(repo: str) -> bool:
    try:
        from huggingface_hub import try_to_load_from_cache
    except ImportError:
        return False
    return isinstance(try_to_load_from_cache(repo, "model.ckpt"), str)


def _store(request: Request) -> IncidentStore:
    return request.app.state.incident_store


def _get(read, *args):
    try:
        return read(*args)
    except (IncidentNotFoundError, ValueError):
        return None


@router.get("/api/body/models")
def body_models() -> list[BodyModelEntry]:
    missing = _missing_packages()
    reason = f"Missing packages: {', '.join(missing)} (install the body3d extra)." if missing else None
    names = [DEFAULT_VARIANT, *(n for n in VARIANTS if n != DEFAULT_VARIANT)]
    return [BodyModelEntry(name=n, weights=VARIANTS[n], licence=LICENCE, approach="appearance",
                           default=n == DEFAULT_VARIANT, installed=_cached(VARIANTS[n]), available=not missing,
                           reason=reason) for n in names]


def _stale_reason(record: BodyRecord, ctx: selection_api.Context) -> str | None:
    d = ctx.detections
    if (record.detections_created_at != d.created_at or record.detections_corrected_at != d.corrected_at
            or record.pixel_sha256 != d.frame.pixel_sha256):
        return "The detections changed since the bodies were made."
    if record.calibration_updated_at != ctx.calibration.updated_at:
        return "The calibration changed since the bodies were made."
    return None


@router.get("/api/incidents/{incident_id}/bodies")
def bodies(incident_id: str, request: Request, approach: Approach = "appearance") -> BodyStatus:
    store = _store(request)
    ctx = selection_api._context(store, incident_id)
    record = _get(store.get_bodies, incident_id, approach)
    if record is None:
        return BodyStatus(state="none", approach=approach)
    reason = ctx if isinstance(ctx, str) else _stale_reason(record, ctx)
    return BodyStatus(state="stale" if reason else "current", approach=approach, record=record, reason=reason)


@router.get("/api/incidents/{incident_id}/bodies/{approach}.glb")
def body_meshes(incident_id: str, approach: Approach, request: Request) -> FileResponse:
    try:
        path = _store(request).bodies_mesh_path(incident_id, approach)
    except IncidentNotFoundError:
        raise HTTPException(status.HTTP_404_NOT_FOUND, "No body meshes for this incident.") from None
    return FileResponse(path, media_type="model/gltf-binary", headers={"Cache-Control": "no-cache"})


@router.post("/api/incidents/{incident_id}/bodies")
def reconstruct_bodies(
    incident_id: str,
    request: Request,
    approach: Approach = "appearance",
    model: str = DEFAULT_VARIANT,
    prompts: Literal["worst", "all", "none"] = "worst",
    placement: Literal["contact", "anchored"] = "contact",
    people: Literal["all", "roles"] = "all",
    mask: bool = True,
) -> BodyRecord:
    """Reconstruct the incident frame's people in 3D and save them."""
    if model not in VARIANTS:
        raise HTTPException(422, f"Unknown body model {model!r}.")
    store = _store(request)
    ctx = selection_api._ready(store, incident_id)
    calibration = ctx.calibration
    try:
        camera = camera_of(calibration.camera) if calibration.camera is not None else None
    except ValueError:
        camera = None
    if camera is None:
        raise HTTPException(status.HTTP_409_CONFLICT,
                            "The calibration has no full camera (position, rotation, focal length): the bodies "
                            "are put on the pitch through it. Calibrate the incident frame again.")
    selection = selection_api._status(ctx).selection
    scene = {p.key: p for p in selection.people if p.origin == "detection"}
    wanted = set(scene)
    if people == "roles":
        wanted &= {m.key for m in selection.members if m.role is not None}
        if not wanted:
            raise HTTPException(status.HTTP_409_CONFLICT, "No passer, attacker or defender is selected yet.")
    landmark_record = _get(store.get_pose_landmarks, incident_id)
    if landmark_record is not None and not landmarks_current(landmark_record, ctx.detections):
        landmark_record = None
    landmarks = {p.id: p for p in landmark_record.result.people} if landmark_record else {}
    ground = {g.id: g for g in ctx.ground.result.positions} if ctx.ground is not None else {}
    inputs: list[PersonInput] = []
    for d in ctx.people:
        if d.id not in wanted:
            continue
        sp = scene[d.id]
        lm = landmarks.get(d.id)
        points = None
        if lm is not None:
            points = np.array([(np.nan, np.nan, 0.0) if q is None else q for q in lm.points], np.float64)
        g = ground.get(d.id)
        airborne = g.airborne_height_m if g is not None and g.airborne else None
        inputs.append(PersonInput(
            key=d.id, class_name=d.class_name, box=tuple(d.box.as_list()),
            mask=decode(d.mask) if d.mask is not None else None, landmarks=points,
            landmark_status=lm.association.status if lm is not None else None,
            anchor=GroundAnchor(tuple(sp.pitch_m), airborne), anchor_method=sp.method))
    settings = AppearanceSettings(prompts=PromptSettings(mode=prompts), placement=placement, use_mask=mask)
    image = cv2.cvtColor(read_frame(store.frame_path(incident_id)), cv2.COLOR_BGR2RGB)
    service: BodyService = request.app.state.bodies
    landmark_model = landmark_record.result.model.name if landmark_record else None
    try:
        with service.lock:
            try:
                result = reconstruct(image, camera, inputs, service.model(model), settings, landmark_model)
            except GpuMemoryError as exc:
                # Other models of this server (detector, pose networks...) hold
                # the GPU: let them go and try once more.
                released = release_gpu_models(request.app)
                if not released:
                    raise
                log.warning("%s Released %s; trying again.", exc, ", ".join(released))
                try:
                    result = reconstruct(image, camera, inputs, service.model(model), settings, landmark_model)
                except GpuMemoryError as again:
                    raise GpuMemoryError(f"{again} The other models of this server were released first "
                                         f"({', '.join(released)}). Restart the backend to free the GPU, "
                                         "or close other programs using it.") from None
    except BodyModelUnavailable as exc:
        raise HTTPException(status.HTTP_503_SERVICE_UNAVAILABLE, str(exc)) from None
    record = BodyRecord(
        incident_id=incident_id, created_at=now_utc(), detections_created_at=ctx.detections.created_at,
        detections_corrected_at=ctx.detections.corrected_at, pixel_sha256=ctx.detections.frame.pixel_sha256,
        calibration_updated_at=calibration.updated_at,
        landmarks_created_at=landmark_record.created_at if landmark_record else None,
        ground_positions_created_at=ctx.ground.created_at if ctx.ground is not None else None,
        people=people, result=result.bodies)
    return store.save_bodies(record, write_glb(result.meshes, result.faces))

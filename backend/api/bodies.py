"""3D body routes: a body mesh for each person of the incident frame, put
on the pitch through the calibration (``backend.vision.reconstruction``).

- ``GET /api/body/models`` lists the body models that can be chosen, the
  default first, and whether each can run here;
- ``POST /api/incidents/{id}/bodies`` reconstructs the people and saves
  the result (``bodies_{approach}.json``) and their meshes
  (``bodies_{approach}.glb``). Query parameters:
  ``approach`` (``appearance``, approach A; ``geometric``, approach B;
  ``hybrid``, approach C), ``people`` (``all`` or ``roles``: the offside
  selection's passer, attackers and defenders); for A and C ``model``,
  ``prompts`` (``worst``, ``all`` or ``none``) and ``mask`` (give the
  refined mask); for A ``placement`` (``contact`` or ``anchored``); for B
  ``window`` (neighbouring frames on each side), ``hypotheses`` and the
  energy's weights ``w_reprojection``, ``w_bone``, ``w_ground``,
  ``w_pose``, ``w_temporal``, and ``proportions`` (``measured``: the bone
  proportions measured for the landmark model, when there are;
  ``template``: the anthropometric template); for C the energy's weights
  ``w_reprojection``, ``w_ground``, ``w_stature``, ``w_upright``,
  ``w_pose`` (the same names mean C's terms there), ``offsets``
  (``measured``: the 2D model's definition offsets against the body
  model's keypoints, when measured; ``none``: the landmarks as given), and
  ``frames``: fit each person over that many neighbouring frames each side
  along their player track (``body_sequences``, ``reconstruction.temporal``;
  0: the incident frame alone);
- ``GET`` on the same path (``?approach=``) reports whether there is a
  result and whether it is of the current detections and calibration;
- ``GET .../bodies/{approach}.glb`` serves the meshes (glTF 2.0, world
  metres, one mesh per person named by their key).

It needs the saved detections and a calibration with a full camera. It
uses, when they are of the current detections, the 2D landmarks
(``pose_landmarks.json``: A's keypoint prompts, B's observations, and the
check of all three) and the offside selection's pitch positions (ground
positions, or the user's corrected placement: A's ``anchored`` placement,
B's and C's ground terms). Approach B also uses, when the incident has them, the
player tracks, their keypoints, the camera track and the tracked ground
positions for the neighbouring frames (``body_windows``).

Every approach's people are then summarised the same way
(``reconstruction.summary``): method, ground position, scale,
orientation, each landmark's confidence (seen, behind the own body,
behind another person, outside the frame) and a quality score; each mesh
vertex carries its body part's confidence (``_CONFIDENCE`` in the glTF
file) for the viewer to show the uncertain parts.
"""

from __future__ import annotations

import importlib.util
import logging
import threading
from collections.abc import Callable
from dataclasses import replace
from typing import Annotated, Literal

import cv2
import numpy as np
from fastapi import APIRouter, Depends, HTTPException, Query, Request, status
from fastapi.responses import FileResponse

from backend.vision.calibration.camera_model.models import camera_of
from backend.vision.detection.detector import pick_device
from backend.vision.detection.masks import decode
from backend.vision.reconstruction.appearance import AppearanceSettings, PersonInput, Progress, reconstruct
from backend.vision.pose.landmarks import to_landmarks
from backend.vision.reconstruction.geometric import GeometricResult, GeometricSettings, Weights
from backend.vision.reconstruction.geometric.proportions import load as load_proportions
from backend.vision.reconstruction.geometric import reconstruct as reconstruct_geometric
from backend.vision.reconstruction.glb import write_glb
from backend.vision.reconstruction.hybrid import HybridResult, HybridSettings
from backend.vision.reconstruction.hybrid import Weights as HybridWeights
from backend.vision.reconstruction.hybrid import reconstruct as reconstruct_hybrid
from backend.vision.reconstruction.hybrid.hidden import Help, Known, known_from
from backend.vision.reconstruction.hybrid.offsets import load as load_offsets
from backend.vision.reconstruction.models import Approach
from backend.vision.reconstruction.placement import GroundAnchor
from backend.vision.reconstruction.geometric import mannequin
from backend.vision.reconstruction.summary import FramePerson, annotate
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
from .cached_models import CachedBodyModel, CachedFits, body_model_key, cached_bodies
from .body_windows import _LOOSE_SYNTHPOSE, PersonEntry, TrackSources, build_windows, ground_evidence
from .calibration_models import CalibrationRecord
from .gpu import exact_products, release_others
from .incident_store import PREVIEW_APPROACH, IncidentNotFoundError, IncidentStore, now_utc
from .jobs import JobCancelled
from .pose_landmarks import is_current as landmarks_current
from .stage_cache import NO_CACHE, StageCache

router = APIRouter(tags=["3D bodies"])

#: Packages the vendored SAM 3D Body code needs (the ``body3d`` extra).
_NEEDS = ("torch", "roma", "yacs", "omegaconf", "einops", "timm")
#: What fits everyone's frames together (``cached_bodies``).
FITTING_CODE = ("backend/vision/reconstruction", "backend/vision/calibration/camera_model/camera.py",
                "backend/vision/pose/landmarks.py")

log = logging.getLogger(__name__)

NOBODY_FOUND = ("Bodies are made from the outlines of the people the app found, and it found nobody here. Whoever was "
                "added by hand is measured where they stand.")

Weight = Annotated[float, Query(ge=0, le=100)]

#: Told how far the bodies are: the part in hand (``appearance.Progress``),
#: how much of it is done, of how much, and the share of all of it done.
Watch = Callable[[str, int, int, float], None]
#: How the time is divided between the parts, the body model's loading left out
#: (hybrid: 10 people on an Arc 130V, 9 s and 18 s).
_SHARES: dict[Approach, dict[str, float]] = {
    "appearance": {"bodies": 1.0}, "hybrid": {"bodies": 0.35, "fitting": 0.65}, "geometric": {"fitting": 1.0}}


def _progress(watch: Watch | None, approach: Approach) -> Progress | None:
    if watch is None:
        return None

    def tell(part: str, done: int, total: int) -> None:
        share = 0.0
        for name, weight in _SHARES[approach].items():
            if name == part:
                share += weight * done / max(1, total)
                break
            share += weight
        watch(part, done, total, 0.0 if part == "loading" else min(1.0, share))
    return tell


def _unwatched() -> None:
    """Only a job watches how far the bodies are (``projects``)."""


def _saved() -> bool:
    """Only a job makes them ahead of time, without saving them (``projects``)."""
    return True


class BodyService:
    """Holds the body models, each loaded on first use (one reconstruction at a time)."""

    def __init__(self, factory=None, cache: StageCache = NO_CACHE) -> None:
        """``cache`` keeps each person's body and fit: only those something
        changed for are made again."""
        self.cache = cache
        self._factory = factory or SamBodyEstimator
        self._models: dict[str, object] = {}
        self.lock = threading.Lock()

    def model(self, name: str):
        if name not in VARIANTS:
            raise KeyError(name)
        if name not in self._models:
            model = self._factory(name)
            if self.cache.on and self._factory is SamBodyEstimator and (key := body_model_key(name)) is not None:
                model = CachedBodyModel(self.cache, key, model)
            self._models[name] = model
        return self._models[name]

    def quick(self) -> bool:
        """Whether bodies take seconds here: the model is downloaded, and there
        is a GPU to run it on."""
        if self._factory is not SamBodyEstimator:
            return True
        return not _missing_packages() and _cached(VARIANTS[DEFAULT_VARIANT]) and pick_device() != "cpu"

    def keeps(self) -> bool:
        """Whether bodies made once are quick to make again: there is a cache."""
        return self.cache.on

    def release_models(self) -> list[str]:
        """Drop the body models a small GPU cannot hold beside the others,
        when none is running (``gpu.bodies_aside``); each is loaded again on
        its next use. Returns what was dropped."""
        if not self.lock.acquire(blocking=False):
            return []
        try:
            crowding = [n for n, m in self._models.items() if getattr(m, "crowds_gpu", bool)()]
            for name in crowding:
                del self._models[name]
            return crowding
        finally:
            self.lock.release()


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
    if record.detections_created_at != d.created_at or record.pixel_sha256 != d.frame.pixel_sha256:
        return "The detections changed since the bodies were made."
    # A role says how tall someone probably is. It matters to those who have a body, and only while it differs.
    roles = {p.id: p.class_name for p in d.result.detections}
    if any(roles.get(p.key) != p.class_name for p in record.result.people):
        return "Someone's role changed since the bodies were made."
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


def frame_camera(calibration: CalibrationRecord):
    """The calibration's full camera; a 409 when it has none."""
    try:
        camera = camera_of(calibration.camera) if calibration.camera is not None else None
    except ValueError:
        camera = None
    if camera is None:
        raise HTTPException(status.HTTP_409_CONFLICT,
                            "The calibration has no full camera (position, rotation, focal length): the bodies "
                            "are put on the pitch through it. Calibrate the incident frame again.")
    return camera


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
    window: Annotated[int, Query(ge=0, le=10)] = 3,
    hypotheses: bool = True,
    proportions: Literal["measured", "template"] = "measured",
    w_reprojection: Weight = 1.0,
    w_bone: Weight = 1.0,
    w_ground: Weight = 1.0,
    w_pose: Weight = 1.0,
    w_temporal: Weight = 1.0,
    w_stature: Weight = 1.0,
    w_upright: Weight = 1.0,
    offsets: Literal["measured", "none"] = "measured",
    frames: Annotated[int, Query(ge=0, le=8)] = 0,
    preview: bool = False,
    watch: Annotated[object, Depends(_unwatched)] = None,
    save: Annotated[bool, Depends(_saved)] = True,
) -> BodyRecord:
    """Reconstruct the incident frame's people in 3D and save them.
    ``model``, ``prompts`` and ``mask`` are approach A's and C's,
    ``placement`` A's; ``window`` (neighbouring frames each side),
    ``hypotheses`` and ``proportions`` are approach B's; the ``w_*``
    weights are B's or C's energy's. ``preview`` marks approach A's as made
    to look at meanwhile (``BodyRecord.preview``). ``watch`` (``Watch``, not a parameter of
    the route) is told how far it is; what it raises stops the work. ``save``
    (nor is this one): ``False`` leaves the incident as it is. What was found
    is then only in the cache, for the next time (approaches A and C)."""
    progress = _progress(watch, approach)
    if approach in ("appearance", "hybrid") and model not in VARIANTS:
        raise HTTPException(422, f"Unknown body model {model!r}.")
    if preview and approach != PREVIEW_APPROACH:
        raise HTTPException(422, f"A preview is made with approach={PREVIEW_APPROACH}.")
    store = _store(request)
    ctx = selection_api._ready(store, incident_id)
    calibration = ctx.calibration
    camera = frame_camera(calibration)
    selection = selection_api._status(ctx).selection
    scene = {p.key: p for p in selection.people if p.origin == "detection"}
    wanted = set(scene)
    if not wanted:
        raise HTTPException(status.HTTP_409_CONFLICT, NOBODY_FOUND)
    if people == "roles":
        wanted &= {m.key for m in selection.members if m.role is not None}
        if not wanted:
            raise HTTPException(status.HTTP_409_CONFLICT, "No passer, attacker or defender is selected yet.")
    landmark_record = _get(store.get_pose_landmarks, incident_id)
    if landmark_record is not None and not landmarks_current(landmark_record, ctx.detections):
        landmark_record = None
    if approach == "geometric":
        settings = GeometricSettings(
            weights=Weights(reprojection=w_reprojection, bone=w_bone, ground=w_ground, pose=w_pose,
                            temporal=w_temporal), hypotheses=hypotheses)
        return _geometric(store, incident_id, ctx, camera, scene, wanted, landmark_record, settings, window, people,
                          measured_proportions=proportions == "measured", progress=progress,
                          cache=request.app.state.bodies.cache)
    inputs = _appearance_inputs(ctx, scene, wanted, landmark_record)
    appearance = AppearanceSettings(prompts=PromptSettings(mode=prompts), placement=placement, use_mask=mask)
    image = cv2.cvtColor(read_frame(store.frame_path(incident_id)), cv2.COLOR_BGR2RGB)
    service: BodyService = request.app.state.bodies
    landmark_model = landmark_record.result.model.name if landmark_record else None
    if approach == "hybrid":
        # The 2D model's definition offsets, when measured for it.
        measured = load_offsets(landmark_model) if offsets == "measured" else None
        settings = HybridSettings(weights=HybridWeights(reprojection=w_reprojection, ground=w_ground, stature=w_stature,
                                                        upright=w_upright, pose=w_pose),
                                  landmark_offsets=None if measured is None else tuple(float(v) for v in measured))
        grounds = _ground_evidence(ctx, scene, wanted)
        offsets_model = landmark_model if measured is not None else None

        def run():
            helps = _hidden_helps(request, store, incident_id, ctx, wanted, service.model(model), settings, appearance,
                                  landmark_model, progress)
            if frames <= 0:
                body_model = service.model(model)
                fits = CachedFits(service.cache, body_model.key) if isinstance(body_model, CachedBodyModel) else None
                return reconstruct_hybrid(image, camera, inputs, body_model, grounds, settings, appearance,
                                          landmark_model, offsets_model, progress, fits, helps)
            return _temporal(request, store, incident_id, image, camera, inputs, service.model(model), grounds,
                             settings, appearance, landmark_model, offsets_model, frames, progress, helps)
    else:
        def run():
            return reconstruct(image, camera, inputs, service.model(model), appearance, landmark_model, progress)

    def run_with_parts():
        done = run()
        return done, _rest_parts(service.model(model), done.bodies)

    result, parts = _on_gpu(request, service, run_with_parts, service.model(model))
    annotated = annotate(result.bodies, result.meshes, camera, _frame_people(ctx, landmark_record), parts)
    sequence = getattr(result.bodies, "sequence", None)
    used = sequence is not None and sequence.used
    record = BodyRecord(
        incident_id=incident_id, created_at=now_utc(), detections_created_at=ctx.detections.created_at,
        detections_corrected_at=ctx.detections.corrected_at, pixel_sha256=ctx.detections.frame.pixel_sha256,
        calibration_updated_at=calibration.updated_at,
        landmarks_created_at=landmark_record.created_at if landmark_record else None,
        ground_positions_created_at=ctx.ground.created_at if ctx.ground is not None else None,
        tracks_created_at=_get(store.get_player_tracks, incident_id).created_at if used else None,
        camera_track_created_at=_get(store.get_camera_track, incident_id).created_at if used else None,
        people=people, preview=preview, result=annotated.bodies)
    if not save:
        return record
    return store.save_bodies(record, write_glb(result.meshes, result.faces, attributes=annotated.attributes))


def made(store: IncidentStore, incident_id: str) -> bool:
    """Whether there are bodies, current or not, besides a preview."""
    return any((r := _get(store.get_bodies, incident_id, a)) is not None and not r.preview
               for a in ("hybrid", "appearance", "geometric"))


def _rest_parts(estimator, bodies):
    """The body model's vertex parts (its rest body), when it offers them."""
    find = getattr(estimator, "vertex_parts", None)
    if find is None or not bodies.people:
        return None
    return find(bodies.people[0].params)


def _frame_people(ctx, landmark_record, landmarks: dict[str, np.ndarray] | None = None) -> list[FramePerson]:
    """Every detected person of the frame (reconstructed or not): box, mask
    and 2D landmarks, for the summaries' occlusion and detector evidence."""
    if landmarks is None:
        landmarks = {}
        if landmark_record is not None:
            for lm in landmark_record.result.people:
                landmarks[lm.id] = np.array([(np.nan, np.nan, 0.0) if q is None else q for q in lm.points],
                                            np.float64)
    return [FramePerson(key=d.id, box=tuple(d.box.as_list()), mask=decode(d.mask) if d.mask is not None else None,
                        landmarks=landmarks.get(d.id)) for d in ctx.people]


def _hidden_helps(request: Request, store: IncidentStore, incident_id: str, ctx, wanted: set[str], estimator, settings, appearance,
                  landmark_model: str | None, progress: Progress | None = None) -> dict[str, Help]:
    """For whoever was put back from behind another player (``put_back``), what other
    frames show of them (``clear_frames``) and where they may be hidden. Empty, and
    nothing done, when there is nobody like that. What is missing (tracks, the video) is
    gone without."""
    hidden = [d for d in ctx.people if d.put_back is not None and d.id in wanted]
    if not hidden:
        return {}
    from backend.vision.pose.estimators import DEFAULT_MODEL

    from .body_sequences import _reader
    from .cached_models import key_of
    from .clear_frames import clear_moments, pack_known, read_moments, unpack_known
    from .stage_cache import source_version

    known: dict[str, Known] = {}
    try:
        on = {key: track for track, key in selection_api.tracks_of_people(ctx).items()}
        moments = clear_moments(store, incident_id, {d.id: on[d.id] for d in hidden if d.id in on}) if on else {}
        reader = pose = None
        for key, seen in moments.items():
            def make(seen=seen) -> Known | None:
                nonlocal reader, pose
                if reader is None:
                    pose = request.app.state.pose_landmarks.model(landmark_model or DEFAULT_MODEL)
                    pose.load()
                    reader = _reader(store, incident_id, getattr(request.app.state, "video_registry", None))
                if reader is None:
                    return None
                return known_from(read_moments(seen, reader, pose), estimator, settings, appearance,
                                  lambda n: progress("loading", n, len(seen)) if progress is not None else None)

            asked = key_of("known", getattr(estimator, "key", None), ctx.incident_id, landmark_model, settings, appearance,
                           [(m.frame_index, m.pts, m.detection.box.as_list(), m.ground.pitch_m, m.camera) for m in seen],
                           source_version(*FITTING_CODE)) if isinstance(estimator, CachedBodyModel) else None
            cache = request.app.state.bodies.cache
            found = cache.read("fit", asked, unpack_known) if asked is not None and cache.on else None
            if found is None and (found := make()) is not None and asked is not None and cache.on:
                cache.write("fit", asked, found, pack_known)
            if found is not None:
                known[key] = found
    except (GpuMemoryError, BodyModelUnavailable, JobCancelled):
        raise
    except Exception as exc:  # noqa: BLE001 - without them the frame itself is what there is
        log.warning("The clear frames of %s could not be used: %s", [d.id for d in hidden], exc)
    out = {}
    for d in hidden:
        masks = [decode(q.mask) for q in ctx.people if q.mask is not None and (q.id == d.id or q.box.y_max > d.box.y_max)]
        out[d.id] = Help(known.get(d.id), np.logical_or.reduce(masks) if masks else None)
    return out


def _temporal(request: Request, store: IncidentStore, incident_id: str, image, camera, inputs, estimator, grounds,
              settings, appearance, landmark_model, offsets_model, frames: int, progress: Progress | None = None,
              helps: dict[str, Help] | None = None):
    """Approach C over each person's neighbouring frames (``body_sequences``)."""
    from backend.vision.pose.estimators import DEFAULT_MODEL
    from backend.vision.reconstruction.temporal import TemporalSettings
    from backend.vision.reconstruction.temporal.frame import reconstruct as reconstruct_sequence

    from .body_sequences import neighbour_frames

    def load_pose():
        found = request.app.state.pose_landmarks.model(landmark_model or DEFAULT_MODEL)
        found.load()  # now: without it the frames are not used
        return found

    detection = getattr(request.app.state, "detection", None)
    detect = getattr(detection, "detect_image", None)
    # Those who are hidden here are hidden in the frames beside it too.
    seen = [p for p in inputs if p.key not in (helps or {})]
    neighbours, info, fi, ti = neighbour_frames(store, incident_id, camera, seen, frames, load_pose, detect,
                                                getattr(request.app.state, "video_registry", None))
    if not neighbours:
        # The incident frame alone: approach C as usual, saying why.
        result = reconstruct_hybrid(image, camera, inputs, estimator, grounds, settings, appearance, landmark_model,
                                    offsets_model, progress, helps=helps)
        return replace(result, bodies=result.bodies.model_copy(update={"sequence": info}))
    temporal = TemporalSettings(hybrid=replace(settings, uncertainty=False))

    def fit():
        return reconstruct_sequence(image, camera, inputs, estimator, grounds, fi, ti, neighbours, temporal, appearance,
                                    landmark_model, offsets_model, info, progress=progress, helps=helps)

    if not isinstance(estimator, CachedBodyModel):
        return fit()
    return cached_bodies(request.app.state.bodies.cache, (
        "temporal", estimator.key, image, camera, inputs, grounds, fi, ti, neighbours, temporal, appearance,
        landmark_model, offsets_model, info, helps or None), FITTING_CODE, HybridResult, fit)


def _appearance_inputs(ctx, scene, wanted: set[str], landmark_record) -> list[PersonInput]:
    """What the body model is given for each wanted person (approaches A and C)."""
    landmarks = {p.id: p for p in landmark_record.result.people} if landmark_record else {}
    ground = selection_api.grounds_of(ctx)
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
        # In the air: the selection has it from the person's track.
        airborne = (sp.airborne_height_m if sp.airborne else
                    g.airborne_height_m if g is not None and g.airborne else None)
        inputs.append(PersonInput(
            key=d.id, class_name=d.class_name, box=tuple(d.box.as_list()),
            mask=decode(d.mask) if d.mask is not None else None, landmarks=points,
            landmark_status=lm.association.status if lm is not None else None,
            anchor=GroundAnchor(tuple(sp.pitch_m), airborne), anchor_method=sp.method))
    return inputs


def _ground_evidence(ctx, scene, wanted: set[str]) -> dict:
    """Each wanted person's ground position with its spread (or the user's
    placement), as approaches B and C use it."""
    ground = selection_api.grounds_of(ctx)
    out = {}
    for d in ctx.people:
        if d.id not in wanted:
            continue
        sp = scene[d.id]
        g = ground.get(d.id)
        clicked = sp.method == "clicked"
        evidence = ground_evidence(None if clicked else g, sp.pitch_m,
                                   "clicked" if clicked else (None if g and not sp.airborne else sp.method))
        if evidence is not None and sp.airborne and sp.airborne_height_m is not None:
            # In the air, from the person's track (the selection's ground point is the track's).
            evidence = replace(evidence, airborne_height_m=sp.airborne_height_m, planted=(False, False))
        out[d.id] = evidence
    return out


def _make_room(request: Request, estimator) -> None:
    needs_room = getattr(estimator, "needs_room", None)
    if needs_room is not None and needs_room():
        released = release_others(request.app)
        if released:
            log.info("Released %s to make room for the body model.", ", ".join(released))


def _on_gpu(request: Request, service: BodyService, run, estimator=None):
    """``run()`` with the body model, once more after the other services
    let the GPU go if it did not fit; a 503 when the model cannot run. On a
    small GPU they let it go first: by now the people, the ball and the
    camera have been followed, and trying to fit beside their models takes
    longer than loading them again for the next incident. A model behind the
    cache may not have to load, and makes room only when it does."""
    try:
        with service.lock, exact_products():
            if isinstance(estimator, CachedBodyModel):
                estimator.before_load = lambda: _make_room(request, estimator)
            else:
                _make_room(request, estimator)
            try:
                return run()
            except GpuMemoryError as exc:
                # Other models of this server (detector, pose networks...) hold
                # the GPU: let them go and try once more.
                released = release_others(request.app)
                if not released:
                    raise
                log.warning("%s Released %s; trying again.", exc, ", ".join(released))
                try:
                    return run()
                except GpuMemoryError as again:
                    raise GpuMemoryError(f"{again} The other models of this server were released first "
                                         f"({', '.join(released)}). Restart the backend to free the GPU, "
                                         "or close other programs using it.") from None
    except BodyModelUnavailable as exc:
        raise HTTPException(status.HTTP_503_SERVICE_UNAVAILABLE, str(exc)) from None


def _geometric(store: IncidentStore, incident_id: str, ctx, camera, scene, wanted: set[str], landmark_record,
               settings: GeometricSettings, window: int, people: str, measured_proportions: bool = True,
               progress: Progress | None = None, cache: StageCache = NO_CACHE) -> BodyRecord:
    """Approach B: each wanted person's skeleton fitted over their window
    (``body_windows``), saved with its mannequin meshes."""
    landmarks: dict[str, np.ndarray] = {}
    loose: frozenset[int] = frozenset()
    landmark_model = None
    if landmark_record is not None:
        landmark_model = landmark_record.result.model.name
        for lm in landmark_record.result.people:
            landmarks[lm.id] = np.array([(np.nan, np.nan, 0.0) if q is None else q for q in lm.points], np.float64)
    elif ctx.ground is not None and ctx.ground.result.poses:
        # No 2D landmarks of these detections: the ground positions' own keypoints.
        landmark_model = ctx.ground.result.pose_model.architecture
        loose = _LOOSE_SYNTHPOSE
        for pp in ctx.ground.result.poses:
            landmarks[pp.id] = to_landmarks(np.asarray(pp.points, np.float64)[None], "synthpose52")[0][0]
    evidence = _ground_evidence(ctx, scene, wanted)
    entries = [PersonEntry(key=d.id, class_name=d.class_name, box=tuple(d.box.as_list()),
                           landmarks=landmarks.get(d.id), ground=evidence[d.id])
               for d in ctx.people if d.id in wanted]
    sources = TrackSources(tracks=_get(store.get_player_tracks, incident_id),
                           poses=_get(store.get_track_poses, incident_id),
                           camera=_get(store.get_camera_track, incident_id),
                           positions=_get(store.get_track_positions, incident_id))
    windows, info, notes = build_windows(entries, camera, window, sources, loose,
                                         (ctx.calibration.homography_pitch_to_image, ctx.calibration.lens_k))
    # Bone proportions measured for this 2D model's keypoints, if there are.
    measured = load_proportions(landmark_model) if measured_proportions else None
    if measured and settings.proportions is None:
        settings = replace(settings, proportions=measured)
    proportions_model = landmark_model if measured else None
    result = cached_bodies(
        cache, ("geometric", windows, ctx.width, ctx.height, settings, window, info, landmark_model, notes,
                proportions_model), FITTING_CODE, GeometricResult,
        lambda: reconstruct_geometric(windows, ctx.width, ctx.height, settings, window, info, landmark_model, notes,
                                      proportions_model=proportions_model, progress=progress))
    annotated = annotate(result.bodies, result.meshes, camera, _frame_people(ctx, None, landmarks),
                         mannequin.vertex_parts())
    record = BodyRecord(
        incident_id=incident_id, created_at=now_utc(), detections_created_at=ctx.detections.created_at,
        detections_corrected_at=ctx.detections.corrected_at, pixel_sha256=ctx.detections.frame.pixel_sha256,
        calibration_updated_at=ctx.calibration.updated_at,
        landmarks_created_at=landmark_record.created_at if landmark_record else None,
        ground_positions_created_at=ctx.ground.created_at if ctx.ground is not None else None,
        tracks_created_at=sources.tracks.created_at if info.used else None,
        camera_track_created_at=sources.camera.created_at if info.used else None,
        people=people, result=annotated.bodies)
    return store.save_bodies(record, write_glb(result.meshes, result.faces, attributes=annotated.attributes))

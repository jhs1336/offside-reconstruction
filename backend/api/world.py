"""World scene routes: the incident's people, bodies, ball and camera in the
one world frame of the 3D scene (``backend.vision.world``).

- ``GET /api/incidents/{id}/world`` builds the scene from the saved inputs
  as they are now (like the selection, it is never stale): the offside
  selection's people and ball, the calibration's camera and, with
  ``approach`` (``appearance``, ``geometric``, ``hybrid``), that
  reconstruction's bodies when they are of the current detections and
  calibration. ``align`` (``image`` or ``ground``) says whether a body
  keeps the place its reconstruction gave it or is moved onto its ground
  position. Each object says where it was seen, the frame its estimate
  was in, how it was taken into the world, its root against its pitch
  position, the corrections made, and its final world coordinates.
- ``POST`` on the same path builds it and stores it (``world.json``), so
  later steps work from fixed coordinates; ``GET .../world/stored``
  returns the stored one.

With a full camera, both carry the scene's **reprojection check**
(``backend.vision.world.reprojection``): every person and the ball drawn
back through the recording camera, where the scene put them, against the
frame's 2D landmarks (``pose_landmarks.json`` when current, else the
ground positions' keypoints), detection boxes and masks, the ball's
detection, and the hand-labelled landmarks (``data/labels/pose``) of the
people that have them.
"""

from __future__ import annotations

import numpy as np
from fastapi import APIRouter, HTTPException, Request, status

from backend.vision.detection.masks import decode
from backend.vision.pose import labels as pose_labels
from backend.vision.pose.landmarks import INDEX, LANDMARKS, to_landmarks
from backend.vision.reconstruction.glb import read_glb
from backend.vision.reconstruction.models import Approach
from backend.vision.world.models import AlignMode, SceneReprojection, WorldScene
from backend.vision.world.reprojection import FitScores, MeshInput, Observed, reproject_scene
from backend.vision.world.scene import build_scene

from . import selection as selection_api
from .bodies import _stale_reason
from .scene_models import AUTO_APPROACHES, SceneApproach
from .incident_store import IncidentNotFoundError, IncidentStore, now_utc
from .pose_landmarks import is_current as landmarks_current
from .world_models import WorldInputs, WorldRecord, WorldStatus

#: A hand-labelled person is the detection whose box overlaps their
#: labelled box by this much (intersection over union): the labels keep the
#: box they were drawn with, and detection may have run again since.
LABEL_MATCH_IOU = 0.5
#: The meshes' silhouette overlaps, by mesh file, detections, calibration,
#: person and offset: drawing them is most of the check's time, and the
#: scene is built again on every change of the selection.
_SILHOUETTES: dict[tuple, float | None] = {}
_SILHOUETTES_MAX = 2000

router = APIRouter(tags=["world"])


def _store(request: Request) -> IncidentStore:
    return request.app.state.incident_store


def _get(read, *args):
    try:
        return read(*args)
    except (IncidentNotFoundError, ValueError):
        return None


def _build(store: IncidentStore, incident_id: str, approach: Approach | None, align: AlignMode) -> WorldStatus:
    ctx = selection_api._context(store, incident_id)
    if isinstance(ctx, str):
        return WorldStatus(state="unavailable", reason=ctx)
    return assemble(store, incident_id, ctx, approach, align)[0]


def assemble(store: IncidentStore, incident_id: str, ctx: selection_api.Context, approach: Approach | None,
             align: AlignMode):
    """The world scene of a ready selection context, with the selection it
    was built from and the body record used (``None``: none)."""
    scene, sel, record = place(store, incident_id, ctx, approach, align)
    reprojection = _reprojection(store, incident_id, ctx, sel.selection, scene, record)
    inputs = WorldInputs(selection=sel.inputs, selection_corrected_at=sel.corrected_at, approach=approach,
                         bodies_created_at=record.created_at if record is not None else None, align=align)
    stored = _get(store.get_world, incident_id)
    return WorldStatus(state="ready", inputs=inputs, scene=scene, reprojection=reprojection,
                       stored_at=stored.created_at if stored is not None else None,
                       stored_current=None if stored is None else stored.inputs == inputs), sel, record


def current_approaches(store: IncidentStore, incident_id: str, ctx: selection_api.Context) -> list[Approach]:
    """The reconstructions of the current detections and calibration, the
    one the system would take first."""
    records = {a: _get(store.get_bodies, incident_id, a) for a in AUTO_APPROACHES}
    return [a for a, r in records.items() if r is not None and _stale_reason(r, ctx) is None]


def choose_approach(store: IncidentStore, incident_id: str, ctx: selection_api.Context,
                    requested: SceneApproach) -> Approach | None:
    """The reconstruction to use: the one asked for; with ``auto`` the one
    the user measures offside on, while it is current, else the first
    current one (``None``: none)."""
    if requested == "none":
        return None
    if requested != "auto":
        return requested
    chosen = ctx.record.bodies
    if chosen == "none":
        return None
    current = current_approaches(store, incident_id, ctx)
    return chosen if chosen in current else next(iter(current), None)


def place(store: IncidentStore, incident_id: str, ctx: selection_api.Context, approach: Approach | None,
          align: AlignMode):
    """The world scene alone, without the reprojection check, with its
    selection and the body record used."""
    sel = selection_api._status(ctx)
    warnings: list[str] = []
    record = None
    if approach is not None:
        record = _get(store.get_bodies, incident_id, approach)
        if record is None:
            warnings.append(f"No {approach} bodies yet: the people stand at their ground positions.")
        elif (reason := _stale_reason(record, ctx)) is not None:
            warnings.append(f"The {approach} bodies were left out: {reason}")
            record = None
    scene = build_scene(sel.selection, ctx.projector, record.result if record is not None else None, align, warnings)
    return scene, sel, record


# --- the reprojection check ------------------------------------------------------


def _iou(a, b) -> float:
    w = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    h = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = w * h
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union > 0 else 0.0


def _landmarks(store: IncidentStore, incident_id: str, ctx) -> tuple[dict[str, np.ndarray], str | None, str | None]:
    """Canonical 2D landmarks of the current detections by ID, their model
    and source: the incident frame's 2D landmarks when current, else the
    ground positions' own keypoints."""
    record = _get(store.get_pose_landmarks, incident_id)
    if record is not None and landmarks_current(record, ctx.detections):
        return ({p.id: np.array([(np.nan, np.nan, 0.0) if q is None else q for q in p.points], np.float64)
                 for p in record.result.people}, record.result.model.name, "pose_landmarks")
    if ctx.ground is not None and ctx.ground.result.poses:
        return ({p.id: to_landmarks(np.asarray(p.points, np.float64)[None], "synthpose52")[0][0]
                 for p in ctx.ground.result.poses}, ctx.ground.result.pose_model.architecture, "ground_positions")
    return {}, None, None


def hand_labels(incident_id: str, boxes: dict[str, tuple], root=None) -> dict[str, tuple[str, np.ndarray]]:
    """The finished hand labels of this incident's people (``pose.labels``),
    by the key of the detection their labelled box matches."""
    root = root if root is not None else pose_labels.DEFAULT_ROOT
    try:
        sample = pose_labels.load_sample(root)
        if sample is None:
            return {}
        labelled = pose_labels.all_labels(root)
    except (OSError, ValueError):
        return {}
    out: dict[str, tuple[str, np.ndarray]] = {}
    for task in sample.tasks:
        lab = labelled.get(task.id)
        if task.incident_id != incident_id or lab is None or lab.status != "done":
            continue
        best = max(boxes.items(), key=lambda kv: _iou(task.box, kv[1]), default=None)
        if best is None or _iou(task.box, best[1]) < LABEL_MATCH_IOU:
            continue
        points = np.full((len(LANDMARKS), 3), np.nan)
        for q in lab.points:
            points[INDEX[q.name]] = (q.u, q.v, 1.0 if q.visible else 0.0)
        out[best[0]] = (task.id, points)
    return out


def _meshes(store: IncidentStore, incident_id: str, approach: str) -> tuple[MeshInput, tuple] | None:
    """The bodies' meshes, and what names their file's version."""
    try:
        path = store.bodies_mesh_path(incident_id, approach)
        stat = path.stat()
        _, vertices, faces = read_glb(path.read_bytes())
    except (OSError, ValueError, IncidentNotFoundError):
        return None
    return MeshInput(vertices=vertices, faces=faces.astype(np.int64)), (str(path), stat.st_mtime_ns, stat.st_size)


def _reprojection(store: IncidentStore, incident_id: str, ctx, selection, scene: WorldScene,
                  record) -> SceneReprojection | None:
    """The scene drawn back into the frame (``None``: no full camera)."""
    camera = ctx.projector.camera
    if camera is None:
        return None
    landmarks, model, source = _landmarks(store, incident_id, ctx)
    boxes = {d.id: tuple(d.box.as_list()) for d in ctx.people}
    labels = hand_labels(incident_id, boxes)
    meshes, version, fits = None, (), {}
    if record is not None and scene.approach is not None:
        loaded = _meshes(store, incident_id, scene.approach)
        if loaded is not None:
            meshes, version = loaded
        for p in record.result.people:
            rep = getattr(p, "reprojection", None)
            fits[p.key] = FitScores(median_px=rep.median_px if rep is not None else None,
                                    silhouette_iou=getattr(p, "silhouette_iou", None))
    detections = ctx.detections
    key = (*version, detections.created_at, detections.corrected_at, ctx.calibration.updated_at)
    # Masks are needed only to draw meshes not drawn yet (with everyone's, for the occluders).
    drawn = all((*key, o.key, o.body.scene_offset_m) in _SILHOUETTES for o in scene.objects if o.body is not None)
    masks = meshes is not None and not drawn
    observed = {d.id: Observed(box=boxes[d.id], landmarks=landmarks.get(d.id), mask=_decode(d) if masks else None,
                               labels=labels.get(d.id)) for d in ctx.people}
    if len(_SILHOUETTES) > _SILHOUETTES_MAX:
        _SILHOUETTES.clear()
    ball = selection.ball
    return reproject_scene(scene, camera, observed, meshes, fits, ball_image=ball.image if ball else None,
                           ball_diameter_px=ball.size_px if ball else None, landmark_model=model,
                           landmark_source=source, cache=_SILHOUETTES, cache_key=key)


def _decode(d):
    if d.mask is None:
        return None
    try:
        return decode(d.mask)
    except ValueError:
        return None


@router.get("/api/incidents/{incident_id}/world")
def world(incident_id: str, request: Request, approach: Approach | None = None,
          align: AlignMode = "image") -> WorldStatus:
    return _build(_store(request), incident_id, approach, align)


@router.post("/api/incidents/{incident_id}/world")
def store_world(incident_id: str, request: Request, approach: Approach | None = None,
                align: AlignMode = "image") -> WorldRecord:
    store = _store(request)
    built = _build(store, incident_id, approach, align)
    if built.state != "ready":
        raise HTTPException(status.HTTP_409_CONFLICT, built.reason)
    return store.save_world(WorldRecord(incident_id=incident_id, created_at=now_utc(), inputs=built.inputs,
                                        scene=built.scene, reprojection=built.reprojection))


@router.get("/api/incidents/{incident_id}/world/stored")
def stored_world(incident_id: str, request: Request) -> WorldRecord:
    store = _store(request)
    try:
        store.get(incident_id)
    except IncidentNotFoundError:
        raise HTTPException(status.HTTP_404_NOT_FOUND, "Unknown incident id.") from None
    record = _get(store.get_world, incident_id)
    if record is None:
        raise HTTPException(status.HTTP_404_NOT_FOUND, "No world scene stored for this incident.")
    return record

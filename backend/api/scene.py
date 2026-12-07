"""Final scene routes: the incident's reconstruction as one document the 3D
viewer loads (``scene_models.FinalScene``).

- ``GET /api/incidents/{id}/scene`` builds it from the saved inputs as they
  are now: the world scene (``world.assemble``) with the selection it was
  made from, the bodies' meshes, what each part came from
  (``components``) and what does not fit (``checks``,
  ``backend.vision.world.coherence``). ``approach=auto`` (the default)
  takes the first current reconstruction of hybrid, appearance and
  geometric; ``none`` draws no bodies.
- ``POST`` on the same path builds and stores it (``scene.json``) with a
  copy of its meshes (``scene_bodies.glb``), so the stored scene stays as
  it was when the bodies are made again; ``GET .../scene/stored`` and
  ``.../scene/stored/bodies.glb`` return them.
- ``GET /api/scenes`` lists the incidents with what each has towards a scene.
"""

from __future__ import annotations

from collections import Counter
from datetime import datetime, timezone

from fastapi import APIRouter, HTTPException, Request, status
from fastapi.responses import FileResponse

from backend.vision.reconstruction.models import Approach
from backend.vision.world.coherence import check_scene
from backend.vision.world.models import AlignMode, WorldScene

from . import selection as selection_api
from .bodies import _stale_reason
from .incident_models import IncidentRecord
from .incident_store import (
    BALL_TRACK_NAME, BODIES_NAME, CALIBRATION_NAME, CAMERA_TRACK_NAME, DETECTIONS_NAME, PLAYER_TRACKS_NAME,
    SCENE_NAME, IncidentNotFoundError, IncidentStore, now_utc,
)
from .scene_models import (
    AUTO_APPROACHES, FinalScene, FinalSceneRecord, FinalSceneStatus, SceneApproach, SceneBodies, SceneComponent,
    SceneIncident, SceneListEntry,
)
from .world import assemble

router = APIRouter(tags=["scene"])

APPROACHES: tuple[Approach, ...] = ("appearance", "geometric", "hybrid")
COMPONENT_LABEL = {
    "frame": "Analysis frame",
    "calibration": "Pitch calibration",
    "camera": "Camera model",
    "detections": "Detected players",
    "tracking": "Tracked players",
    "bodies": "Body models",
    "ball": "Ball",
    "goals": "Goals",
    "offside_reference": "Offside reference",
}


def _store(request: Request) -> IncidentStore:
    return request.app.state.incident_store


def _get(read, *args):
    try:
        return read(*args)
    except (IncidentNotFoundError, ValueError):
        return None


def _incident(store: IncidentStore, incident_id: str) -> IncidentRecord:
    try:
        return store.get(incident_id)
    except IncidentNotFoundError:
        raise HTTPException(status.HTTP_404_NOT_FOUND, "Unknown incident id.") from None


def _approach(store: IncidentStore, incident_id: str, ctx, requested: SceneApproach) -> Approach | None:
    """The reconstruction to draw: the one asked for, or with ``auto`` the
    first current one (``None``: none)."""
    if requested == "none":
        return None
    if requested != "auto":
        return requested
    for approach in AUTO_APPROACHES:
        record = _get(store.get_bodies, incident_id, approach)
        if record is not None and _stale_reason(record, ctx) is None:
            return approach
    return None


def _component(name: str, state: str, detail: str) -> SceneComponent:
    return SceneComponent(name=name, label=COMPONENT_LABEL[name], state=state, detail=detail)


def _plural(n: int, word: str, many: str | None = None) -> str:
    return f"{n} {word if n == 1 else many or word + 's'}"


#: How the ball's height was read, in words (``BallReconstruction.method``,
#: else the world object's ``method`` without a full camera).
BALL_METHOD = {
    "ground_plane": "on the pitch where its ray meets it",
    "trajectory": "its path through the neighbouring frames",
    "contact": "the player it touches",
    "manual": "the height you gave",
    "manual_point_under": "the point you clicked under it",
    "ray_at_height": "its ray at its height",
}


def _components(incident: IncidentRecord, ctx, selection, world: WorldScene, requested: SceneApproach,
                approach: Approach | None) -> list[SceneComponent]:
    out = []
    t = incident.timing
    how = ("chosen from a touch the pass scan found" if incident.selection_method == "automatic_candidate_confirmed"
           else "chosen by hand")
    out.append(_component("frame", "ok", f"Frame {t.frame_index} at {t.time_s:.2f} s of {incident.video.file_name}, "
                                         f"{how}."))
    if world.projection == "camera":
        out.append(_component("calibration", "ok", "A full camera: positions and heights through its rays."))
    else:
        out.append(_component("calibration", "partial", "Only the ground homography: people stand at their ground "
                                                        "positions, heights are approximate and there are no bodies."))
    camera = world.camera
    if camera is None:
        out.append(_component("camera", "missing", "No full camera: the recording camera cannot be drawn or looked "
                                                   "through."))
    else:
        x, y, z = camera.position_m
        lens = f", lens k {camera.lens_k:.3g}" if camera.lens_k else ""
        out.append(_component("camera", "ok", f"{y:.1f} m up at x {x:.1f}, z {z:.1f} m; focal length "
                                              f"{camera.focal_px:.0f} px ({camera.fov_deg[0]:.1f}° across){lens}."))
    people = selection.people
    classes = Counter(p.class_name for p in people)
    teamed = sum(p.team is not None for p in people)
    counts = ", ".join(_plural(n, c) for c, n in sorted(classes.items()))
    if ctx.teams is None:
        out.append(_component("detections", "partial", f"{counts or 'nobody'}; no teams classified (one colour)."))
    else:
        out.append(_component("detections", "ok", f"{counts or 'nobody'}; {teamed} in a team."))
    if ctx.player_tracks is not None and ctx.track_positions is not None:
        tracks = len({o.track_id for o in ctx.player_tracks.result.observations})
        airborne = sum(1 for p in people if p.airborne)
        out.append(_component("tracking", "ok", f"{_plural(tracks, 'track')} around the incident with ground "
                                                f"positions: {airborne} in the air at this frame."))
    else:
        why = ctx.track_note or (ctx.track_warnings[0] if ctx.track_warnings else
                                 "No player tracks of this shot: nobody is known to be in the air.")
        out.append(_component("tracking", "missing" if ctx.camera_track is None else "partial", why))
    with_body = sum(1 for o in world.objects if o.body is not None)
    if approach is None or world.approach is None:
        why = ("None asked for." if requested == "none" else
               next((w for w in world.warnings if "bodies" in w), "No current body reconstruction."))
        out.append(_component("bodies", "missing", f"{why} People are drawn as simple figures."))
    else:
        roles = {m.key for m in selection.members if m.role is not None}
        missing_roles = [k for k in roles if (o := world.object(k)) is None or o.body is None]
        detail = f"{approach}: {with_body} of {_plural(len(people), 'person', 'people')} have a body"
        if missing_roles:
            out.append(_component("bodies", "partial", f"{detail}; no body for {', '.join(sorted(missing_roles))}."))
        else:
            out.append(_component("bodies", "ok", f"{detail}."))
    ball = world.object("ball")
    if ball is None:
        out.append(_component("ball", "missing", "No ball in the frame: put it (Offside selection)."))
    else:
        reading = ball.ball
        state = reading.state if reading is not None else "ground"
        where = {"ground": "on the ground", "airborne": f"in the air, {ball.height_m:.2f} m up",
                 "unknown": f"at {ball.height_m:.2f} m (on the ground or in the air: unclear)"}[state]
        method = reading.method if reading is not None else ball.method
        path = " (its path drawn)" if reading is not None and reading.trajectory is not None else ""
        out.append(_component("ball", "partial" if state == "unknown" else "ok",
                              f"{where}: read from {BALL_METHOD.get(method, method)}{path}."))
    out.append(_component("goals", "ok" if len(world.goals) == 2 else "missing",
                          "Both goals, from the pitch's dimensions." if len(world.goals) == 2 else "No goals."))
    line, attack = selection.line, selection.attack
    if line is None:
        out.append(_component("offside_reference", "missing", "Choose the attacking team and direction (Offside "
                                                              "selection) for a reference line."))
    else:
        by = {"ball": "the ball", "only_opponent": f"the only opponent in view ({line.key}), by their feet",
              "second_last_opponent": f"the second-last opponent ({line.key}), by their feet"}[line.by]
        out.append(_component("offside_reference", "ok", f"At x {line.x_m:.2f} m: {by}; attacking "
                                                         f"the {attack.direction} goal. A reference, not the "
                                                         "offside decision."))
    return out


def _build(store: IncidentStore, incident_id: str, requested: SceneApproach, align: AlignMode) -> FinalSceneStatus:
    incident = _incident(store, incident_id)
    ctx = selection_api._context(store, incident_id)
    if isinstance(ctx, str):
        return FinalSceneStatus(state="unavailable", reason=ctx, requested=requested)
    approach = _approach(store, incident_id, ctx, requested)
    world, sel, record = assemble(store, incident_id, ctx, approach, align)
    scene = world.scene
    bodies = None
    if record is not None and scene.approach is not None:
        version = record.created_at.isoformat()
        bodies = SceneBodies(approach=scene.approach, created_at=record.created_at,
                             mesh_url=f"/api/incidents/{incident_id}/bodies/{scene.approach}.glb?v={version}",
                             count=sum(1 for o in scene.objects if o.body is not None))
    t, frame = incident.timing, incident.frame_image
    final = FinalScene(
        incident=SceneIncident(id=incident_id, video_file_name=incident.video.file_name, frame_index=t.frame_index,
                               time_s=t.time_s, frame_width=frame.width, frame_height=frame.height,
                               selection_method=incident.selection_method),
        frame_url=f"/api/incidents/{incident_id}/frame", inputs=world.inputs, selection=sel.selection, world=scene,
        reprojection=world.reprojection, bodies=bodies,
        components=_components(incident, ctx, sel.selection, scene, requested, approach),
        checks=check_scene(scene, world.reprojection))
    stored = _get(store.get_final_scene, incident_id)
    return FinalSceneStatus(state="ready", requested=requested, scene=final,
                            stored_at=stored.created_at if stored is not None else None,
                            stored_current=None if stored is None else stored.scene.inputs == final.inputs)


@router.get("/api/incidents/{incident_id}/scene")
def final_scene(incident_id: str, request: Request, approach: SceneApproach = "auto",
                align: AlignMode = "image") -> FinalSceneStatus:
    return _build(_store(request), incident_id, approach, align)


@router.post("/api/incidents/{incident_id}/scene")
def store_final_scene(incident_id: str, request: Request, approach: SceneApproach = "auto",
                      align: AlignMode = "image") -> FinalSceneRecord:
    store = _store(request)
    built = _build(store, incident_id, approach, align)
    if built.state != "ready":
        raise HTTPException(status.HTTP_409_CONFLICT, built.reason)
    try:
        return store_final_scene_record(store, incident_id, built.scene)
    except (OSError, IncidentNotFoundError):
        raise HTTPException(status.HTTP_409_CONFLICT, "The bodies' meshes are missing: reconstruct them "
                                                      "again.") from None


def store_final_scene_record(store: IncidentStore, incident_id: str, scene: FinalScene) -> FinalSceneRecord:
    """Store a built scene with its own copy of its bodies' meshes, its
    ``mesh_url`` pointing at the copy."""
    created = now_utc()
    meshes = None
    if scene.bodies is not None:
        meshes = store.bodies_mesh_path(incident_id, scene.bodies.approach).read_bytes()
        url = f"/api/incidents/{incident_id}/scene/stored/bodies.glb?v={created.isoformat()}"
        scene = scene.model_copy(update={"bodies": scene.bodies.model_copy(update={"mesh_url": url})})
    record = FinalSceneRecord(incident_id=incident_id, created_at=created, scene=scene)
    return store.save_final_scene(record, meshes)


@router.get("/api/incidents/{incident_id}/scene/stored")
def stored_final_scene(incident_id: str, request: Request) -> FinalSceneRecord:
    store = _store(request)
    _incident(store, incident_id)
    record = _get(store.get_final_scene, incident_id)
    if record is None:
        raise HTTPException(status.HTTP_404_NOT_FOUND, "No final scene stored for this incident.")
    return record


@router.get("/api/incidents/{incident_id}/scene/stored/bodies.glb")
def stored_scene_meshes(incident_id: str, request: Request) -> FileResponse:
    try:
        path = _store(request).final_scene_mesh_path(incident_id)
    except IncidentNotFoundError:
        raise HTTPException(status.HTTP_404_NOT_FOUND, "The stored scene has no body meshes.") from None
    return FileResponse(path, media_type="model/gltf-binary", headers={"Cache-Control": "no-cache"})


@router.get("/api/scenes")
def scenes(request: Request) -> list[SceneListEntry]:
    """Every incident, newest first, with the files it has towards a scene
    (whether they are current is for ``GET .../scene`` to say)."""
    store = _store(request)
    out = []
    for s in store.list():
        folder = store._folder(s.id)
        has = lambda name: (folder / name).is_file()  # noqa: E731
        scene = folder / SCENE_NAME
        stored = (datetime.fromtimestamp(scene.stat().st_mtime, tz=timezone.utc) if scene.is_file() else None)
        out.append(SceneListEntry(
            id=s.id, file_name=s.file_name, time_s=s.time_s, frame_index=s.frame_index,
            calibration=has(CALIBRATION_NAME), detections=has(DETECTIONS_NAME), camera_track=has(CAMERA_TRACK_NAME),
            player_tracks=has(PLAYER_TRACKS_NAME), ball_track=has(BALL_TRACK_NAME),
            bodies=[a for a in APPROACHES if has(BODIES_NAME.format(approach=a))], stored_at=stored))
    return out

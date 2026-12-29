"""Which models made what an incident has, and whether they are still the ones
in use: what to make again after a model was trained again.

A record says which model had a part in it: the file of its weights and a hash
of it, in its result or, where that does not say, beside it (``models``).
Records from before ``models`` was kept do not say it of those trained here
for the painted lines, the ball and people's looks.

| Stage | Models |
|---|---|
| ``pitch`` (when automatic), ``camera`` | the painted lines |
| ``people`` | people, and their outlines |
| ``feet`` | keypoints |
| ``tracks`` | people, their looks, keypoints |
| ``ball`` | the ball |
| ``landmarks`` | landmarks |
| ``bodies`` | the body model |

``now`` says which there are now. A backend goes on with the weights it began
with, and so does this: after training a model again, restart it.
"""

from __future__ import annotations

import json
import logging
from collections.abc import Mapping, Sequence
from functools import lru_cache
from pathlib import Path
from typing import Any, Literal

from fastapi import APIRouter, Request
from pydantic import BaseModel, ConfigDict

from .incident_store import (
    BALL_TRACK_NAME,
    BODIES_NAME,
    CALIBRATION_NAME,
    CAMERA_TRACK_NAME,
    DETECTIONS_NAME,
    GROUND_POSITIONS_NAME,
    PLAYER_TRACKS_NAME,
    POSE_LANDMARKS_NAME,
    TRACK_POSES_NAME,
    IncidentStore,
)
from .model_use import ModelPart, ModelUse
from .stage_cache import NO_CACHE, StageCache, digest, file_version, pack, unpack

router = APIRouter(tags=["models"])
log = logging.getLogger(__name__)

#: ``replaced``: made by a model that is not the one in use any more.
#: ``unknown``: which version made it was not written down.
ModelsState = Literal["current", "replaced", "unknown"]
#: Published models, whose name says which weights they are. The others are
#: trained here, and again under the same name.
PUBLISHED: frozenset[ModelPart] = frozenset({"outlines", "keypoints", "landmarks", "body"})
#: Which file of an incident each stage's models are read from.
FILES: dict[str, tuple[str, ...]] = {
    "pitch": (CALIBRATION_NAME,), "people": (DETECTIONS_NAME,), "feet": (GROUND_POSITIONS_NAME,),
    "camera": (CAMERA_TRACK_NAME,), "tracks": (PLAYER_TRACKS_NAME, TRACK_POSES_NAME), "ball": (BALL_TRACK_NAME,),
    "landmarks": (POSE_LANDMARKS_NAME,),
    "bodies": tuple(BODIES_NAME.format(approach=a) for a in ("hybrid", "appearance", "geometric")),
}


# --- which there are now -----------------------------------------------------------------


@lru_cache(maxsize=64)
def _hash(path: Path) -> str | None:
    """As the file was when first asked about: what is loaded stays loaded."""
    from backend.vision.detection.detector import file_sha256

    try:
        return file_sha256(path)
    except OSError:
        return None


def _file(part: ModelPart, path: Path | str) -> ModelUse:
    return ModelUse(part=part, weights=Path(path).name, version=_hash(Path(path)))


def of_people(settings) -> list[ModelUse]:
    """Of an RF-DETR detector with these settings. Without weights of its
    own a network has the package's, whose file has a name of theirs."""
    used = [("people", settings.detection), ("outlines", settings.segmentation if settings.masks else None)]
    return [_file(part, spec.weights) if spec.weights is not None else ModelUse(part=part, weights="")
            for part, spec in used if spec is not None]


def of_keypoints(network) -> list[ModelUse]:
    """Of a ground-position network."""
    from backend.vision.ground_positions.pose import PoseSettings
    from backend.vision.pose.estimators import MODELS

    spec = MODELS.get(network.name)
    simcc = spec is not None and spec.family == "simcc"
    return [ModelUse(part="keypoints", weights=spec.weights if simcc else PoseSettings().repo)]


def of_landmarks(name: str) -> list[ModelUse]:
    from backend.vision.pose.estimators import MODELS

    return [ModelUse(part="landmarks", weights=MODELS[name].weights)]


def of_lines(checkpoint: Path) -> list[ModelUse]:
    return [_file("lines", checkpoint)]


def of_looks(head: Path) -> list[ModelUse]:
    """Of the appearance embedder: the part of it that is trained here."""
    return [_file("looks", head)]


def of_ball(detector) -> list[ModelUse]:
    """Of a loaded ball detector."""
    weights = getattr(detector, "checkpoint", None) or getattr(getattr(detector, "settings", None), "weights", None)
    return [_file("ball", weights)] if weights else []


def of_body(variant: str) -> list[ModelUse]:
    from backend.vision.reconstruction.sam3d import VARIANTS

    return [ModelUse(part="body", weights=VARIANTS[variant])] if variant in VARIANTS else []


def ball_installed() -> list[ModelUse]:
    """Of the ball detector that would be loaded."""
    from backend.vision.ball.heatmap import DEFAULT_CHECKPOINT
    from backend.vision.detection.detector import role_checkpoint

    path = DEFAULT_CHECKPOINT if DEFAULT_CHECKPOINT.is_file() else role_checkpoint()
    return [_file("ball", path)] if path is not None else []


def now(state) -> dict[str, list[ModelUse]]:
    """The models in use, by stage; none for a service that has another put
    in its place. Each file is read once, a second for all of them."""
    from backend.vision.pose.estimators import DEFAULT_MODEL
    from backend.vision.reconstruction.sam3d import DEFAULT_VARIANT

    def of(service: str) -> list[ModelUse]:
        return getattr(getattr(state, service, None), "models", list)()

    lines, keypoints = of("automatic_calibration"), of("poses")
    return {"pitch": lines, "camera": lines, "people": of("detection"), "feet": keypoints,
            "tracks": [*of("player_tracking"), *keypoints], "ball": of("ball_tracking"),
            "landmarks": of_landmarks(DEFAULT_MODEL), "bodies": of_body(DEFAULT_VARIANT)}


# --- which made what there is ---------------------------------------------------------------


def _told(stage: str, files: Sequence[Mapping[str, Any] | None]) -> list[ModelUse] | None:
    """What a stage's record says of its models. ``None``: nothing was made.
    Empty: made without one."""
    record = next((f for f in files if f is not None), None)
    if record is None:
        return None
    beside = None if record.get("models") is None else [ModelUse.model_validate(m) for m in record["models"]]
    result = record.get("result") or {}
    if stage == "pitch":
        if record.get("method") != "automatic":
            return []
        return beside or [ModelUse(part="lines", weights=(record.get("automatic") or {}).get("model") or "")]
    if stage == "camera":
        return beside or [ModelUse(part="lines", weights="")]
    if stage in ("people", "tracks"):
        out = [ModelUse(part="people" if m["role"] == "detection" else "outlines", weights=m["weights"],
                        version=m.get("weights_sha256")) for m in (result.get("detector") or {}).get("models", [])]
        if stage == "tracks":
            if beside is not None:
                out += beside
            elif (result.get("tracker") or {}).get("refine") is not None:
                out.append(ModelUse(part="looks", weights=""))
            poses = files[1]
            if poses is not None:
                out.append(ModelUse(part="keypoints", weights=poses["pose_model"]["weights"]))
        return out
    if stage == "feet":
        return [ModelUse(part="keypoints", weights=result["pose_model"]["weights"])]
    if stage == "ball":
        return beside or [ModelUse(part="ball", weights=result["detector"].get("weights") or "")]
    model = result.get("model") or {}
    if stage == "landmarks":
        return [ModelUse(part="landmarks", weights=model["weights"])]
    return [ModelUse(part="body", weights=model["weights"])] if model.get("weights") else []


def _said(path: Path, cache: StageCache) -> dict | None:
    """The little of a record that says which models made it. Some records
    are megabytes, so it is kept."""
    def read() -> dict:
        data = json.loads(path.read_text(encoding="utf-8"))
        result = data.get("result") or {}
        return {"models": data.get("models"), "method": data.get("method"), "preview": data.get("preview", False),
                "automatic": {"model": (data.get("automatic") or {}).get("model")}, "pose_model": data.get("pose_model"),
                "result": {k: result.get(k) for k in ("detector", "tracker", "pose_model", "model")}}

    version = file_version(path)
    if version is None:
        return None
    try:
        return cache.through("models", digest("models", str(path), version), read, pack, lambda data: unpack(data)[0])
    except (OSError, ValueError):
        return None


def made_with(store: IncidentStore, incident_id: str, approach: str | None = None,
              cache: StageCache = NO_CACHE) -> dict[str, list[ModelUse]]:
    """The models behind each stage that has been made. ``approach``: the
    bodies in use (``None``: the best there are)."""
    folder, out = store._folder(incident_id), {}
    for stage, names in FILES.items():
        if stage == "bodies" and approach is not None:
            names = (BODIES_NAME.format(approach=approach),)
        try:
            said = [_said(folder / name, cache) for name in names]
            # A preview is not made again: the bodies take its place.
            told = _told(stage, [None if r is not None and r.get("preview") else r for r in said])
        except (KeyError, TypeError, ValueError) as exc:
            log.warning("Which models made the %s of %s could not be read: %s", stage, incident_id, exc)
            continue
        if told is not None:
            out[stage] = told
    return out


def compare(made: Sequence[ModelUse], there: Sequence[ModelUse]) -> ModelsState | None:
    """``None``: no model made it, or there is none now to compare it with."""
    if not made or not there:
        return None
    use = {m.part: m for m in there}
    unknown = False
    for m in made:
        n = use.get(m.part)
        if n is None or (m.weights and n.weights and m.weights != n.weights):
            return "replaced"
        if m.version is not None and n.version is not None:
            if m.version != n.version:
                return "replaced"
        elif m.part not in PUBLISHED:
            unknown = True
    return "unknown" if unknown else "current"


class IncidentModels(BaseModel):
    """An incident with something a replaced model made."""

    model_config = ConfigDict(extra="forbid")

    incident_id: str
    #: The stages (``pipeline``), in the order they are made in.
    replaced: list[str]


@router.get("/api/models/replaced")
def replaced(request: Request) -> list[IncidentModels]:
    """Every incident with something made by a model that is not in use any
    more: what is worth making again (``POST /api/projects/{id}/refresh``)."""
    state = request.app.state
    there, out = now(state), []
    for summary in state.incident_store.list():
        made = made_with(state.incident_store, summary.id, cache=state.stage_cache)
        old = [stage for stage, models in made.items() if compare(models, there.get(stage, [])) == "replaced"]
        if old:
            out.append(IncidentModels(incident_id=summary.id, replaced=old))
    return out

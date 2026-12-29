"""The final scene of an incident, as the 3D viewer loads it: the world
scene with everything needed to draw and inspect it on its own (the
selection's people and roles, the bodies' meshes, the frame it shows),
what each part of it came from, and whether it hangs together."""

from __future__ import annotations

from datetime import datetime
from typing import Literal

from pydantic import BaseModel, ConfigDict

from backend.vision.reconstruction.models import Approach
from backend.vision.selection import OffsideSelection
from backend.vision.world.models import SceneCheck, SceneReprojection, WorldScene

from .offside_models import OffsideStatus
from .world_models import WorldInputs

SCENE_SCHEMA_VERSION = 1

#: The parts of a final scene, in the order they are made.
ComponentName = Literal["frame", "calibration", "camera", "detections", "tracking", "bodies", "ball", "goals",
                        "offside_reference"]
#: ``ok``: in the scene as it should be; ``partial``: in it, with less than
#: it could have (an approximation, or something left out); ``missing``.
ComponentState = Literal["ok", "partial", "missing"]
#: ``auto``: the reconstruction the user measures offside on, else the first
#: current one of hybrid, appearance and geometric; ``none``: no bodies.
SceneApproach = Literal["auto", "none", "appearance", "geometric", "hybrid"]
#: Tried in this order by ``auto``: the hybrid fits the appearance bodies'
#: meshes to the frame and its ground positions (``body-hybrid`` notes).
AUTO_APPROACHES: tuple[Approach, ...] = ("hybrid", "appearance", "geometric")


class _Model(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")


class SceneIncident(_Model):
    """The moment the scene shows."""

    id: str
    video_file_name: str
    frame_index: int
    time_s: float
    frame_width: int
    frame_height: int
    selection_method: str


class SceneBodies(_Model):
    """The bodies drawn: the reconstruction, and where its meshes are
    (one GLB, a mesh per person, named by ``WorldBody.mesh``)."""

    approach: Approach
    created_at: datetime
    mesh_url: str
    #: People with a body, of the people in the scene.
    count: int
    #: Made to look at until the bodies are (``BodyRecord.preview``).
    preview: bool = False


class SceneComponent(_Model):
    name: ComponentName
    label: str
    state: ComponentState
    detail: str


class FinalScene(_Model):
    schema_version: Literal[1] = SCENE_SCHEMA_VERSION
    incident: SceneIncident
    frame_url: str
    inputs: WorldInputs
    #: The people (team, class, roles) and ball as the selection has them.
    selection: OffsideSelection
    #: Every object's final world position, the goals and the camera.
    world: WorldScene
    reprojection: SceneReprojection | None = None
    bodies: SceneBodies | None = None
    components: list[SceneComponent]
    #: What does not fit (``world.coherence``), warnings first.
    checks: list[SceneCheck]
    #: The offside boundary and margins measured on this scene, with the
    #: system's own estimate beside the user's corrected one (``None``: a
    #: scene stored before it was kept).
    offside: OffsideStatus | None = None


class FinalSceneStatus(_Model):
    """``ready``: ``scene`` is the scene as the saved inputs give it now.
    ``unavailable``: ``reason`` says what is missing."""

    state: Literal["ready", "unavailable"]
    reason: str | None = None
    #: The bodies asked for (``auto`` or an approach).
    requested: SceneApproach = "auto"
    scene: FinalScene | None = None
    stored_at: datetime | None = None
    #: Whether the stored scene was made from the same inputs.
    stored_current: bool | None = None


class FinalSceneRecord(_Model):
    """A stored final scene, with its own copy of the bodies' meshes."""

    schema_version: Literal[1] = SCENE_SCHEMA_VERSION
    incident_id: str
    created_at: datetime
    scene: FinalScene


class SceneListEntry(_Model):
    """What one incident has towards a final scene (from its files)."""

    id: str
    file_name: str
    time_s: float
    frame_index: int
    calibration: bool
    detections: bool
    camera_track: bool
    player_tracks: bool
    ball_track: bool
    bodies: list[Approach]
    stored_at: datetime | None = None

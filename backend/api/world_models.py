"""The incident's objects in the shared world frame, as the API returns and
stores them (``backend.vision.world``)."""

from __future__ import annotations

from datetime import datetime
from typing import Literal

from pydantic import BaseModel, ConfigDict

from backend.vision.reconstruction.models import Approach
from backend.vision.world.models import AlignMode, SceneReprojection, WorldScene

from .selection_models import SelectionInputs

WORLD_SCHEMA_VERSION = 1


class _Model(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")


class WorldInputs(_Model):
    """What the world scene was made from."""

    selection: SelectionInputs
    #: When the user last changed the selection (``None``: never).
    selection_corrected_at: datetime | None = None
    #: The bodies asked for, and the reconstruction used (``None``: none
    #: asked for, none made, or not of the current detections and calibration).
    approach: Approach | None = None
    bodies_created_at: datetime | None = None
    align: AlignMode = "image"


class WorldStatus(_Model):
    """``ready``: ``scene`` is the world as the saved inputs give it now.
    ``unavailable``: ``reason`` says what is missing."""

    state: Literal["ready", "unavailable"]
    reason: str | None = None
    inputs: WorldInputs | None = None
    scene: WorldScene | None = None
    #: The scene drawn back into the frame and compared with it
    #: (``None``: no full camera).
    reprojection: SceneReprojection | None = None
    #: When the scene was last stored (``world.json``), and whether that
    #: stored scene was made from the same inputs.
    stored_at: datetime | None = None
    stored_current: bool | None = None


class WorldRecord(_Model):
    """A stored world scene: the final world coordinates of every object."""

    schema_version: Literal[1] = WORLD_SCHEMA_VERSION
    incident_id: str
    created_at: datetime
    inputs: WorldInputs
    scene: WorldScene
    #: The reprojection check of ``scene`` when it was stored.
    reprojection: SceneReprojection | None = None

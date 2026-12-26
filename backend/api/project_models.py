"""A project: one video and the one moment of it that is analysed.

The moment is an incident (``incident_models``), and everything made for it
(calibration, detections, bodies, corrections) is saved with that incident.
The project record only says which video and which incident are its own.
"""

from __future__ import annotations

from datetime import datetime
from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field

from backend.vision.reconstruction.models import Approach
from backend.vision.video import Rational

from .incident_models import CandidateInput
from .jobs import Job
from .pipeline import PipelineStage
from .schemas import VideoSummary

Name = Annotated[str, Field(min_length=1, max_length=200)]


class _Model(BaseModel):
    model_config = ConfigDict(extra="forbid")


class ProjectVideo(_Model):
    #: Content-based (``video.fingerprint``), as everywhere.
    video_id: str
    path: str
    file_name: str
    #: ``import``: read where it is; ``upload``: a copy the backend keeps.
    origin: Literal["import", "upload"]
    added_at: datetime


class ProjectRecord(_Model):
    """What is stored of the project itself (``project_store``)."""

    schema_version: Literal[1] = 1
    id: str
    name: str
    created_at: datetime
    updated_at: datetime
    video: ProjectVideo | None = None
    incident_id: str | None = None


class CreateProjectRequest(_Model):
    name: Name | None = None
    #: An incident saved without a project, to make one for. The project that
    #: has it already is returned instead, if there is one.
    incident_id: Annotated[str, Field(max_length=64)] | None = None


class RenameRequest(_Model):
    #: ``null``: back to its video and moment.
    name: Name | None


class MomentInput(_Model):
    #: The frame the ball is played at, by its timestamp (``GET .../frames``).
    pts: int
    #: The pass scan's touch it was chosen from, if any.
    candidate: CandidateInput | None = None


#: What following the play is made of, in order (``pipeline``'s stages).
TrackingPart = Literal["camera", "tracks", "places", "ball"]


class TrackingOptions(_Model):
    #: What to make, whether or not it is there already. Left out: whatever
    #: is missing or out of date.
    parts: Annotated[list[TrackingPart], Field(min_length=1)] | None = None
    #: Seconds followed before and after the moment.
    before_s: Annotated[float, Field(gt=0, le=15)] = 4.0
    after_s: Annotated[float, Field(gt=0, le=15)] = 4.0
    #: ``camera`` only: rest on the saved calibration, or on the frames around
    #: the moment alone (``CameraTrackRequest``).
    use_saved: bool = True


class ReconstructionOptions(_Model):
    approach: Approach = "hybrid"
    #: ``roles``: only the passer, the attackers and the defenders.
    people: Literal["all", "roles"] = "all"
    #: ``hybrid`` only: neighbouring frames used on each side.
    frames: Annotated[int, Field(ge=0, le=8)] = 0


class ProjectMoment(_Model):
    incident_id: str
    pts: int
    time_s: float
    frame_index: int


class Project(_Model):
    """A project as it is now."""

    id: str
    name: str
    created_at: datetime
    updated_at: datetime
    #: ``probing`` until the time of every frame is known.
    video: VideoSummary | None
    moment: ProjectMoment | None
    #: What has been made for the moment, what is missing and what is out of
    #: date (``pipeline``); empty without a moment.
    stages: list[PipelineStage]
    #: The moment's latest jobs, the newest first.
    jobs: list[Job]


class ProjectSummary(_Model):
    """A project in the list of them."""

    id: str
    name: str
    #: The user called it that; else it is its video and the moment in it.
    named: bool
    created_at: datetime
    updated_at: datetime
    video_file_name: str | None
    moment: ProjectMoment | None


class ProjectFrames(_Model):
    """Every frame of the project's video, in the order they are shown."""

    video_id: str
    width: int
    height: int
    frame_count: int
    measured_frame_rate: float | None
    is_variable_frame_rate: bool
    #: Seconds a unit of ``pts`` lasts.
    time_base: Rational
    pts: list[int]
    #: The chosen moment, if there is one.
    moment_pts: int | None
    #: A frame's picture, with its timestamp for ``{pts}``.
    image_url: str

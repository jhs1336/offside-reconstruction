"""The stored offside selection of an incident (``selection.json``) and the
requests that change it.

Only the user's corrections are stored; the selection itself is made
again from the saved detections, teams, ground positions and calibration
whenever it is asked for (``backend.vision.selection``), so it is never
stale. A correction of a detected person keeps that detection's box, to
find the same person again after detecting again (IoU 0.5 or more, as the
role and team corrections are carried over).
"""

from __future__ import annotations

from datetime import datetime
from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field

from backend.vision.detection import BoundingBox
from backend.vision.detection.classes import DetectionClass
from backend.vision.offside import EligiblePart
from backend.vision.reconstruction.models import Approach
from backend.vision.selection import AttackDirection, ConfirmedHow, OffsideRole, OffsideSelection
from backend.vision.teams import TeamId

SELECTION_SCHEMA_VERSION = 1

Finite = Annotated[float, Field(allow_inf_nan=False)]
ImagePoint = tuple[Finite, Finite]


class _Model(BaseModel):
    model_config = ConfigDict(extra="forbid")


class RoleCorrection(_Model):
    key: str
    #: The detection's box when corrected (``None``: a person added by hand).
    box: BoundingBox | None = None
    role: OffsideRole | None


class PlacementCorrection(_Model):
    """Where the user clicked a detected person stands."""

    key: str
    box: BoundingBox
    image: ImagePoint


class AddedPerson(_Model):
    """A person the detector missed, put where the user clicked their feet."""

    key: str
    image: ImagePoint
    team: TeamId | None = None
    created_at: datetime
    #: One sigma (m) of a place worked out from the frames around
    #: (``MissingPerson``); ``None``: clicked.
    uncertainty_m: float | None = None


class NotThere(_Model):
    """The user looked where someone seemed to be missing: nobody is there."""

    box: BoundingBox


class BallCorrection(_Model):
    #: The ball's centre in the image.
    image: ImagePoint
    #: Its centre's height above the pitch (m), set by the user; ``None``:
    #: the system's (its path through the neighbouring frames, else the
    #: pitch). Ignored when ``under_image`` is set.
    height_m: float | None = None
    #: The pitch point under the ball, clicked in the image: the ball is
    #: where its ray passes over that point.
    under_image: ImagePoint | None = None


class SecondLastCorrection(_Model):
    """The opponent the user names as the second-last. Like every correction
    of the calculation, it is for one direction of attack."""

    key: str
    box: BoundingBox | None = None
    direction: AttackDirection


class CountedCorrection(_Model):
    """Whether an opponent counts for the line (Law 11: one who left the pitch
    without the referee's permission does, one off it with that does not)."""

    key: str
    box: BoundingBox | None = None
    counts: bool


class ReceiverCorrection(_Model):
    """Whom the pass was for."""

    key: str
    box: BoundingBox | None = None


class PartCorrection(_Model):
    """The body part a person is measured at."""

    key: str
    box: BoundingBox | None = None
    part: EligiblePart
    #: Its most forward point, marked on the frame (``None``: where the
    #: reconstruction has the part).
    image: ImagePoint | None = None
    direction: AttackDirection


class BoundaryCorrection(_Model):
    """The offside boundary put somewhere by hand: a pitch position, so it
    is only good for the calibration it was made with."""

    x_m: Finite
    direction: AttackDirection
    calibration_updated_at: datetime


#: ``pitch``: the drawn lines sit on the painted ones; ``everyone``: nobody in
#: the picture was missed; ``person``: they are a player, in the team they have.
Confirmable = Literal["pitch", "everyone", "person"]


class Confirmation(_Model):
    """Something the system found that the user says is right. It moves
    nobody and no line, only how sure the answer is, and it lapses with what it
    is about."""

    what: Confirmable
    how: ConfirmedHow = "said"
    #: A person, their box, and the team they were in.
    key: str | None = None
    box: BoundingBox | None = None
    team: TeamId | None = None
    #: The version of the pitch, or of the detections, that was looked at.
    of: datetime | None = None


#: The bodies the offside calculation measures (``none``: where people stand).
MeasuredBodies = Approach | Literal["none"]


class SelectionRecord(_Model):
    schema_version: Literal[1] = SELECTION_SCHEMA_VERSION
    incident_id: str
    updated_at: datetime
    #: ``None``: the system's.
    attack_team: TeamId | None = None
    attack_direction: AttackDirection | None = None
    #: Opponents out of the frame, nearer the goal than anyone in view
    #: (``None``: the system's assumption, ``backend.vision.offside``).
    opponents_out_of_view: Annotated[int, Field(ge=0, le=2)] | None = None
    roles: list[RoleCorrection] = []
    placements: list[PlacementCorrection] = []
    ball: BallCorrection | None = None
    people: list[AddedPerson] = []
    not_there: list[NotThere] = []
    receiver: ReceiverCorrection | None = None
    #: Corrections of the offside calculation (``api.offside``).
    second_last: SecondLastCorrection | None = None
    counted: list[CountedCorrection] = []
    bodies: MeasuredBodies | None = None
    parts: list[PartCorrection] = []
    boundary: BoundaryCorrection | None = None
    #: What the user says is right as it is (``api.confirmations``).
    confirmed: list[Confirmation] = []


class SelectionInputs(_Model):
    """What the selection was made from."""

    detections_created_at: datetime
    detections_corrected_at: datetime | None = None
    #: ``None``: no teams of these detections (everyone is in no team).
    teams_created_at: datetime | None = None
    calibration_updated_at: datetime
    #: ``ground_positions``: the people's feet (``ground_positions.json``);
    #: ``boxes``: the bottoms of their boxes, when there are no ground
    #: positions of these detections and this calibration.
    placement: Literal["ground_positions", "boxes"]
    ground_positions_created_at: datetime | None = None
    #: The tracked ground positions used for who is in the air
    #: (``player_track_positions.json``), and the ball and camera tracks
    #: used for the ball's height, when they were.
    track_positions_created_at: datetime | None = None
    ball_track_created_at: datetime | None = None
    camera_track_created_at: datetime | None = None
    #: The tracks' teams that settled close calls of the frame's.
    track_teams_created_at: datetime | None = None


class MissingPerson(_Model):
    """Someone who seems to have no label: the frames around this one show them
    (``backend.vision.tracking.missing``), or a closer look at this one did. They
    count for nothing until the user adds them."""

    #: ``miss_`` and their track, or their detection.
    id: str
    #: ``closer``: found in this frame, looked at larger (``detection.closer``);
    #: ``faint``: found in it, with a score too low to be shown; ``hidden``: only
    #: in the frames before and after, or taken for whoever they stand behind.
    kind: Literal["closer", "faint", "hidden"]
    #: Their detection (``None``: only the frames around show them): saying their
    #: role brings them in.
    detection_id: str | None = None
    class_name: DetectionClass
    box: BoundingBox
    #: Where they stand, in the image and on the pitch, and its one-sigma error.
    image: ImagePoint
    pitch_m: ImagePoint
    uncertainty_m: float
    #: ``None``: their track is not sure of it, or they and an opponent share the
    #: box that is shown, and it cannot be told whose it is.
    team: TeamId | None = None
    #: How often someone suggested like this was there.
    chance: float
    before_frames: int
    after_frames: int


class SelectionStatus(_Model):
    """``ready``: ``selection`` is the selection in effect. ``unavailable``:
    ``reason`` says what is missing (detections, a calibration)."""

    state: Literal["ready", "unavailable"]
    reason: str | None = None
    inputs: SelectionInputs | None = None
    #: When the user last changed the selection (``None``: never).
    corrected_at: datetime | None = None
    #: Corrections whose person was not found again after detecting again.
    lost: int = 0
    #: What the user confirmed besides people (theirs is with them): the pitch,
    #: also before anyone was found on it, and that nobody was missed.
    confirmed: dict[Literal["pitch", "everyone"], ConfirmedHow] = {}
    #: Who seems to be missing from the frame, the surest first; none once the
    #: user has said that everyone is there.
    missing: list[MissingPerson] = []
    selection: OffsideSelection | None = None


class RoleChange(_Model):
    role: OffsideRole | None


class ReceiverChange(_Model):
    key: str


class AttackTeamChange(_Model):
    team: TeamId


class AttackDirectionChange(_Model):
    direction: AttackDirection


class HiddenOpponentsChange(_Model):
    #: More than two change nothing: the last two are then both out of view.
    count: Annotated[int, Field(ge=0, le=2)]


class PlacementChange(_Model):
    #: Where the person meets the pitch, in the image.
    image: ImagePoint


class BallChange(_Model):
    """Any of them; a missing one keeps the ball's current value. A height
    replaces a point under the ball, and the other way round."""

    image: ImagePoint | None = None
    height_m: Annotated[float, Field(ge=0, le=40)] | None = None
    #: The pitch point under the ball, clicked in the image.
    under_image: ImagePoint | None = None


class ConfirmChange(_Model):
    what: Confirmable
    #: Whom (``person`` only).
    key: str | None = None


class PersonInput(_Model):
    image: ImagePoint
    team: TeamId | None = None
    role: OffsideRole | None = None


class MissingChange(_Model):
    """Adding someone missing; ``team`` when the user says which."""

    team: TeamId | None = None


class PersonTeamChange(_Model):
    team: TeamId | None

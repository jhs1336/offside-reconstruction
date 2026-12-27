"""The offside selection of one incident frame: its people and ball put on
the pitch, and which of them matter for offside.

The offside workflow needs, at the moment the ball is played:

- the **attacking team** and the **direction** it attacks in (the goal
  attacked: ``left`` at ``x = 0``, ``right`` at ``x = length``);
- the **passer**: the attacking player who plays the ball;
- the **attacking players** who may be in an offside position;
- the **potentially relevant defenders**: the opponents who may be the
  second-last one (goalkeepers included);
- the **ball** position;
- whom the pass was **for**, when the play around the frame was followed: the
  attacker the question is about, most of the time.

Coordinates are those of the calibration and ``ground_positions``: image
points in source pixels from the top-left corner; pitch ``(x, z)`` metres,
``x`` along the length from the left goal line and ``z`` across from the
top touchline; world ``(x, y, z)`` with ``y`` up. The 3D scene uses the
same world frame, so a person at pitch ``(x, z)`` stands at world
``(x, 0, z)``, and every person here is one object of the scene, under the
same key (the detection's ID, or ``man_000`` for a person added by hand).

Each value is the system's (``source: "automatic"``) or the user's
(``"corrected"``); beside a correction the system's own value is kept.
"""

from __future__ import annotations

from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field

from ..calibration.models import PitchDimensions, PitchKnowledge
from ..detection.classes import DetectionClass
from ..detection.models import BoundingBox
from ..ground_positions.models import FootPosition
from ..teams.models import TeamId, TeamKit
from ..world.models import BALL_RADIUS_M, BallReconstruction

SCHEMA_VERSION = 1

Point2 = tuple[float, float]
Vector3 = tuple[float, float, float]
OffsideRole = Literal["attacker", "defender", "passer"]
#: The goal attacked: ``left`` at ``x = 0``, ``right`` at ``x = length``.
AttackDirection = Literal["left", "right"]
Source = Literal["automatic", "corrected"]
#: The user confirmed something the system found, with its own button.
ConfirmedHow = Literal["said"]
#: How a person was put on the pitch: a method of ``ground_positions``
#: (``feet``, ``mask``, ``hips``, ``box``; ``temporal`` does not occur in
#: one frame), ``box`` also when there are no ground positions (the bottom
#: centre of the box), or ``clicked``: the user clicked where they stand.
PlacementMethod = Literal["feet", "temporal", "mask", "hips", "box", "clicked"]


class _Model(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")


class ScenePerson(_Model):
    #: The detection's ID, or ``man_###`` for a person added by hand.
    key: str
    origin: Literal["detection", "manual"]
    #: The detection's role (``player`` for a person added by hand).
    class_name: DetectionClass
    #: The detection's score; ``None`` for a person added by hand.
    score: float | None = None
    box: BoundingBox | None = None
    #: The team: the incident frame's team classification, with the user's
    #: team corrections (``team_source``).
    team: TeamId | None
    team_source: Source = "automatic"
    automatic_team: TeamId | None = None
    #: The automatic team was a close call between the kits.
    team_uncertain: bool = False
    #: ``tracks``: the automatic team is the one the person's track has around
    #: this frame, which was a close call or a mistake on its own
    #: (``teams.along``).
    team_from: Literal["frame", "tracks"] = "frame"
    #: The user confirmed that they are a player, in this team.
    confirmed: ConfirmedHow | None = None
    #: Where the person meets the pitch, in the image and on the pitch.
    image: Point2
    pitch_m: Point2
    method: PlacementMethod
    placement_source: Source = "automatic"
    #: The system's pitch position, when the user clicked another.
    automatic_pitch_m: Point2 | None = None
    #: One-sigma error in the worst direction (m); ``None``: not known (a
    #: box without ground positions, or a click).
    uncertainty_m: float | None = None
    #: The whole one-sigma covariance (m^2, ``x`` then ``z``), when known.
    covariance_m2: tuple[Point2, Point2] | None = None
    #: The feet ``ground_positions`` saw (``method == "feet"``): each one's
    #: pitch point (the ground under it).
    feet: list[FootPosition] = []
    #: Off the ground at this frame, from the person's track (``None``: no
    #: track, or one frame cannot tell); then ``pitch_m`` is the point
    #: under them from the track (``method == "temporal"``), and
    #: ``airborne_height_m`` their lower foot's height.
    airborne: bool | None = None
    airborne_height_m: float | None = None


class SceneBall(_Model):
    #: ``detection``: the highest-scoring ball detection; ``track``: the ball
    #: track's point at the incident frame, when the detector found no ball;
    #: ``scan``: where the search of the video saw it when it suggested this
    #: frame, when neither of them has it; ``clicked``: put by the user.
    origin: Literal["detection", "track", "scan", "clicked"]
    #: Barely seen in this frame, so the user should look (``scan`` only).
    faint: bool = False
    detection_id: str | None = None
    score: float | None = None
    #: The ball's centre in the image.
    image: Point2
    #: The height of its centre above the pitch (m): its radius on the
    #: ground; read from its path through the neighbouring frames, or set
    #: by the user (``reconstruction``).
    height_m: float
    #: The pitch point under the ball, and the ball's centre in the world.
    pitch_m: Point2
    world_m: Vector3
    source: Source = "automatic"
    #: Its apparent diameter (px), when detected.
    size_px: float | None = None
    #: How its height was read, and the evidence (``world.ball``); ``None``
    #: when the calibration has no full camera.
    reconstruction: BallReconstruction | None = None


class AttackChoice(_Model):
    team: TeamId | None
    team_source: Source = "automatic"
    #: What the system says, whatever the user set.
    automatic_team: TeamId | None = None
    team_reason: str | None = None
    direction: AttackDirection | None
    direction_source: Source = "automatic"
    automatic_direction: AttackDirection | None = None
    direction_reason: str | None = None
    #: Players of both teams as near the ball as can be told, when the
    #: system had to choose who plays it between them (the first).
    contested: list[str] = []


class SelectionMember(_Model):
    """One person's offside role (``None``: not selected)."""

    key: str
    role: OffsideRole | None
    source: Source = "automatic"
    #: The system's role for them, and why it gave it (or none).
    automatic_role: OffsideRole | None = None
    reason: str | None = None
    #: Distance from the attacked goal line along the pitch (m), when the
    #: direction is known: the smaller, the nearer the goal.
    depth_m: float | None = None


class ReceiverChance(_Model):
    """How likely the pass was for one team-mate of the passer."""

    key: str
    probability: float
    #: Between the way the ball was played and the way to them (degrees), and
    #: how near it and they would come, both going on as they did (rough m).
    angle_deg: float
    miss_m: float
    reason: str


class ReceiverSuggestion(_Model):
    """Whom the pass was for (``passes.receiver``). Nobody knows what a player
    meant, so it stays a suggestion however sure it is: it changes nothing in
    the calculation, only which attacker is looked at first."""

    #: The one in effect: the user's, else the system's (``None``: it cannot say).
    key: str | None
    source: Source = "automatic"
    automatic_key: str | None = None
    #: The system's chance for its own, and whether that is enough to say so.
    probability: float | None = None
    sure: bool = False
    #: The likeliest first, and the chance that it was for nobody in view.
    chances: list[ReceiverChance] = []
    nobody: float | None = None
    #: Who had the ball next: a team-mate (``received``), an ``opponent``, the
    #: passer again (``kept``: perhaps no pass at all), or not seen.
    outcome: Literal["received", "opponent", "kept", "unseen"] = "unseen"
    reached: str | None = None
    #: How long the ball was watched after the contact (s).
    watched_s: float | None = None


class SelectionSettings(_Model):
    """How the system suggests a selection (``suggest``). Choices, not
    measurements: see the comments in ``suggest``."""

    #: The passer is the player nearest the ball, if within this (m).
    passer_radius_m: Annotated[float, Field(gt=0)] = 2.0
    #: An opponent this much further from the ball than the nearest player
    #: (m) is as near as can be told (about one sigma of a ground position):
    #: which of them plays it is then read from where the teams stand.
    passer_tie_m: Annotated[float, Field(ge=0)] = 0.5
    #: Defenders this far behind the second-last opponent, and attackers
    #: this far behind the line, are still suggested (m).
    margin_m: Annotated[float, Field(ge=0)] = 2.0
    #: A goalkeeper this near a goal line shows which goal is attacked (m).
    keeper_zone_m: Annotated[float, Field(gt=0)] = 30.0


class SuggestionLine(_Model):
    """What the suggestions were measured from: the second-last opponent
    (or the last, when only one is in view), or the ball when it is nearer
    the goal. Ground positions only: no body parts, so it is not the
    offside line."""

    by: Literal["second_last_opponent", "only_opponent", "ball"]
    #: The person it is (``None`` for the ball).
    key: str | None = None
    x_m: float
    depth_m: float


class SceneCamera(_Model):
    """The calibration's camera, for viewing the scene as the video does."""

    position_m: Vector3
    #: ``R``: world axes to camera axes (OpenCV: x right, y down, z forward).
    rotation_world_to_camera: tuple[Vector3, Vector3, Vector3]
    focal_px: float
    image_width: int
    image_height: int


class OffsideSelection(_Model):
    schema_version: Literal[1] = SCHEMA_VERSION
    dimensions: PitchDimensions
    #: Which of the pitch's length and width the calibration knows, and the
    #: end it shows; ``None`` for calibrations from before this was kept.
    pitch: PitchKnowledge | None = None
    camera: SceneCamera | None = None
    kits: list[TeamKit] = []
    people: list[ScenePerson]
    ball: SceneBall | None = None
    #: The ball the system found, when the user put it elsewhere.
    automatic_ball: SceneBall | None = None
    attack: AttackChoice
    #: One per person, in ``people`` order.
    members: list[SelectionMember]
    #: ``None``: the passer, or the play around the frame, is not known.
    receiver: ReceiverSuggestion | None = None
    line: SuggestionLine | None = None
    #: How many opponents the user says are out of the frame, nearer the
    #: attacked goal line than everyone in view (``None``: not said).
    opponents_out_of_view: int | None = None
    settings: SelectionSettings = SelectionSettings()
    warnings: list[str] = []

    def member(self, key: str) -> SelectionMember | None:
        return next((m for m in self.members if m.key == key), None)

    def keys(self, role: OffsideRole) -> list[str]:
        return [m.key for m in self.members if m.role == role]

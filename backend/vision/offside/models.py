"""What the offside calculation works from, at the moment the ball is
played: the attack, the opponents in order, the second-last of them, and
the ball.

**Attack coordinates.** Everything along the pitch is measured on one axis,
``attack_x_m``, which always grows towards the goal being attacked,
whichever end that is: 0 at the attacking team's own goal line, the pitch
length at the opponents'. For an attack on the right goal it is the world
``x``; for an attack on the left goal the pitch is turned half a turn about
its centre (``attack.AttackFrame``). So "nearer the opponents' goal line"
is always "a larger ``attack_x_m``". World points stay in the scene's world
frame (metres, ``y`` up).

Nothing here is an offside decision: the boundary and the attackers'
margins are worked out from these.
"""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict

from ..selection.models import AttackDirection, Source
from ..teams.models import TeamId
from ..world.models import AlignMode, BallMethod, BallState, BodyApproach

SCHEMA_VERSION = 1

Vector3 = tuple[float, float, float]

#: What a person's eligible points were taken from. ``mesh``: the surface
#: of their reconstructed body without the arms; ``joints``: the body's
#: landmarks without the arms (inside the body, not on its surface);
#: ``ground``: no body, only where they stand.
GeometrySource = Literal["mesh", "joints", "ground"]
#: The part of the body a point is on.
BodyPart = Literal["head", "neck", "shoulder", "torso", "hip", "left thigh", "right thigh", "left shin", "right shin",
                   "left foot", "right foot", "ground position"]


class _Model(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")


class ContactMoment(_Model):
    """The instant analysed: the incident frame, when the ball is played."""

    frame_index: int | None
    time_s: float


class Attack(_Model):
    """Who attacks which goal."""

    team: TeamId
    team_source: Source
    direction: AttackDirection
    direction_source: Source
    #: World ``x`` of the goal line attacked, and the sign that takes world
    #: ``x`` to ``attack_x_m`` (1: the right goal; -1: the left).
    goal_line_x_m: float
    sign: Literal[1, -1]
    #: The pitch length ``attack_x_m`` runs over.
    length_m: float
    #: Distances from the attacked goal line are measured from a line the
    #: frame shows (or the length is known), not from an assumed length.
    goal_line_known: bool


class EligiblePoint(_Model):
    """The point of someone's eligible body nearest the attacked goal line."""

    world_m: Vector3
    attack_x_m: float
    part: BodyPart
    #: How surely the reconstruction has that part where it is: the lower of
    #: its two landmarks' levels (``None``: no body, or not summarised).
    confidence: Literal["high", "medium", "low"] | None = None


class OpponentPosition(_Model):
    key: str
    team: TeamId | None
    goalkeeper: bool
    #: Why they count as an opponent.
    reason: str
    geometry: GeometrySource
    #: How many eligible points were looked at.
    points: int
    #: Their most goal-side eligible point, where the scene has it.
    goal_side: EligiblePoint
    #: That point's position for offside: the same, or on the goal line for
    #: someone beyond it (``beyond_goal_line``).
    attack_x_m: float
    #: Distance from the attacked goal line (never negative).
    goal_distance_m: float
    beyond_goal_line: bool = False
    #: Where they stand (feet), on the same axis: how far the body part
    #: reaches beyond it is the difference.
    feet_attack_x_m: float
    #: One sigma of ``attack_x_m`` (m), as far as it is known.
    sigma_m: float
    #: Place from the goal line among the opponents in view (1: nearest).
    rank: int
    notes: list[str] = []


class HiddenOpponents(_Model):
    """Opponents nearer the goal line than anyone in view, out of the frame."""

    count: int
    source: Source
    #: What the system assumes, whatever the user set, and why.
    automatic_count: int
    reason: str
    #: The middle of the attacked goal is inside the frame (``None``: no
    #: full camera to tell).
    goal_in_view: bool | None


class SecondLastOpponent(_Model):
    #: ``identified``: ranked among the opponents in view, with nobody
    #: assumed out of view (or as many as the user said); ``assumed``: it
    #: rests on the system's assumption of an opponent out of view;
    #: ``missing``: they are not among the opponents in view.
    status: Literal["identified", "assumed", "missing"]
    key: str | None = None
    attack_x_m: float | None = None
    goal_distance_m: float | None = None
    sigma_m: float | None = None
    #: Opponents whose position is within the two errors of this one's: any
    #: of them may be the second-last.
    close: list[str] = []
    reason: str


class BallPosition(_Model):
    """The ball at the moment analysed."""

    #: Its centre in the world, at its reconstructed height.
    world_m: Vector3
    height_m: float
    height_sigma_m: float | None
    radius_m: float
    #: On the ground, in the air, or not known; ``None``: no 3D reading.
    state: BallState | None
    #: How the height was read (``None``: no full camera).
    method: BallMethod | None
    source: Source
    #: The centre, and the ball's edge nearest the goal line.
    centre_attack_x_m: float
    attack_x_m: float
    #: One sigma of its place on the axis from its height's error (a wrong
    #: height slides it along the camera's ray).
    sigma_m: float | None
    goal_distance_m: float
    #: Where the centre would be if the ball were taken to be on the ground
    #: (``None``: no full camera), and so how far off that would put it.
    on_ground_attack_x_m: float | None
    #: The ball minus the second-last opponent: positive, the ball is the
    #: nearer to the goal line. ``None``: no second-last opponent.
    ahead_of_second_last_m: float | None
    notes: list[str] = []


class OffsideInputs(_Model):
    schema_version: Literal[1] = SCHEMA_VERSION
    moment: ContactMoment
    #: The bodies used, and how they were placed.
    approach: BodyApproach | None
    align: AlignMode
    #: ``None``: the attacking team or the direction is not chosen yet.
    attack: Attack | None
    #: Every opponent in view, nearest the attacked goal line first.
    opponents: list[OpponentPosition] = []
    #: People in the defending team left out for standing off the pitch.
    off_pitch: list[str] = []
    hidden: HiddenOpponents | None = None
    second_last: SecondLastOpponent | None = None
    #: ``None``: no ball in the scene (or no attack to measure along).
    ball: BallPosition | None = None
    #: Share of the pitch between the second-last opponent and the attacked
    #: goal line that the frame shows (``None``: no full camera).
    goal_side_in_view: float | None = None
    warnings: list[str] = []

    def opponent(self, key: str) -> OpponentPosition | None:
        return next((o for o in self.opponents if o.key == key), None)

"""The offside calculation's inputs and result, at the moment the ball is
played: the attack, the opponents in order, the second-last of them and the
ball (``OffsideInputs``); and the boundary they set, each attacker's margin
to it and how sure that is (``OffsideResult``).

**Attack coordinates.** Everything along the pitch is measured on one axis,
``attack_x_m``, which always grows towards the goal being attacked,
whichever end that is: 0 at the attacking team's own goal line, the pitch
length at the opponents'. For an attack on the right goal it is the world
``x``; for an attack on the left goal the pitch is turned half a turn about
its centre (``attack.AttackFrame``). So "nearer the opponents' goal line"
is always "a larger ``attack_x_m``". World points stay in the scene's world
frame (metres, ``y`` up).

A **margin** is a position minus the boundary: positive beyond it (nearer
the goal line), zero level, negative behind. It is an estimate of an offside
*position* from one camera, not of an offence.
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
#: The parts of a body that count, and the part a point is on.
EligiblePart = Literal["head", "neck", "shoulder", "torso", "hip", "left thigh", "right thigh", "left shin",
                       "right shin", "left foot", "right foot"]
BodyPart = Literal[EligiblePart, "ground position"]
#: ``reconstructed``: the scene's most forward point; ``chosen``: the
#: scene's point of a part the user chose; ``marked``: put on the frame by
#: the user (``corrections``).
PointOrigin = Literal["reconstructed", "chosen", "marked"]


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
    origin: PointOrigin = "reconstructed"


class OpponentPosition(_Model):
    key: str
    team: TeamId | None
    goalkeeper: bool
    #: Why they count as an opponent.
    reason: str
    geometry: GeometrySource
    #: How many eligible points were looked at.
    points: int
    #: Their most goal-side eligible point, where the scene has it (or the
    #: one the user chose: ``origin``).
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
    #: One sigma of ``attack_x_m`` (m), as far as it is known: of where they
    #: stand, and of the deciding body part from there. The calibration's
    #: error is not in it (it moves everyone).
    sigma_m: float
    sigma_position_m: float
    sigma_pose_m: float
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
    #: ``missing``: they are not among the opponents in view; ``chosen``:
    #: named by the user, whatever the order says.
    status: Literal["identified", "assumed", "missing", "chosen"]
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
    #: Called on the pitch, which has no error of its own: how far its height
    #: may still be off, one sigma, by what the call rests on (``ball_height``).
    height_doubt_m: float | None = None
    #: Whose foot it was tied to for that.
    at_foot_of: str | None = None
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
    #: Opponents the user said do not count.
    not_counted: list[str] = []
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


# --- the boundary and the margins ---------------------------------------------------


class OffsideLine(_Model):
    """The offside boundary: the vertical plane across the pitch, square to
    its length, through the ball or the second-last opponent, whichever is
    nearer the attacked goal line."""

    attack_x_m: float
    #: The plane is every world point with this ``x``.
    world_x_m: float
    goal_distance_m: float
    #: ``user``: put there by hand.
    set_by: Literal["ball", "second_last_opponent", "user"]
    #: The opponent's key (``None``: the ball, or the user).
    key: str | None
    #: The point it goes through.
    point_m: Vector3
    #: The two it was chosen from (``None``: not known).
    ball_attack_x_m: float | None
    second_last_attack_x_m: float | None
    #: Both were known. When one is missing the real boundary is this one
    #: or nearer the goal line, never further from it: someone behind it is
    #: behind the real one, but being beyond it proves nothing.
    complete: bool
    reason: str
    #: How far the user moved it from the calculated one, towards the goal
    #: line (m). ``None``: not moved, or there is none to compare with.
    moved_m: float | None = None


#: What can be wrong in a margin (``uncertainty``).
ErrorSource = Literal["pitch_calibration", "camera_model", "player_localization", "pose_estimation",
                      "ball_localization", "contact_time"]
#: Where the size of an error comes from: ``measured`` on annotated or
#: tracked footage; ``partly``: some of it; ``assumed``: a choice.
ErrorBasis = Literal["measured", "partly", "assumed"]


class ErrorComponent(_Model):
    source: ErrorSource
    #: What one sigma of it does to the margin (m).
    sigma_m: float
    basis: ErrorBasis
    detail: str


class MarginUncertainty(_Model):
    #: One sigma of the margin (m), and the half-width of the range it is
    #: compared with: 1.96 sigmas, 95% if the errors are as modelled.
    sigma_m: float
    range_m: float
    #: Largest first.
    components: list[ErrorComponent]
    #: How fast the margin changes at this moment (m/s): what choosing
    #: another frame does. ``None``: the players' motion is not known, or
    #: the ball sets the boundary.
    rate_m_s: float | None = None


class PartMargin(_Model):
    """The point of one body part nearest the goal line."""

    point: EligiblePoint
    margin_m: float


#: ``offside_position``: beyond the boundary by more than the uncertainty;
#: ``onside_position``: behind it by more than that, or in their own half;
#: ``indeterminate``: neither can be said.
Classification = Literal["offside_position", "onside_position", "indeterminate"]


#: ``doubts`` says what each is.
DoubtCode = Literal["pitch_unchecked", "pitch_poor", "pitch_thin", "pitch_failed", "pitch_low", "pitch_apart",
                    "no_ball_height", "attack_guessed", "attack_contested", "attack_passer", "attack_contradicted", "team", "unseen",
                    "unseen_more", "missing_person", "no_ball", "faint_ball", "no_second_last", "own_half", "too_coarse", "preview"]


class Doubt(_Model):
    """Something the answer rests on that is not settled (``doubts``)."""

    code: DoubtCode
    #: Whom it is about, or ``ball``.
    key: str | None = None
    #: Which verdicts it keeps from being given.
    withholds: Literal["all", "beyond", "none"]
    #: ``too_coarse``: the error that makes it so, most of all.
    source: ErrorSource | None = None
    #: What is not settled and why it matters, for the user, naming people by their keys.
    text: str


class AttackerMargin(_Model):
    key: str
    team: TeamId | None
    goalkeeper: bool
    #: Why they count as an attacker.
    reason: str
    #: Selected as an attacker who may be offside (by the system or the user).
    selected: bool
    geometry: GeometrySource
    points: int
    #: The margin of their most forward eligible point (``leading``).
    margin_m: float
    leading: PartMargin
    #: Each eligible body part's most forward point, the leading one first,
    #: then the most forward. A part the user chose leads wherever it is.
    parts: list[PartMargin]
    #: How far their arms, which do not count, reach beyond the leading
    #: point (m; ``None``: they do not).
    arm_beyond_m: float | None
    #: Where they stand, minus the boundary: what comparing feet would give.
    feet_margin_m: float
    sigma_position_m: float
    sigma_pose_m: float
    uncertainty: MarginUncertainty
    #: The chance that the margin is positive if the errors are as modelled
    #: and independent (``None``: the boundary is incomplete).
    chance_beyond: float | None
    classification: Classification
    #: Why, in words.
    explanation: str
    #: What keeps them from having a verdict, whatever the margin: they are
    #: then ``indeterminate``. Empty: the margin alone decided.
    doubts: list[Doubt] = []
    notes: list[str] = []


class OffsideResult(_Model):
    schema_version: Literal[1] = SCHEMA_VERSION
    #: ``None``: neither the ball nor a second-last opponent.
    line: OffsideLine | None
    #: The attacking team without the passer, most forward first.
    attackers: list[AttackerMargin] = []
    #: People in the attacking team left out for standing off the pitch.
    off_pitch: list[str] = []
    #: What the result rests on, where that is an assumption.
    cautions: list[str] = []
    #: What is not settled for everyone alike, also what withholds nothing.
    doubts: list[Doubt] = []

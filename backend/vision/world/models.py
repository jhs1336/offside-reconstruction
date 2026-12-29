"""The incident's objects in the shared world frame (``frames``), and how
each one got there.

Every object goes through the same six steps, and its record keeps each:

1. ``image``: where it was seen in the frame (pixels, lens included);
2. ``source_frame``: the coordinate frame its estimate is in (``frames``);
3. ``to_world``: the transform from that frame into the world, when the
   object's points are in another frame (a body mesh), and ``method``: how
   its position was found;
4. ``alignment``: its root (a person's feet, the ball's centre) against its
   estimated pitch position, and what was done about the difference;
5. ``corrections``: the scale, height and orientation checks, applied or
   only reported;
6. ``position_m`` / ``pitch_m`` / ``height_m``: the final world
   coordinates of its root, with its heading.

Coordinates: world metres (``x`` along the length from the left goal line,
``y`` up, ``z`` across from the top touchline); a pitch point ``(x, z)`` is
world ``(x, 0, z)``; frame pixels ``(u, v)`` from the top-left corner.
"""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict

from ..calibration.models import PitchDimensions, PitchKnowledge

SCHEMA_VERSION = 1

Point2 = tuple[float, float]
Vector3 = tuple[float, float, float]
Matrix3 = tuple[Vector3, Vector3, Vector3]
CoordinateFrame = Literal["image", "undistorted", "camera", "body_model", "world", "pitch"]
#: ``image``: keep each reconstruction where its own fit to the frame put
#: it (the feet's offset from the ground position is reported);
#: ``ground``: move each body sideways so its feet stand on the person's
#: ground position (the selection's, the user's click included).
AlignMode = Literal["image", "ground"]
ALIGN_MODES: tuple[AlignMode, ...] = ("image", "ground")
BodyApproach = Literal["appearance", "geometric", "hybrid"]
Side = Literal["left", "right"]

#: A size 5 ball is 0.22 m across (IFAB: 68-70 cm round); on the ground
#: its centre is this high.
BALL_DIAMETER_M = 0.22
BALL_RADIUS_M = BALL_DIAMETER_M / 2


class _Model(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")


class WorldTransform(_Model):
    """A similarity: ``world = scale * rotation @ p + translation``."""

    scale: float
    #: Source axes to world axes.
    rotation: Matrix3
    translation: Vector3


class WorldAxes(_Model):
    """What the world frame is, said in the record itself."""

    units: Literal["metres"] = "metres"
    x: str = "along the pitch length, from the left goal line (0) to the right one"
    y: str = "up, from the pitch surface (0)"
    z: str = "across the pitch width, from the top (far) touchline (0) to the bottom one"
    pitch_point: str = "a pitch point (x, z) is the world point (x, 0, z)"
    camera_axes: str = "OpenCV: x right, y down, z forward; a world point P is at R (P - C)"


class CameraFrustum(_Model):
    """What the camera sees, in the world: the rays through the frame's
    corners and the part of the pitch plane inside the frame. The lens is
    included: these are the frame's own corners and border."""

    #: Unit world directions of the rays through the frame's corners:
    #: top-left, top-right, bottom-right, bottom-left.
    corner_rays: list[Vector3]
    #: Where each corner's ray meets the pitch plane (``None``: above the horizon).
    corner_pitch_m: list[Point2 | None]
    #: The pitch plane inside the frame: the frame's border cast onto it,
    #: cut to the pitch and ``footprint_margin_m`` round it (rays above the
    #: horizon reach the cut). Pitch ``(x, z)`` metres, in border order.
    footprint_m: list[Point2]
    footprint_margin_m: float
    #: The horizon crosses the frame (part of its border sees no pitch plane).
    horizon_in_frame: bool


class WorldCamera(_Model):
    """The calibration's camera in the world: enough to draw it in the scene
    and to look through it (a virtual camera that renders the scene as the
    video sees it).

    Projection: a world point ``P`` is at ``p = R (P - C)`` in camera axes
    (OpenCV: ``x`` right, ``y`` down, ``z`` forward), at the undistorted
    pixel ``u = focal p_x / p_z + c_x``, ``v = focal p_y / p_z + c_y``
    (square pixels, ``c`` the principal point), and at the frame pixel the
    lens puts it: the division model about the frame centre ``o`` with
    ``s`` half the frame diagonal, ``u = o + (d - o) / (1 + k |(d - o) /
    s|^2)`` for the frame pixel ``d`` (``k = lens_k``; 0: no distortion)."""

    position_m: Vector3
    #: ``R``: world axes to camera axes.
    rotation_world_to_camera: Matrix3
    #: The camera's own axes in world directions.
    forward: Vector3
    up: Vector3
    right: Vector3
    #: Where the optical axis meets the pitch (``None``: above the horizon).
    target_m: Vector3 | None
    focal_px: float
    image_width: int
    image_height: int
    lens_k: float
    #: Horizontal and vertical field of view.
    fov_deg: tuple[float, float]
    #: ``(c_x, c_y)``: the frame centre for every calibration so far
    #: (``None`` in older records: the frame centre).
    principal_point_px: Point2 | None = None
    lens_model: Literal["division"] = "division"
    #: Heading (0: looking across towards the top touchline, positive
    #: turned towards the right goal), angle below the horizontal, and roll
    #: (positive: the image's right side lower), as ``Camera`` defines them.
    pan_deg: float | None = None
    tilt_deg: float | None = None
    roll_deg: float | None = None
    frustum: CameraFrustum | None = None


class RootAlignment(_Model):
    """Step 4: the object's root against its estimated pitch position."""

    #: ``feet``: a body's feet (ankles, heels, toes: their horizontal
    #: centre at the body's lowest point); ``ground_contact``: where the
    #: person meets the pitch (``ground_positions`` or a click); ``centre``:
    #: the ball's centre.
    root: Literal["feet", "ground_contact", "centre"]
    #: What a body's feet were measured against: ``contact_feet``: each of
    #: its feet on the pitch against the foot ground positions saw on that
    #: side; ``support``: the feet's centre against the ground projection
    #: (no foot of both on the pitch: in the air, or the feet unseen).
    matched: Literal["contact_feet", "support"] | None = None
    #: The root before alignment.
    before_m: Vector3
    #: The pitch position it is compared with.
    target_pitch_m: Point2 | None
    #: Horizontal distance from the root to the target, before alignment.
    offset_m: float | None
    #: ``exact``: the root is the pitch position by construction; ``kept``:
    #: the reconstruction's own placement kept; ``moved``: translated onto
    #: the target (``applied_m``).
    mode: Literal["exact", "kept", "moved"]
    applied_m: Vector3 = (0.0, 0.0, 0.0)


class Correction(_Model):
    """Step 5: a check of the object's scale, height or orientation."""

    kind: Literal["scale", "height", "orientation"]
    #: The change was made (``False``: only reported).
    applied: bool
    detail: str


class WorldBody(_Model):
    """A person's reconstructed body (``bodies_{approach}.json``)."""

    approach: BodyApproach
    #: The mesh's name in the approach's glTF file. Its vertices are
    #: stored in world metres already (``to_world`` applied); the scene
    #: adds ``scene_offset_m``.
    mesh: str
    #: The frame the body was estimated in, and the similarity that took it
    #: to the stored mesh: approach A's camera-frame mesh scaled along the
    #: rays (and moved, ``anchored``); approach C's posed body model; B is
    #: fitted in the world (identity). ``None``: not recorded (an older record).
    source_frame: CoordinateFrame
    to_world: WorldTransform | None
    #: Steps 4-5's translation of the stored mesh (zero: none).
    scene_offset_m: Vector3 = (0.0, 0.0, 0.0)
    stature_m: float
    #: The body's size against the body model's own (A and C).
    scale: float | None = None
    #: Quality score of the reconstruction (0-1), when summarised.
    quality: float | None = None


# --- goals ----------------------------------------------------------------------


class GoalMember(_Model):
    """One bar of a goal: a cylinder along a centreline."""

    #: ``post_top`` / ``post_bottom`` (the posts nearer the top and bottom
    #: touchlines), ``crossbar``; the net's supports: ``roof_bar_*``,
    #: ``rear_upright_*``, ``ground_bar_*``, ``back_ground_bar``.
    name: str
    kind: Literal["post", "crossbar", "support"]
    a_m: Vector3
    b_m: Vector3
    diameter_m: float
    #: Fixed by the Laws of the Game (posts, crossbar); ``False``: assumed.
    standard: bool


class GoalNetPanel(_Model):
    """A flat panel of the net: four corners in order."""

    name: Literal["roof", "back", "side_top", "side_bottom"]
    corners_m: list[Vector3]


class GoalNet(_Model):
    """The net (assumed: the Laws do not fix it): a box from the back of the
    posts and crossbar."""

    #: Behind the goal line: the roof's back edge and the back's foot.
    depth_top_m: float
    depth_bottom_m: float
    #: The strings' spacing.
    mesh_m: float
    panels: list[GoalNetPanel]
    #: The strings across the panels: segments in world metres.
    lines: list[tuple[Vector3, Vector3]]


class WorldGoal(_Model):
    """A goal, anchored to the pitch: on its goal line, centred across the
    width, the net away from the pitch."""

    side: Side
    goal_line_x_m: float
    #: The middle of the goal mouth on the goal line, on the pitch.
    centre_m: Vector3
    #: From the goal line into the net.
    outward: Vector3
    #: Between the posts' inner edges, and from the pitch to the crossbar's lower edge.
    width_m: float
    height_m: float
    members: list[GoalMember]
    net: GoalNet


# --- people ---------------------------------------------------------------------


class GroundProjection(_Model):
    """Where a person is on the pitch: the pitch point under their support,
    from their feet (``ground_positions``), from their track while they are
    in the air (under the line from take-off to landing), or from the
    user's click. It is not their body: a jumping player's feet and pelvis
    are above it, and it stays where it is while they are in the air."""

    pitch_m: Point2
    #: That point drawn in the frame (where they meet, or would meet, the pitch).
    image: Point2 | None
    #: ``feet``, ``mask``, ``hips``, ``box``, ``temporal`` (from the
    #: track), ``clicked``.
    method: str
    uncertainty_m: float | None = None
    #: Off the ground, from the person's track (``None``: one frame cannot tell).
    airborne: bool | None = None
    #: The lower foot's height above the pitch while airborne (m).
    airborne_height_m: float | None = None


class RootTransform(_Model):
    """The body's root frame in the world: its origin at the pelvis, upright,
    turned to the body's facing. Axes (columns of ``rotation``): ``x``
    left, ``y`` up, ``z`` forward, the body's own; a point ``q`` in the
    root frame is at ``origin_m + rotation @ q`` in the world. The pose is
    the joints in the world (``WorldObject.pose``); in the root frame they
    are ``rotation.T @ (joint - origin_m)``."""

    origin_m: Vector3
    rotation: Matrix3
    #: Heading on the pitch (0° towards +x, 90° towards +z): the torso's
    #: forward direction (hips and shoulders) made horizontal. ``None``: the
    #: torso could not give one (then ``rotation`` is the world's axes).
    facing_deg: float | None
    #: ``summary``: the reconstruction's summary; ``joints``: worked out
    #: here from the joints (a record without a summary).
    facing_source: Literal["summary", "joints"] | None
    #: The pelvis's height above the pitch and above the lowest foot.
    pelvis_height_m: float
    pelvis_above_feet_m: float | None
    #: The trunk's angle from vertical (pelvis to neck).
    trunk_lean_deg: float | None = None


class WorldFoot(_Model):
    """One foot of a placed body against the foot ground positions saw."""

    side: Side
    #: The body's foot after placement: the horizontal centre of its ankle,
    #: heel and toes, at its lowest point (the sole).
    position_m: Vector3
    height_m: float
    #: Within ``FOOT_CONTACT_M`` of the pitch: a ground contact.
    on_ground: bool
    #: The pitch under the foot ground positions saw on this side (the
    #: other side when ``swapped``), and the horizontal distance to it.
    contact_pitch_m: Point2 | None = None
    contact_offset_m: float | None = None
    swapped: bool = False
    #: Used to align the body (``align=ground``) or to measure its offset.
    used: bool = False


class WorldJoint(_Model):
    """One landmark of the placed body, in world metres."""

    name: str
    position_m: Vector3
    #: The summary's confidence level of the landmark (``high``, ``medium``,
    #: ``low``), when summarised.
    level: str | None = None


# --- the ball ---------------------------------------------------------------------

#: ``ground``: on the pitch (rolling or still); ``airborne``: in the air;
#: ``unknown``: assumed on the ground, nothing measured it.
BallState = Literal["ground", "airborne", "unknown"]
#: ``ground_plane``: its ray at the ball's radius above the pitch;
#: ``trajectory``: the fitted path through neighbouring frames;
#: ``contact``: over the player it is on at the incident frame (no path to
#: read); ``manual``: the user's height; ``manual_point_under``: the user's
#: click on the pitch point under the ball.
BallMethod = Literal["ground_plane", "trajectory", "contact", "manual", "manual_point_under"]


class BallHypothesis(_Model):
    """One reading of the ball's height at the incident frame."""

    #: ``ground_plane``: on the pitch; ``size``: the depth its apparent size
    #: gives; ``contact``: over the player it is on; ``rolling`` /
    #: ``ballistic``: a path fitted through the neighbouring frames (on the
    #: pitch, or in free flight under gravity).
    kind: Literal["ground_plane", "size", "contact", "rolling", "ballistic"]
    #: The centre's height above the pitch, and its one-sigma error (m).
    height_m: float | None
    sigma_m: float | None = None
    #: Where it puts the ball's centre, on the incident frame's ray.
    position_m: Vector3 | None = None
    #: ``contact``: whom it is on.
    key: str | None = None
    detail: str


class BallPathPoint(_Model):
    frame_index: int
    #: Seconds from the incident frame.
    time_s: float
    #: The fitted centre (world m).
    position_m: Vector3
    #: Whether the ball was detected in that frame (evidence), and the fit's
    #: reprojection error there (px).
    observed: bool
    error_px: float | None = None


class BallChange(_Model):
    """Where the ball's path changes: a bounce, or a touch and whose."""

    #: Seconds from the incident frame.
    time_s: float
    kind: Literal["bounce", "touch"]
    #: Who touches it and with what, when somebody is there.
    key: str | None = None
    part: str | None = None


class BallAlternative(_Model):
    """Another height the ball's path may have, and its chance."""

    height_m: float
    sigma_m: float
    probability: float


class BallTrajectory(_Model):
    """A path fitted to the ball's detections in neighbouring frames, each
    through its own frame's camera (the camera track)."""

    #: ``ballistic`` when any piece flies.
    model: Literal["rolling", "ballistic"]
    #: The pieces, in order, joined where they change (``changes``, one fewer).
    #: ``rolling``: on the pitch, slowed by friction and the air; ``ballistic``:
    #: free flight, under gravity and air drag.
    pieces: list[Literal["rolling", "ballistic"]]
    changes: list[BallChange] = []
    #: The change nearest the incident frame (the ball is played), seconds from it.
    break_s: float | None = None
    frames: tuple[int, int]
    observations: int
    #: Root mean square reprojection error over the detections kept (px).
    rms_px: float
    #: Detections off the path (more than 6 px; left out of ``rms_px``).
    outliers: int
    #: Twice the log odds that the ball is off the pitch at the incident frame, over
    #: every path that fits (on the scale of a difference of BIC): positive favours
    #: the air.
    flight_evidence: float
    #: The fitted centre at the incident frame, its velocity and speed.
    position_m: Vector3
    velocity_m_s: Vector3
    speed_m_s: float
    path: list[BallPathPoint]


class BallReconstruction(_Model):
    """The ball's centre in 3D at the incident frame, and the evidence."""

    state: BallState
    method: BallMethod
    #: The centre's height above the pitch and its one-sigma error (m).
    height_m: float
    sigma_m: float | None = None
    #: The system's own reading, whatever the user set.
    automatic_state: BallState
    automatic_height_m: float
    automatic_sigma_m: float | None = None
    #: The chance that it is off the pitch, over every path that fits its detections
    #: (``None``: no path), and the heights that stay possible beside the one given.
    off_pitch: float | None = None
    alternatives: list[BallAlternative] = []
    hypotheses: list[BallHypothesis] = []
    trajectory: BallTrajectory | None = None
    notes: list[str] = []


class WorldObject(_Model):
    #: The selection's key: detection ID, ``man_###``, or ``ball``.
    key: str
    kind: Literal["person", "ball"]
    class_name: str | None = None
    team: int | None = None
    # 1. image
    image: Point2 | None
    # 2. source frame
    source_frame: CoordinateFrame
    # 3. into the world
    #: How the position was found: a ``ground_positions`` method (``feet``,
    #: ``mask``, ``hips``, ``box``), ``clicked``, ``ray_at_height`` (the
    #: ball's ray at its height), or ``body`` (the reconstruction).
    method: str
    to_world: WorldTransform | None = None
    # 4. root alignment
    alignment: RootAlignment
    # 5. corrections
    corrections: list[Correction] = []
    # 6. final world coordinates of the root
    position_m: Vector3
    pitch_m: Point2
    height_m: float
    #: Heading on the pitch (0° towards +x, 90° towards +z), when known.
    facing_deg: float | None = None
    #: One-sigma horizontal uncertainty (m), when known.
    uncertainty_m: float | None = None
    body: WorldBody | None = None
    #: A person's ground projection, kept apart from their body: the pitch
    #: point under them, which a jump does not move.
    ground: GroundProjection | None = None
    #: A person with a body: its root frame (pelvis, facing), its feet
    #: against the ground contacts, and its joints, all after placement.
    root: RootTransform | None = None
    feet: list[WorldFoot] = []
    pose: list[WorldJoint] = []
    #: The ball's 3D reading and its evidence.
    ball: BallReconstruction | None = None
    notes: list[str] = []


# --- reprojection ------------------------------------------------------------------

#: One projected point against what the frame shows there:
#: ``agrees``: within ``AGREE_FRACTION`` of the person's height (the 2D
#: model's own error, mostly); ``off``: within ``FAR_FRACTION``; ``far``:
#: beyond it, more than the 2D model's error explains; ``weak``: the 2D
#: landmark is below the confidence the comparison needs (shown, not
#: counted); ``unobserved``: the frame gives no such point; ``outside``:
#: projected outside the frame; ``behind``: behind the camera.
PointStatus = Literal["agrees", "off", "far", "weak", "unobserved", "outside", "behind"]
#: ``consistent``: the reconstruction reproduces the player in the frame;
#: ``check``: partly (a group or a share of joints off); ``inconsistent``:
#: it does not; ``unchecked``: too little in the frame to compare.
ReprojectionVerdict = Literal["consistent", "check", "inconsistent", "unchecked"]


class PointReprojection(_Model):
    """One point of the reconstruction projected into the frame against the
    point the frame shows (a 2D landmark, or the feet for a person with no body)."""

    #: A canonical landmark (``pose.landmarks``), or ``ground_point`` (the
    #: person's ground position, for one with no body).
    name: str
    #: ``head``, ``shoulders``, ... (``pose.landmarks.GROUPS``), or ``ground``.
    group: str
    #: The world point projected through the recording camera (lens
    #: included): frame pixels. ``None``: behind the camera.
    predicted_px: Point2 | None
    #: What the frame shows: the 2D landmark (``None``: the frame gives none).
    observed_px: Point2 | None = None
    #: The 2D landmark's confidence.
    observed_confidence: float | None = None
    #: Distance between the two (px), and over the person's size in the
    #: frame (``PersonReprojection.size_px``).
    error_px: float | None = None
    error_fraction: float | None = None
    status: PointStatus
    #: The 3D joint's own confidence level (the reconstruction's summary).
    level: str | None = None


class GroupReprojection(_Model):
    """The compared points of one body region."""

    group: str
    count: int
    median_px: float | None
    median_fraction: float | None
    #: The worst compared point of the group.
    worst: str | None
    status: PointStatus | None


class ReprojectionFit(_Model):
    """The compared points' disagreement split in three (projected against
    observed, about their centroids): a shift of the whole figure
    (placement: where the body stands, or its height above the pitch), a
    difference in size (depth along the rays, or stature), and what is left
    (the pose itself)."""

    #: Projected centroid minus observed centroid (px; ``v`` positive: the
    #: reconstruction is drawn lower in the frame than the player).
    offset_px: Point2
    offset_fraction: float
    #: Projected spread over observed spread (1: the same size).
    scale: float
    #: Median distance left after removing the shift and the size (px, and
    #: over the height).
    residual_px: float
    residual_fraction: float


class BoxReprojection(_Model):
    """The reconstruction's extent in the frame (its mesh, else its joints;
    cut to the frame, as the box is) against the detection's box. Positive:
    the reconstruction reaches further (above the top, below the bottom,
    left of the left side, right of the right side)."""

    #: ``mesh`` or ``joints``.
    source: Literal["mesh", "joints"]
    predicted: tuple[float, float, float, float]
    observed: tuple[float, float, float, float]
    top_px: float
    bottom_px: float
    left_px: float
    right_px: float
    #: Predicted height over observed height.
    height_ratio: float


class LabelReprojection(_Model):
    """The reconstruction against hand-labelled landmarks of the same person
    (``pose.labels``): truth nobody fitted to. The 2D model's landmarks are
    scored against the same labels, to tell a 3D error from a 2D one."""

    task_id: str
    count: int
    median_px: float | None
    median_fraction: float | None
    #: The 2D model's landmarks against the same labels.
    landmarks_count: int
    landmarks_median_px: float | None
    landmarks_median_fraction: float | None
    points: list[PointReprojection]


class PersonReprojection(_Model):
    """One person of the world scene drawn back into the frame."""

    key: str
    #: ``body``: the placed body's joints and mesh; ``ground``: no body, only
    #: the ground position (its point on the pitch under the person).
    source: Literal["body", "ground"]
    #: The person's size in the frame (px), which the fractions are of: the
    #: longer side of their detection box (their height when upright; their
    #: length when diving or lying).
    size_px: float | None
    points: list[PointReprojection]
    groups: list[GroupReprojection]
    #: Points compared (2D landmarks confident enough), their median error.
    count: int
    median_px: float | None
    median_fraction: float | None
    #: Share of the compared points further than ``FAR_FRACTION``.
    far_share: float | None
    worst: str | None
    fit: ReprojectionFit | None = None
    box: BoxReprojection | None = None
    #: The mesh drawn into the frame against the detector's mask (people
    #: nearer the camera left out): intersection over union.
    silhouette_iou: float | None = None
    #: The reconstruction's own scores when it was fitted, before the world
    #: scene placed it: what the placement changed.
    fit_median_px: float | None = None
    fit_silhouette_iou: float | None = None
    #: The world scene's move of the body (alignment and height corrections, m).
    scene_shift_m: float | None = None
    labels: LabelReprojection | None = None
    verdict: ReprojectionVerdict
    #: The compared joints' median error with the 2D landmarks' left and
    #: right exchanged, when that is much smaller: the 2D model swapped them,
    #: or the body faces the other way. Reported, not applied.
    swapped_median_px: float | None = None
    #: Why, in words: what disagrees, and what kind of error it looks like.
    reasons: list[str] = []


class BallReprojection(_Model):
    """The ball's 3D centre drawn back into the frame against its detection."""

    predicted_px: Point2 | None
    observed_px: Point2
    error_px: float | None
    #: The ball's apparent diameter at its 3D position (a 0.22 m ball) and
    #: the detection's: their ratio checks the ball's depth along its ray.
    predicted_diameter_px: float | None
    observed_diameter_px: float | None
    size_ratio: float | None
    #: Its path's fit through the neighbouring frames (rms, px), when read.
    path_rms_px: float | None = None
    verdict: ReprojectionVerdict
    reasons: list[str] = []


class ReprojectionThresholds(_Model):
    """The thresholds used, as fractions of the person's height in the frame."""

    agree_fraction: float
    far_fraction: float
    min_confidence: float
    #: A ball's size ratio within ``exp(±ball_log_ratio)`` agrees.
    ball_log_ratio: float


class SceneReprojection(_Model):
    """Every object of the world scene projected back through the recording
    camera and compared with what the frame shows. A consistency check, not
    a proof: different 3D bodies can draw the same 2D figure, and the 2D
    landmarks are a model's (the bodies were fitted to them); the detection
    boxes, masks and hand labels are evidence the fits did not use as targets."""

    #: The observed 2D landmarks: their model, and where they came from
    #: (``pose_landmarks``: the incident frame's 2D landmarks;
    #: ``ground_positions``: the ground positions' own keypoints).
    landmark_model: str | None
    landmark_source: Literal["pose_landmarks", "ground_positions"] | None
    thresholds: ReprojectionThresholds
    people: list[PersonReprojection]
    ball: BallReprojection | None = None
    #: How many people got each verdict.
    verdicts: dict[str, int]
    notes: list[str] = []

    def person(self, key: str) -> PersonReprojection | None:
        return next((p for p in self.people if p.key == key), None)


class WorldScene(_Model):
    schema_version: Literal[1] = SCHEMA_VERSION
    axes: WorldAxes = WorldAxes()
    dimensions: PitchDimensions
    #: Which of the pitch's length and width are known, and the end the
    #: frame shows (``None``: treated as known, as before this was kept).
    #: With the length not known, the halfway line and the far end are drawn
    #: as assumed.
    pitch: PitchKnowledge | None = None
    #: ``camera``: positions through the full camera; ``homography``: the
    #: calibration has only its ground homography (heights approximate, no
    #: bodies).
    projection: Literal["camera", "homography"]
    camera: WorldCamera | None = None
    #: Both goals, from the pitch's dimensions (empty in older records).
    goals: list[WorldGoal] = []
    align: AlignMode = "image"
    #: The bodies used, when any.
    approach: BodyApproach | None = None
    objects: list[WorldObject]
    warnings: list[str] = []

    def object(self, key: str) -> WorldObject | None:
        return next((o for o in self.objects if o.key == key), None)


# --- coherence ---------------------------------------------------------------------

#: ``warning``: very likely a mistake in the scene; ``info``: worth a look.
CheckSeverity = Literal["warning", "info"]
CheckKind = Literal["overlap", "off_pitch", "below_ground", "floating", "stature", "body_offset",
                    "reprojection", "ball_height", "ball_unknown", "camera"]


class SceneCheck(_Model):
    """One thing in the scene that does not fit with the rest
    (``world.coherence``): rules of thumb, not measured error rates."""

    kind: CheckKind
    severity: CheckSeverity
    #: The objects concerned (``camera`` for the recording camera).
    keys: list[str]
    #: The measured value the rule compared (metres, or a count), when one.
    value: float | None = None
    detail: str

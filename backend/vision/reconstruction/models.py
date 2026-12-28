"""Stored 3D body reconstructions of a frame's people.

The meshes themselves are in a binary glTF file beside the record
(``glb``); the record says what made them, where each body was put and
how well it agrees with the frame. Coordinates: world metres (``x`` along
the length, ``y`` up, ``z`` across) and frame pixels (``u, v`` from the
top-left corner, lens included).

``approach`` names the reconstruction style:

- ``appearance`` (approach A, ``FrameBodies``) is a learned body model's
  mesh, placed on the pitch through the calibration: realistic, but its
  pose and proportions are the model's guess where the frame does not
  show them;
- ``geometric`` (approach B, ``FrameSkeletons``) is a skeleton of the 2D
  landmarks fitted in 3D to the calibrated camera, the pitch and
  approximate human proportions, over neighbouring frames: its measured
  joints agree with the geometry, its uncertainty is kept, and it looks
  like a mannequin, not a person;
- ``hybrid`` (approach C, ``FrameHybrid``) is approach A's mesh, then
  fitted (its placement, size, orientation and, a little, its pose) to the
  2D landmarks, the pitch, the ground position and a stature prior: the
  same realistic body, corrected where the evidence allows.

Every approach's person carries the same ``summary`` (``PersonSummary``,
``reconstruction.summary``): method, ground position, scale, orientation,
each landmark's confidence and a quality score.
"""

from __future__ import annotations

from datetime import datetime
from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field

from ..world.models import WorldTransform

SCHEMA_VERSION = 1

Approach = Literal["appearance", "geometric", "hybrid"]
Point2 = tuple[float, float]
Vector3 = tuple[float, float, float]


class _Model(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")


class BodyModelInfo(_Model):
    name: str
    weights: str
    licence: str
    #: The parametric body the mesh is of (MHR: Meta's Momentum Human Rig).
    body_model: str
    device: str
    vertices: int
    faces: int
    #: The checkpoint takes a mask prompt.
    uses_mask: bool
    #: The checkpoint's own limit on keypoint clicks (0: no prompts).
    max_clicks: int


class PromptInfo(_Model):
    mode: Literal["none", "worst", "all"]
    #: The most clicks a person could get (``all``: every candidate landmark).
    max_clicks: int
    min_confidence: float
    stop_fraction: float
    #: The 2D landmarks' model (``pose_landmarks.json``), when there were any.
    landmark_model: str | None = None


class BodyPlacement(_Model):
    #: ``contact``: scaled along the camera's rays until the lowest point
    #: touches the pitch; ``anchored``: the model's own size, feet on the
    #: ground position (``reconstruction.placement``).
    mode: Literal["contact", "anchored"]
    #: Scale about the camera centre (1: the model's own size and depth).
    scale: float
    #: The scale ground contact needs; its distance from 1 is how far off
    #: the model's own depth was.
    contact_scale: float | None
    stature_m: float
    #: The model's own estimate of the person's standing height.
    model_stature_m: float
    #: The feet's horizontal centre.
    support_pitch_m: Point2
    #: The person's ground position (``ground_positions.json``), when known.
    ground_pitch_m: Point2 | None
    #: How that position was found (``feet``, ``hips``, ``mask``, ``box``,
    #: ``clicked``...), when known.
    ground_method: str | None = None
    ground_offset_m: float | None
    #: Height of the lowest point above the pitch.
    lowest_m: float
    #: Angle of the feet-to-neck line from the vertical (degrees).
    lean_deg: float | None
    #: The body model's camera-frame mesh to the placed (world) mesh: the
    #: calibration's rotation and centre, the scale about the centre, and
    #: ``anchored``'s shift (``world.transform``). ``None`` in older records.
    world_transform: WorldTransform | None = None


class LandmarkError(_Model):
    name: str
    error_px: float
    clicked: bool


class Reprojection(_Model):
    """The body's keypoints projected into the frame against the 2D landmarks."""

    count: int
    median_px: float | None
    #: ``median_px`` over the box height.
    median_fraction: float | None
    unclicked_count: int
    unclicked_median_px: float | None
    errors: list[LandmarkError]


# ------------------------------------------------- shared: summary, confidence

#: ``visible``: in the frame, in front; ``self_occluded``: behind the
#: person's own body (by the reconstruction); ``occluded``: behind another
#: person nearer the camera (their mask in the frame, or their
#: reconstructed body); ``outside``: outside the frame.
Visibility = Literal["visible", "self_occluded", "occluded", "outside"]
#: ``high``: seen, and where the frame shows it; ``medium``: weakly seen,
#: behind the own body, or a little off the 2D landmark; ``low``: hidden
#: behind another person, outside the frame or not found (placed by the
#: model or the priors), or far from where the frame shows it.
ConfidenceLevel = Literal["high", "medium", "low"]


class LandmarkConfidence(_Model):
    """How surely one body part of the reconstruction is where it is
    (``reconstruction.confidence``)."""

    name: str
    #: 0-1: the product of the factors below (see ``ConfidenceInfo``).
    confidence: float
    level: ConfidenceLevel
    visibility: Visibility
    #: The person in front of it (their key) when ``occluded``; the own
    #: body part in front when ``self_occluded`` (``left thigh``...).
    occluder: str | None = None
    #: The 2D model's confidence in its landmark (0 when it gave none).
    detector: float
    #: The reconstruction's projection from the 2D landmark, in box heights
    #: (when compared: the 2D landmark was confident enough).
    error_fraction: float | None = None
    #: Approach B: what saw the joint (``seen``, ``neighbours``, ``prior``)
    #: and its spread about the pelvis or to another solution (m).
    evidence: str | None = None
    spread_m: float | None = None
    #: The main reason it is not confident (``None`` when it is).
    reason: str | None = None


class QualityScore(_Model):
    """One number for the whole reconstruction of a person, from parts that
    need no 3D truth. A heuristic: the weights are not fitted to labels."""

    #: 0-1, the weighted mean of the available ``components``.
    score: float
    grade: Literal["good", "fair", "poor"]
    #: Each 0-1 (1: best): ``landmarks`` (mean landmark confidence),
    #: ``fit`` (projection vs 2D landmarks), ``silhouette`` (vs the mask),
    #: ``ground`` (feet vs ground position), ``plausibility`` (height and
    #: lean), ``placement`` (spread along the camera ray). Missing: not
    #: available for this person or approach.
    components: dict[str, float]
    #: The component that lowers the score most.
    weakest: str | None = None


class ReconstructionMethod(_Model):
    approach: Approach
    label: str
    #: The learned body model (approaches A and C), the 2D landmarks' model.
    body_model: str | None = None
    landmark_model: str | None = None
    #: How it was run (placement, window, offsets...), in words.
    details: list[str] = []


class GroundSummary(_Model):
    #: Where the feet are (their horizontal centre, pitch metres).
    support_pitch_m: Point2
    #: The person's ground position (``ground_positions.json`` or the
    #: user's placement), how it was found, and how far the feet are from it.
    ground_pitch_m: Point2 | None = None
    method: str | None = None
    offset_m: float | None = None
    lowest_m: float
    #: One-sigma spread of the body's position (approaches B and C).
    sigma_m: float | None = None


class ScaleSummary(_Model):
    stature_m: float
    stature_sigma_m: float | None = None
    #: The body model's own estimate of the height (approaches A and C), and
    #: the placed body's size against it.
    model_stature_m: float | None = None
    scale: float | None = None


class OrientationSummary(_Model):
    """Which way the torso faces, on the pitch: 0° towards +x (the right
    goal), 90° towards +z (the near touchline)."""

    facing_deg: float | None
    #: Angle of the trunk (pelvis to neck) and of the feet-to-neck line
    #: from the vertical.
    trunk_lean_deg: float | None
    lean_deg: float | None
    #: Mean confidence of the hips and shoulders the facing is taken from.
    confidence: float | None


class PersonSummary(_Model):
    """What every approach's person carries, the same way: how it was made,
    where it stands, its size and turn, how sure each body part is, and
    one quality score. The pose itself is ``keypoints_world`` (and the body
    model's ``params``); the mesh is the glTF node named ``mesh``, whose
    vertices carry their part's confidence (``_CONFIDENCE``)."""

    method: ReconstructionMethod
    ground: GroundSummary
    scale: ScaleSummary
    orientation: OrientationSummary
    landmarks: list[LandmarkConfidence]
    #: Mean confidence of the parts that count for offside (not the arms).
    offside_confidence: float | None
    quality: QualityScore


class ConfidenceInfo(_Model):
    """How the landmark confidences and quality scores were made."""

    #: ``confidence = detector * agreement * visibility * spread``, each 0-1.
    detector_full: float
    agreement_sigma: float
    visibility_factors: dict[str, float]
    spread_scale_m: float
    #: Confidence thresholds of the levels ``high`` and ``medium``.
    high: float
    medium: float
    quality_weights: dict[str, float]
    #: The meshes' vertices carry their part's confidence.
    vertex_confidence: bool


class PersonBody(_Model):
    #: The detection's ID (``det_000``).
    key: str
    class_name: str
    #: The mesh's name in the glTF file (the key).
    mesh: str
    box: tuple[float, float, float, float]
    #: Landmarks given to the model as clicks, in order.
    clicks: list[str]
    #: Why no clicks were given, when none were.
    prompt_note: str | None = None
    #: The refined mask was given to the model.
    masked: bool
    placement: BodyPlacement
    reprojection: Reprojection
    #: IoU of the mesh drawn into the frame and the refined mask (nearer
    #: people's pixels left out); ``None`` without a mask.
    silhouette_iou: float | None
    #: Canonical landmarks (``pose.landmarks``) of the body: world points,
    #: and the same projected into the frame; ``None`` where the body
    #: model has no such point (the top of the head).
    keypoints_world: list[Vector3 | None]
    keypoints_image: list[Point2 | None]
    #: The body model's parameters, for fitting later.
    params: dict[str, list[float]]
    notes: list[str] = []
    #: Method, ground, scale, orientation, landmark confidence, quality.
    summary: PersonSummary | None = None


class SkippedPerson(_Model):
    key: str
    reason: str


class FrameBodies(_Model):
    schema_version: int = SCHEMA_VERSION
    approach: Literal["appearance"]
    created_at: datetime
    width: int
    height: int
    model: BodyModelInfo
    prompts: PromptInfo
    #: The placement asked for (a person can fall back to the other; see
    #: their ``placement.mode``).
    placement: Literal["contact", "anchored"]
    people: list[PersonBody]
    skipped: list[SkippedPerson] = []
    #: Canonical landmark names, in the order of ``keypoints_world``.
    landmarks: list[str]
    elapsed_s: float
    confidence: ConfidenceInfo | None = None


# ------------------------------------------------------------ approach B


class GeometricSettingsInfo(_Model):
    """What approach B was run with (``reconstruction.geometric.problem``)."""

    #: ``E = sum of weight * term``: reprojection, bone, ground, pose, temporal.
    weights: dict[str, float]
    #: Neighbouring frames asked for on each side of the incident frame.
    window: int
    min_confidence: float
    pixel_sigma: float
    hypotheses: bool
    plausible_delta: float
    #: The other spreads and robust scales.
    values: dict[str, float]
    #: The bone groups' shares of the stature that differ from the
    #: template's, measured for this 2D model (``geometric.proportions``);
    #: ``None``: the template's throughout.
    proportions: dict[str, float] | None = None
    proportions_model: str | None = None


class WindowInfo(_Model):
    """Where the neighbouring frames came from, and why there were none."""

    #: Some person was fitted over more than the incident frame.
    used: bool
    reason: str | None = None
    #: The tracked people's keypoints (``player_track_poses.json``).
    landmark_model: str | None = None
    #: Frames each side asked for.
    window: int = 0


class SkeletonPlacement(_Model):
    stature_m: float
    stature_sigma_m: float | None
    #: The feet's horizontal centre.
    support_pitch_m: Point2
    ground_pitch_m: Point2 | None
    ground_method: str | None = None
    ground_offset_m: float | None
    lowest_m: float
    #: Angle of the feet-to-neck line from the vertical (degrees).
    lean_deg: float | None
    #: The pelvis's one-sigma spread along its camera ray, and overall: how
    #: surely the body as a whole is placed.
    depth_sigma_m: float | None
    sigma_m: float | None


Evidence = Literal["seen", "neighbours", "prior"]


class JointEstimate(_Model):
    name: str
    world_m: Vector3
    #: Projected into the incident frame (lens included).
    image: Point2 | None
    #: ``seen``: a usable 2D landmark in the incident frame; ``neighbours``:
    #: only in other frames of the window; ``prior``: in none (the joint is
    #: where the body's proportions and pose priors put it).
    evidence: Evidence
    #: Laplace one-sigma spread (m): overall, along the camera ray, and
    #: relative to the pelvis (the pose's shape rather than the body's place).
    sigma_m: float | None
    depth_sigma_m: float | None
    pose_sigma_m: float | None
    #: The farthest this joint is in a plausible alternative solution (m).
    ambiguity_m: float
    #: Distance to the incident frame's 2D landmark (px), when compared.
    error_px: float | None = None


class SkeletonAlternative(_Model):
    """Another 3D solution that fits nearly as well (``plausible_delta``)."""

    label: str
    #: Its energy minus the best one's (sum of squared spreads).
    energy_delta: float
    #: The joint that moves most, and how far (m).
    moved_joint: str
    moved_m: float
    keypoints_world: list[Vector3]


class PersonSkeleton(_Model):
    key: str
    class_name: str
    #: The mesh's name in the glTF file (the key): the mannequin.
    mesh: str
    box: tuple[float, float, float, float]
    #: The window's video frame indices, and the incident frame's place in it.
    frames: list[int]
    incident: int
    placement: SkeletonPlacement
    #: Each bone group's fitted length (m), shared by the window's frames.
    bone_lengths_m: dict[str, float]
    #: The terms' weighted energies at the best fit, and their sum.
    energies: dict[str, float]
    energy: float
    #: Which 2D left/right swap the best fit took (``None``: the labels as given).
    label_swap: str | None = None
    #: Each swap hypothesis's energy minus the best's (incident frame alone).
    swap_margins: dict[str, float] = {}
    reprojection: Reprojection
    joints: list[JointEstimate]
    #: As approach A: canonical landmarks in the world and projected.
    keypoints_world: list[Vector3 | None]
    keypoints_image: list[Point2 | None]
    #: Every frame of the window's joints (``frames`` order).
    window_keypoints: list[list[Vector3]]
    alternatives: list[SkeletonAlternative]
    elapsed_s: float
    notes: list[str] = []
    summary: PersonSummary | None = None


class FrameSkeletons(_Model):
    schema_version: int = SCHEMA_VERSION
    approach: Literal["geometric"]
    created_at: datetime
    width: int
    height: int
    settings: GeometricSettingsInfo
    #: The incident frame's 2D landmarks' model.
    landmark_model: str | None = None
    window: WindowInfo
    people: list[PersonSkeleton]
    skipped: list[SkippedPerson] = []
    landmarks: list[str]
    elapsed_s: float
    confidence: ConfidenceInfo | None = None


# ------------------------------------------------------------ approach C


class HybridSettingsInfo(_Model):
    """What approach C was fitted with (``reconstruction.hybrid.fit``)."""

    #: ``E = sum of weight * term``: reprojection, ground, stature, upright, pose.
    weights: dict[str, float]
    min_confidence: float
    pixel_sigma: float
    #: The other spreads and limits.
    values: dict[str, float]
    #: The body model's pose parameters the fit could change.
    free_pose_parameters: int
    #: The 2D model's vertical definition offsets taken off its landmarks
    #: (box heights, by landmark; ``hybrid.offsets``), and whose they are;
    #: ``None``: the landmarks as given.
    landmark_offsets: dict[str, float] | None = None
    offsets_model: str | None = None


class HybridPlacement(_Model):
    stature_m: float
    #: Laplace one-sigma of the stature, the body's centre along its camera
    #: ray, and its horizontal position: how far the evidence pins them.
    stature_sigma_m: float | None
    depth_sigma_m: float | None
    position_sigma_m: float | None
    #: The body model's own estimate of the person's standing height.
    model_stature_m: float
    #: The feet's horizontal centre.
    support_pitch_m: Point2
    ground_pitch_m: Point2 | None
    ground_method: str | None = None
    ground_offset_m: float | None
    lowest_m: float
    #: Angle of the feet-to-neck line from the vertical, as approach A.
    lean_deg: float | None
    #: Angle of the trunk (hips' middle to neck) from the vertical.
    trunk_lean_deg: float | None


class HybridStart(_Model):
    """Where the fit started: approach A's placement of the same estimate."""

    mode: Literal["contact", "anchored"]
    stature_m: float
    ground_offset_m: float | None
    lean_deg: float | None
    trunk_lean_deg: float | None
    lowest_m: float
    reprojection_median_px: float | None
    silhouette_iou: float | None
    #: The energy of the start, by term, and its sum.
    energies: dict[str, float]
    energy: float


class HybridCorrection(_Model):
    """What the fit changed, from the start."""

    #: How far the body's centre (the hips' middle) moved, and the part of
    #: it along the camera's ray (positive: away from the camera).
    moved_m: float
    along_ray_m: float
    #: The body's size against the start's (1: unchanged).
    scale: float
    #: The whole body's turn: in all, about the vertical (facing), and of
    #: its up direction (lean).
    rotation_deg: float
    facing_deg: float
    tilt_deg: float
    #: The pose's change, with the body's place, size and turn removed: the
    #: median and the largest landmark move (m), and which landmark.
    pose_median_m: float
    pose_max_m: float
    pose_max_landmark: str
    #: The pose parameters' change (degrees), root mean square and largest.
    pose_rms_deg: float
    pose_max_deg: float


class PersonSequenceInfo(_Model):
    """Approach C fitted over this person's neighbouring frames
    (``reconstruction.temporal``)."""

    #: The frames fitted together (indices in the video), the incident frame among them.
    frames: list[int]
    #: The person's one height over those frames, and approach A's heights
    #: in the same frames (median and spread): what one size replaced.
    stature_m: float
    per_frame_stature_m: float
    per_frame_stature_sd_m: float
    #: Median acceleration (m/s²) of the landmarks about the pelvis (the
    #: pose's jitter) and of the pelvis (the body's), approach A frame by
    #: frame and fitted.
    pose_accel_start: float | None = None
    pose_accel: float | None = None
    root_accel_start: float | None = None
    root_accel: float | None = None


class SequenceInfo(_Model):
    """Whether approach C used neighbouring frames, and from where."""

    used: bool
    reason: str | None = None
    #: Frames each side asked for.
    frames: int = 0
    #: The 2D landmark model run on the neighbouring frames.
    landmark_model: str | None = None
    #: The landmarks' acceleration spread of the fit (m/s²).
    accel_sigma: float | None = None
    #: Neighbouring frames read, and bodies estimated in them.
    frames_read: int = 0
    bodies: int = 0


class HiddenInfo(_Model):
    """Someone partly hidden behind another person, fitted with what other frames show
    of them (``hybrid.hidden``)."""

    #: The frames of their track in which they are in the clear (``[]``: there are none,
    #: or they could not be read), and their height by those.
    frames: list[int] = []
    stature_m: float | None = None
    stature_sigma_m: float | None = None


class PersonHybrid(_Model):
    key: str
    class_name: str
    #: The mesh's name in the glTF file (the key).
    mesh: str
    box: tuple[float, float, float, float]
    clicks: list[str]
    prompt_note: str | None = None
    masked: bool
    placement: HybridPlacement
    start: HybridStart
    correction: HybridCorrection
    #: The terms' weighted energies at the fit, and their sum.
    energies: dict[str, float]
    energy: float
    reprojection: Reprojection
    silhouette_iou: float | None
    keypoints_world: list[Vector3 | None]
    keypoints_image: list[Point2 | None]
    #: The fitted body model's parameters, and the similarity that puts the
    #: posed body in the world: ``world = pivot + scale * R (body - body_pivot)``.
    params: dict[str, list[float]]
    notes: list[str] = []
    #: Set when fitted over neighbouring frames.
    sequence: PersonSequenceInfo | None = None
    #: Set for someone partly hidden behind another person.
    hidden: HiddenInfo | None = None
    summary: PersonSummary | None = None


class FrameHybrid(_Model):
    schema_version: int = SCHEMA_VERSION
    approach: Literal["hybrid"]
    created_at: datetime
    width: int
    height: int
    model: BodyModelInfo
    prompts: PromptInfo
    settings: HybridSettingsInfo
    people: list[PersonHybrid]
    skipped: list[SkippedPerson] = []
    landmarks: list[str]
    #: The whole reconstruction, and the fit alone (body model excluded).
    elapsed_s: float
    fit_elapsed_s: float
    #: Energy evaluations the fit used (all people together). Both are of the
    #: people fitted this time: 0 when everyone's fit was known already.
    evaluations: int
    #: Fitted over neighbouring frames (``frames`` > 0), or why not.
    sequence: SequenceInfo | None = None
    confidence: ConfidenceInfo | None = None


FrameReconstruction = Annotated[FrameBodies | FrameSkeletons | FrameHybrid, Field(discriminator="approach")]

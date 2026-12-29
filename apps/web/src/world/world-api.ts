/**
 * Client for the world scene (the backend's `world`): every object of the
 * incident (people, their reconstructed bodies, the ball, the goals, the
 * recording camera) in the one world frame of the 3D scene, with how each
 * got there.
 *
 * World metres: x along the length from the left goal line, y up, z across
 * from the top touchline; a pitch point (x, z) is world (x, 0, z). Each
 * object keeps the steps it went through: where it was seen (`image`), the
 * frame its estimate was in (`source_frame`), how it was taken into the
 * world (`method`, `to_world`), its root against its pitch position
 * (`alignment`), the corrections made, and its final `position_m`.
 */
import type { BodyApproach } from '../bodies/bodies-api';
import type { PitchKnowledge, PitchSize, Point2, Vector3 } from '../selection/selection-api';
import { requestJson } from '../video/api';

export type CoordinateFrame = 'image' | 'undistorted' | 'camera' | 'body_model' | 'world' | 'pitch';
/** `image`: bodies stay where their reconstruction put them; `ground`: their feet are moved onto the ground positions. */
export type AlignMode = 'image' | 'ground';
export type Matrix3 = readonly [Vector3, Vector3, Vector3];

/** `world = scale · rotation · p + translation`. */
export interface WorldTransform {
  readonly scale: number;
  readonly rotation: Matrix3;
  readonly translation: Vector3;
}

/** What the recording camera sees: the rays through the frame's corners and the pitch inside the frame (lens included). */
export interface CameraFrustum {
  /** Unit world directions through the corners: top-left, top-right, bottom-right, bottom-left. */
  readonly corner_rays: readonly Vector3[];
  /** Where each corner's ray meets the pitch (null: above the horizon). */
  readonly corner_pitch_m: readonly (Point2 | null)[];
  /** The pitch plane inside the frame, cut to the pitch and `footprint_margin_m` round it: pitch (x, z). */
  readonly footprint_m: readonly Point2[];
  readonly footprint_margin_m: number;
  readonly horizon_in_frame: boolean;
}

/**
 * The recording camera (the calibration's). A world point P is at
 * p = R (P - C) in OpenCV camera axes (x right, y down, z forward), at the
 * undistorted pixel (focal p.x / p.z + cx, focal p.y / p.z + cy), and the
 * lens (division model about the frame centre o, s half the diagonal) puts
 * a frame pixel d at the undistorted o + (d - o) / (1 + k |(d - o) / s|²).
 */
export interface WorldCamera {
  readonly position_m: Vector3;
  /** R: world axes to camera axes (rows: the camera's right, down and forward in the world). */
  readonly rotation_world_to_camera: Matrix3;
  readonly forward: Vector3;
  readonly up: Vector3;
  readonly right: Vector3;
  /** Where the optical axis meets the pitch (null: above the horizon). */
  readonly target_m: Vector3 | null;
  readonly focal_px: number;
  readonly image_width: number;
  readonly image_height: number;
  readonly lens_k: number;
  readonly fov_deg: readonly [number, number];
  /** Null in older records: the frame centre. */
  readonly principal_point_px?: Point2 | null;
  readonly lens_model?: 'division';
  readonly pan_deg?: number | null;
  readonly tilt_deg?: number | null;
  readonly roll_deg?: number | null;
  readonly frustum?: CameraFrustum | null;
}

/** One bar of a goal: a cylinder along a centreline. */
export interface GoalMember {
  readonly name: string;
  readonly kind: 'post' | 'crossbar' | 'support';
  readonly a_m: Vector3;
  readonly b_m: Vector3;
  readonly diameter_m: number;
  /** Fixed by the Laws of the Game (posts, crossbar); false: assumed (the net's supports). */
  readonly standard: boolean;
}

export interface GoalNetPanel {
  readonly name: 'roof' | 'back' | 'side_top' | 'side_bottom';
  readonly corners_m: readonly Vector3[];
}

/** The net (assumed: a box from the back of the posts and crossbar). */
export interface GoalNet {
  readonly depth_top_m: number;
  readonly depth_bottom_m: number;
  readonly mesh_m: number;
  readonly panels: readonly GoalNetPanel[];
  /** The strings: segments in world metres. */
  readonly lines: readonly (readonly [Vector3, Vector3])[];
}

/** A goal anchored to the pitch: on its goal line, centred across the width, the net away from the pitch. */
export interface WorldGoal {
  readonly side: 'left' | 'right';
  readonly goal_line_x_m: number;
  readonly centre_m: Vector3;
  readonly outward: Vector3;
  readonly width_m: number;
  readonly height_m: number;
  readonly members: readonly GoalMember[];
  readonly net: GoalNet;
}

export interface RootAlignment {
  readonly root: 'feet' | 'ground_contact' | 'centre';
  /** What a body's feet were measured against: the feet ground positions saw, or the ground projection. */
  readonly matched?: 'contact_feet' | 'support' | null;
  readonly before_m: Vector3;
  readonly target_pitch_m: Point2 | null;
  readonly offset_m: number | null;
  readonly mode: 'exact' | 'kept' | 'moved';
  readonly applied_m: Vector3;
}

export interface Correction {
  readonly kind: 'scale' | 'height' | 'orientation';
  readonly applied: boolean;
  readonly detail: string;
}

export interface WorldBody {
  readonly approach: BodyApproach;
  /** The mesh in the approach's glTF file (already in world metres). */
  readonly mesh: string;
  readonly source_frame: CoordinateFrame;
  readonly to_world: WorldTransform | null;
  /** Added to the stored mesh by the scene's alignment and corrections. */
  readonly scene_offset_m: Vector3;
  readonly stature_m: number;
  readonly scale: number | null;
  readonly quality: number | null;
}

/**
 * Where a person is on the pitch: the pitch point under their support. It
 * is not their body: a jumping player's body is above it, and it stays put
 * while they are in the air.
 */
export interface GroundProjection {
  readonly pitch_m: Point2;
  readonly image: Point2 | null;
  readonly method: string;
  readonly uncertainty_m: number | null;
  /** Off the ground, from their track (null: no track, or one frame cannot tell). */
  readonly airborne: boolean | null;
  /** The lower foot's height while airborne (m). */
  readonly airborne_height_m: number | null;
}

/** The body's root frame: the pelvis, upright, turned to its facing (columns: left, up, forward). */
export interface RootTransform {
  readonly origin_m: Vector3;
  readonly rotation: Matrix3;
  readonly facing_deg: number | null;
  readonly facing_source: 'summary' | 'joints' | null;
  readonly pelvis_height_m: number;
  readonly pelvis_above_feet_m: number | null;
  readonly trunk_lean_deg: number | null;
}

export interface WorldFoot {
  readonly side: 'left' | 'right';
  /** The body's foot after placement: its sole. */
  readonly position_m: Vector3;
  readonly height_m: number;
  readonly on_ground: boolean;
  readonly contact_pitch_m: Point2 | null;
  readonly contact_offset_m: number | null;
  readonly swapped: boolean;
  readonly used: boolean;
}

export interface WorldJoint {
  readonly name: string;
  readonly position_m: Vector3;
  readonly level: string | null;
}

/** `ground`: on the pitch; `airborne`: in the air; `unknown`: assumed on the pitch, nothing measured it. */
export type BallState = 'ground' | 'airborne' | 'unknown';
/** `contact`: over the player it is on at the incident frame (no path to read). */
export type BallMethod = 'ground_plane' | 'trajectory' | 'contact' | 'manual' | 'manual_point_under';

/** One reading of the ball's height at the incident frame. */
export interface BallHypothesis {
  readonly kind: 'ground_plane' | 'size' | 'contact' | 'rolling' | 'ballistic';
  readonly height_m: number | null;
  readonly sigma_m: number | null;
  readonly position_m: Vector3 | null;
  readonly detail: string;
}

export interface BallPathPoint {
  readonly frame_index: number;
  readonly time_s: number;
  readonly position_m: Vector3;
  readonly observed: boolean;
  readonly error_px: number | null;
}

/** Where the ball's path changes: a bounce, or a touch, whose and with what. */
export interface BallChange {
  readonly time_s: number;
  readonly kind: 'bounce' | 'touch';
  readonly key: string | null;
  readonly part: string | null;
}

/** The ball's path fitted through its detections in neighbouring frames. */
export interface BallTrajectory {
  readonly model: 'rolling' | 'ballistic';
  readonly pieces: readonly ('rolling' | 'ballistic')[];
  /** Between the pieces, one fewer (absent in older records). */
  readonly changes?: readonly BallChange[];
  readonly break_s: number | null;
  readonly frames: readonly [number, number];
  readonly observations: number;
  readonly rms_px: number;
  readonly outliers: number;
  /** Twice the log odds that it is off the pitch: positive favours the air. */
  readonly flight_evidence: number;
  readonly position_m: Vector3;
  readonly velocity_m_s: Vector3;
  readonly speed_m_s: number;
  readonly path: readonly BallPathPoint[];
}

/** The ball's centre in 3D at the incident frame, and the evidence. */
export interface BallReconstruction {
  readonly state: BallState;
  readonly method: BallMethod;
  readonly height_m: number;
  readonly sigma_m: number | null;
  readonly automatic_state: BallState;
  readonly automatic_height_m: number;
  readonly automatic_sigma_m: number | null;
  /** The chance that it is off the pitch, and the other heights it may have. */
  readonly off_pitch?: number | null;
  readonly alternatives?: readonly { readonly height_m: number; readonly sigma_m: number; readonly probability: number }[];
  readonly hypotheses: readonly BallHypothesis[];
  readonly trajectory: BallTrajectory | null;
  readonly notes: readonly string[];
}

export interface WorldObject {
  readonly key: string;
  readonly kind: 'person' | 'ball';
  readonly class_name: string | null;
  readonly team: number | null;
  readonly image: Point2 | null;
  readonly source_frame: CoordinateFrame;
  readonly method: string;
  readonly to_world: WorldTransform | null;
  readonly alignment: RootAlignment;
  readonly corrections: readonly Correction[];
  /** The root's final world position: a person's feet on the pitch, the ball's centre. */
  readonly position_m: Vector3;
  readonly pitch_m: Point2;
  readonly height_m: number;
  /** 0° towards +x, 90° towards +z. */
  readonly facing_deg: number | null;
  readonly uncertainty_m: number | null;
  readonly body: WorldBody | null;
  /** A person's ground projection, kept apart from their body. */
  readonly ground?: GroundProjection | null;
  /** A person with a body: its root frame, its feet and its joints. */
  readonly root?: RootTransform | null;
  readonly feet?: readonly WorldFoot[];
  readonly pose?: readonly WorldJoint[];
  /** The ball's 3D reading. */
  readonly ball?: BallReconstruction | null;
  readonly notes: readonly string[];
}

export interface WorldScene {
  readonly schema_version: 1;
  readonly dimensions: PitchSize;
  /** Which of the length and width are known (missing: treated as known). */
  readonly pitch?: PitchKnowledge | null;
  readonly projection: 'camera' | 'homography';
  readonly camera: WorldCamera | null;
  /** Both goals, from the pitch's dimensions (missing in older records). */
  readonly goals?: readonly WorldGoal[];
  readonly align: AlignMode;
  readonly approach: BodyApproach | null;
  readonly objects: readonly WorldObject[];
  readonly warnings: readonly string[];
}

/**
 * One projected point against what the frame shows there. `agrees`: within
 * the agree threshold of the person's size (about the 2D model's own error);
 * `off`: within the far threshold; `far`: beyond it; `weak`: the 2D landmark
 * is not confident enough to compare (drawn, not counted); `unobserved`: the
 * frame gives no such point; `outside`: projected outside the frame;
 * `behind`: behind the camera.
 */
export type PointStatus = 'agrees' | 'off' | 'far' | 'weak' | 'unobserved' | 'outside' | 'behind';
/** Whether the reconstruction redraws the player: `unchecked` when the frame shows too little to compare. */
export type ReprojectionVerdict = 'consistent' | 'check' | 'inconsistent' | 'unchecked';

export interface PointReprojection {
  /** A canonical landmark, or `ground_point` (a person with no body). */
  readonly name: string;
  readonly group: string;
  /** The world point through the recording camera, lens included (frame px); null behind the camera. */
  readonly predicted_px: Point2 | null;
  /** The 2D landmark (null: none). */
  readonly observed_px: Point2 | null;
  readonly observed_confidence: number | null;
  readonly error_px: number | null;
  /** The error over the person's size in the frame. */
  readonly error_fraction: number | null;
  readonly status: PointStatus;
  /** The 3D joint's own confidence level. */
  readonly level: string | null;
}

export interface GroupReprojection {
  readonly group: string;
  readonly count: number;
  readonly median_px: number | null;
  readonly median_fraction: number | null;
  readonly worst: string | null;
  readonly status: PointStatus | null;
}

/** The disagreement split in three: a shift of the whole figure, a difference in size, the pose left over. */
export interface ReprojectionFit {
  /** Projected minus observed centroid (px; v positive: drawn lower). */
  readonly offset_px: Point2;
  readonly offset_fraction: number;
  readonly scale: number;
  readonly residual_px: number;
  readonly residual_fraction: number;
}

/** The reconstruction's extent in the frame against the detection's box (positive: reaches further out). */
export interface BoxReprojection {
  readonly source: 'mesh' | 'joints';
  readonly predicted: readonly [number, number, number, number];
  readonly observed: readonly [number, number, number, number];
  readonly top_px: number;
  readonly bottom_px: number;
  readonly left_px: number;
  readonly right_px: number;
  readonly height_ratio: number;
}

/** The reconstruction, and the 2D landmarks, against hand labels of the same person. */
export interface LabelReprojection {
  readonly task_id: string;
  readonly count: number;
  readonly median_px: number | null;
  readonly median_fraction: number | null;
  readonly landmarks_count: number;
  readonly landmarks_median_px: number | null;
  readonly landmarks_median_fraction: number | null;
  readonly points: readonly PointReprojection[];
}

export interface PersonReprojection {
  readonly key: string;
  /** `body`: the placed body's joints and mesh; `ground`: no body, its ground position only. */
  readonly source: 'body' | 'ground';
  /** The longer side of the detection box: the fractions are of it. */
  readonly size_px: number | null;
  readonly points: readonly PointReprojection[];
  readonly groups: readonly GroupReprojection[];
  readonly count: number;
  readonly median_px: number | null;
  readonly median_fraction: number | null;
  readonly far_share: number | null;
  readonly worst: string | null;
  readonly fit: ReprojectionFit | null;
  readonly box: BoxReprojection | null;
  /** The mesh against the detector's mask (people nearer the camera left out). */
  readonly silhouette_iou: number | null;
  /** The reconstruction's own landmark error when fitted, before the scene placed it. */
  readonly fit_median_px: number | null;
  readonly fit_silhouette_iou: number | null;
  /** The scene's move of the body (m). */
  readonly scene_shift_m: number | null;
  readonly labels: LabelReprojection | null;
  /** The median with the 2D landmarks' left and right exchanged, when much smaller (reported, not applied). */
  readonly swapped_median_px: number | null;
  readonly verdict: ReprojectionVerdict;
  readonly reasons: readonly string[];
}

export interface BallReprojection {
  readonly predicted_px: Point2 | null;
  readonly observed_px: Point2;
  readonly error_px: number | null;
  readonly predicted_diameter_px: number | null;
  readonly observed_diameter_px: number | null;
  readonly size_ratio: number | null;
  readonly path_rms_px: number | null;
  readonly verdict: ReprojectionVerdict;
  readonly reasons: readonly string[];
}

/**
 * The world scene drawn back through the recording camera and compared with
 * the frame. A consistency check, not a proof: other 3D bodies can draw the
 * same figure, and the bodies were fitted to these 2D landmarks.
 */
export interface SceneReprojection {
  readonly landmark_model: string | null;
  readonly landmark_source: 'pose_landmarks' | 'ground_positions' | null;
  readonly thresholds: {
    readonly agree_fraction: number;
    readonly far_fraction: number;
    readonly min_confidence: number;
    readonly ball_log_ratio: number;
  };
  readonly people: readonly PersonReprojection[];
  readonly ball: BallReprojection | null;
  readonly verdicts: Readonly<Record<ReprojectionVerdict, number>>;
  readonly notes: readonly string[];
}

export interface WorldStatus {
  readonly state: 'ready' | 'unavailable';
  readonly reason: string | null;
  readonly scene: WorldScene | null;
  /** The scene drawn back into the frame (null: no full camera). */
  readonly reprojection?: SceneReprojection | null;
  readonly stored_at: string | null;
  readonly stored_current: boolean | null;
}

export interface WorldOptions {
  /** The bodies to use (null: none). */
  readonly approach: BodyApproach | null;
  readonly align?: AlignMode;
}

function worldUrl(incidentId: string, { approach, align = 'image' }: WorldOptions): string {
  const query = new URLSearchParams({ align });
  if (approach !== null) query.set('approach', approach);
  return `/api/incidents/${encodeURIComponent(incidentId)}/world?${query}`;
}

/** The world scene as the incident's saved inputs give it now. */
export function getWorld(incidentId: string, options: WorldOptions, signal?: AbortSignal): Promise<WorldStatus> {
  return requestJson<WorldStatus>(worldUrl(incidentId, options), { signal });
}

/** The objects of a scene by key. */
export function objectsByKey(scene: WorldScene | null): Map<string, WorldObject> {
  return new Map((scene?.objects ?? []).map((o) => [o.key, o]));
}

/**
 * Client for the 3D bodies (the backend's `reconstruction`): a body mesh
 * for each person of the incident frame, put on the pitch through the
 * calibration. The meshes are one glTF binary file (world metres, `y` up,
 * one mesh per person named by their key); the record says where each body
 * was put and how well it agrees with the frame.
 *
 * Approach A (`appearance`): SAM 3D Body's mesh, prompted with the 2D
 * landmarks and the person's mask. It looks like a person; where the frame
 * hides a limb, the model guesses it.
 *
 * Approach B (`geometric`): the 2D landmarks fitted as a 3D skeleton to the
 * calibrated camera, the pitch and approximate proportions, over
 * neighbouring frames. Its mesh is a mannequin of rods and balls, thin
 * where a joint was not measured or another solution fits nearly as well.
 *
 * Approach C (`hybrid`): approach A's mesh, then moved, scaled, turned and
 * slightly re-posed to meet the 2D landmarks, the pitch, the ground
 * position, a height prior and an upright trunk. The record keeps the
 * start (A) beside the fit, and what changed.
 *
 * Every approach's person also carries the same `summary` (method, ground
 * position, scale, orientation, each landmark's confidence, a quality
 * score), and each mesh vertex its body part's confidence (`_CONFIDENCE`
 * in the glTF file).
 */
import { apiUrl } from '../api-url';
import type { Point2, Vector3 } from '../selection/selection-api';
import { requestJson } from '../video/api';
import type { WorldTransform } from '../world/world-api';

export type BodyApproach = 'appearance' | 'geometric' | 'hybrid';
export type PromptMode = 'worst' | 'all' | 'none';
export type PlacementMode = 'contact' | 'anchored';
export type BodyPeople = 'all' | 'roles';

export interface BodyModelInfo {
  readonly name: string;
  readonly weights: string;
  readonly licence: string;
  readonly body_model: string;
  readonly device: string;
  readonly vertices: number;
  readonly faces: number;
  readonly uses_mask: boolean;
  readonly max_clicks: number;
}

export interface BodyPlacement {
  readonly mode: PlacementMode;
  readonly scale: number;
  readonly contact_scale: number | null;
  readonly stature_m: number;
  readonly model_stature_m: number;
  readonly support_pitch_m: Point2;
  readonly ground_pitch_m: Point2 | null;
  readonly ground_method: string | null;
  readonly ground_offset_m: number | null;
  readonly lowest_m: number;
  readonly lean_deg: number | null;
  /** The model's camera-frame mesh to the placed mesh (absent in older records). */
  readonly world_transform?: WorldTransform | null;
}

export interface LandmarkError {
  readonly name: string;
  readonly error_px: number;
  readonly clicked: boolean;
}

export interface Reprojection {
  readonly count: number;
  readonly median_px: number | null;
  readonly median_fraction: number | null;
  readonly unclicked_count: number;
  readonly unclicked_median_px: number | null;
  readonly errors: readonly LandmarkError[];
}

export type Visibility = 'visible' | 'self_occluded' | 'occluded' | 'outside';
export type ConfidenceLevel = 'high' | 'medium' | 'low';

/** How surely one body part is where the reconstruction put it. */
export interface LandmarkConfidence {
  readonly name: string;
  /** 0-1: detector × agreement × visibility × spread. */
  readonly confidence: number;
  readonly level: ConfidenceLevel;
  readonly visibility: Visibility;
  /** The person in front of it (`occluded`), or the own body part (`self_occluded`). */
  readonly occluder: string | null;
  /** The 2D model's confidence in its landmark (0: none). */
  readonly detector: number;
  /** The projection from the 2D landmark, in box heights (when compared). */
  readonly error_fraction: number | null;
  /** Approach B: what saw the joint, and its spread (m). */
  readonly evidence: Evidence | null;
  readonly spread_m: number | null;
  /** The main reason it is not high (null when it is). */
  readonly reason: string | null;
}

export type QualityComponent = 'landmarks' | 'fit' | 'silhouette' | 'ground' | 'plausibility' | 'placement';

export interface QualityScore {
  readonly score: number;
  readonly grade: 'good' | 'fair' | 'poor';
  readonly components: Readonly<Partial<Record<QualityComponent, number>>>;
  readonly weakest: QualityComponent | null;
}

/** What every approach's person carries, the same way. */
export interface PersonSummary {
  readonly method: {
    readonly approach: BodyApproach;
    readonly label: string;
    readonly body_model: string | null;
    readonly landmark_model: string | null;
    readonly details: readonly string[];
  };
  readonly ground: {
    readonly support_pitch_m: Point2;
    readonly ground_pitch_m: Point2 | null;
    readonly method: string | null;
    readonly offset_m: number | null;
    readonly lowest_m: number;
    readonly sigma_m: number | null;
  };
  readonly scale: {
    readonly stature_m: number;
    readonly stature_sigma_m: number | null;
    readonly model_stature_m: number | null;
    readonly scale: number | null;
  };
  /** Facing on the pitch: 0° towards +x (the right goal), 90° towards +z (the near touchline). */
  readonly orientation: {
    readonly facing_deg: number | null;
    readonly trunk_lean_deg: number | null;
    readonly lean_deg: number | null;
    readonly confidence: number | null;
  };
  readonly landmarks: readonly LandmarkConfidence[];
  /** Mean confidence of the parts that count for offside (not the arms). */
  readonly offside_confidence: number | null;
  readonly quality: QualityScore;
}

/** How the confidences and quality scores were made. */
export interface ConfidenceInfo {
  readonly detector_full: number;
  readonly agreement_sigma: number;
  readonly visibility_factors: Readonly<Record<Visibility, number>>;
  readonly spread_scale_m: number;
  readonly high: number;
  readonly medium: number;
  readonly quality_weights: Readonly<Record<QualityComponent, number>>;
  readonly vertex_confidence: boolean;
}

export interface PersonBody {
  readonly key: string;
  readonly class_name: string;
  readonly mesh: string;
  readonly box: readonly [number, number, number, number];
  readonly clicks: readonly string[];
  readonly prompt_note: string | null;
  readonly masked: boolean;
  readonly placement: BodyPlacement;
  readonly reprojection: Reprojection;
  readonly silhouette_iou: number | null;
  readonly keypoints_world: readonly (Vector3 | null)[];
  readonly keypoints_image: readonly (Point2 | null)[];
  readonly notes: readonly string[];
  /** Missing in records made before the summaries. */
  readonly summary?: PersonSummary | null;
}

export interface FrameAppearance {
  readonly approach: 'appearance';
  readonly created_at: string;
  readonly width: number;
  readonly height: number;
  readonly model: BodyModelInfo;
  readonly prompts: {
    readonly mode: PromptMode;
    readonly max_clicks: number;
    readonly min_confidence: number;
    readonly stop_fraction: number;
    readonly landmark_model: string | null;
  };
  readonly placement: PlacementMode;
  readonly people: readonly PersonBody[];
  readonly skipped: readonly { readonly key: string; readonly reason: string }[];
  /** Canonical landmark names, in the order of `keypoints_world`. */
  readonly landmarks: readonly string[];
  readonly elapsed_s: number;
  readonly confidence?: ConfidenceInfo | null;
}

export type Evidence = 'seen' | 'neighbours' | 'prior';

export interface JointEstimate {
  readonly name: string;
  readonly world_m: Vector3;
  readonly image: Point2 | null;
  readonly evidence: Evidence;
  readonly sigma_m: number | null;
  readonly depth_sigma_m: number | null;
  readonly pose_sigma_m: number | null;
  readonly ambiguity_m: number;
  readonly error_px: number | null;
}

export interface SkeletonAlternative {
  readonly label: string;
  readonly energy_delta: number;
  readonly moved_joint: string;
  readonly moved_m: number;
  readonly keypoints_world: readonly Vector3[];
}

export interface SkeletonPlacement {
  readonly stature_m: number;
  readonly stature_sigma_m: number | null;
  readonly support_pitch_m: Point2;
  readonly ground_pitch_m: Point2 | null;
  readonly ground_method: string | null;
  readonly ground_offset_m: number | null;
  readonly lowest_m: number;
  readonly lean_deg: number | null;
  readonly depth_sigma_m: number | null;
  readonly sigma_m: number | null;
}

export type EnergyTerm = 'reprojection' | 'bone' | 'ground' | 'pose' | 'temporal';

export interface PersonSkeleton {
  readonly key: string;
  readonly class_name: string;
  readonly mesh: string;
  readonly box: readonly [number, number, number, number];
  readonly frames: readonly number[];
  readonly incident: number;
  readonly placement: SkeletonPlacement;
  readonly bone_lengths_m: Readonly<Record<string, number>>;
  readonly energies: Readonly<Record<EnergyTerm, number>>;
  readonly energy: number;
  readonly label_swap: string | null;
  readonly swap_margins: Readonly<Record<string, number>>;
  readonly reprojection: Reprojection;
  readonly joints: readonly JointEstimate[];
  readonly keypoints_world: readonly (Vector3 | null)[];
  readonly keypoints_image: readonly (Point2 | null)[];
  readonly window_keypoints: readonly (readonly Vector3[])[];
  readonly alternatives: readonly SkeletonAlternative[];
  readonly elapsed_s: number;
  readonly notes: readonly string[];
  readonly summary?: PersonSummary | null;
}

export interface FrameSkeletons {
  readonly approach: 'geometric';
  readonly created_at: string;
  readonly width: number;
  readonly height: number;
  readonly settings: {
    readonly weights: Readonly<Record<EnergyTerm, number>>;
    readonly window: number;
    readonly min_confidence: number;
    readonly pixel_sigma: number;
    readonly hypotheses: boolean;
    readonly plausible_delta: number;
    readonly values: Readonly<Record<string, number>>;
    /** Bone shares measured for the 2D model's keypoints (null: the template's). */
    readonly proportions?: Readonly<Record<string, number>> | null;
    readonly proportions_model?: string | null;
  };
  readonly landmark_model: string | null;
  readonly window: {
    readonly used: boolean;
    readonly reason: string | null;
    readonly landmark_model: string | null;
    readonly window: number;
  };
  readonly people: readonly PersonSkeleton[];
  readonly skipped: readonly { readonly key: string; readonly reason: string }[];
  readonly landmarks: readonly string[];
  readonly elapsed_s: number;
  readonly confidence?: ConfidenceInfo | null;
}

export type HybridTerm = 'reprojection' | 'ground' | 'stature' | 'upright' | 'pose';

export interface HybridPlacement {
  readonly stature_m: number;
  readonly stature_sigma_m: number | null;
  readonly depth_sigma_m: number | null;
  readonly position_sigma_m: number | null;
  readonly model_stature_m: number;
  readonly support_pitch_m: Point2;
  readonly ground_pitch_m: Point2 | null;
  readonly ground_method: string | null;
  readonly ground_offset_m: number | null;
  readonly lowest_m: number;
  readonly lean_deg: number | null;
  readonly trunk_lean_deg: number | null;
}

/** Where the fit started: approach A's placement of the same estimate. */
export interface HybridStart {
  readonly mode: PlacementMode;
  readonly stature_m: number;
  readonly ground_offset_m: number | null;
  readonly lean_deg: number | null;
  readonly trunk_lean_deg: number | null;
  readonly lowest_m: number;
  readonly reprojection_median_px: number | null;
  readonly silhouette_iou: number | null;
  readonly energies: Readonly<Record<HybridTerm, number>>;
  readonly energy: number;
}

/** What the fit changed from the start. */
export interface HybridCorrection {
  readonly moved_m: number;
  /** Positive: away from the camera. */
  readonly along_ray_m: number;
  readonly scale: number;
  readonly rotation_deg: number;
  readonly facing_deg: number;
  readonly tilt_deg: number;
  readonly pose_median_m: number;
  readonly pose_max_m: number;
  readonly pose_max_landmark: string;
  readonly pose_rms_deg: number;
  readonly pose_max_deg: number;
}

/** Someone partly hidden behind another player: their height and build are from frames in which they are in the clear. */
export interface HiddenInfo {
  /** Empty: there were none to use. */
  readonly frames: readonly number[];
  readonly stature_m: number | null;
  readonly stature_sigma_m: number | null;
}

export interface PersonHybrid {
  readonly key: string;
  readonly class_name: string;
  readonly mesh: string;
  readonly box: readonly [number, number, number, number];
  readonly clicks: readonly string[];
  readonly prompt_note: string | null;
  readonly masked: boolean;
  readonly placement: HybridPlacement;
  readonly start: HybridStart;
  readonly correction: HybridCorrection;
  readonly energies: Readonly<Record<HybridTerm, number>>;
  readonly energy: number;
  readonly reprojection: Reprojection;
  readonly silhouette_iou: number | null;
  readonly keypoints_world: readonly (Vector3 | null)[];
  readonly keypoints_image: readonly (Point2 | null)[];
  readonly notes: readonly string[];
  /** Set when fitted over neighbouring frames. */
  readonly sequence?: PersonSequenceInfo | null;
  readonly hidden?: HiddenInfo | null;
  readonly summary?: PersonSummary | null;
}

/** Approach C fitted over one person's neighbouring frames. */
export interface PersonSequenceInfo {
  readonly frames: readonly number[];
  readonly stature_m: number;
  readonly per_frame_stature_m: number;
  readonly per_frame_stature_sd_m: number;
  readonly pose_accel_start: number | null;
  readonly pose_accel: number | null;
  readonly root_accel_start: number | null;
  readonly root_accel: number | null;
}

/** Whether approach C used neighbouring frames, and why not. */
export interface SequenceInfo {
  readonly used: boolean;
  readonly reason: string | null;
  readonly frames: number;
  readonly landmark_model: string | null;
  readonly accel_sigma: number | null;
  readonly frames_read: number;
  readonly bodies: number;
}

export interface FrameHybrid {
  readonly approach: 'hybrid';
  readonly created_at: string;
  readonly width: number;
  readonly height: number;
  readonly model: BodyModelInfo;
  readonly prompts: FrameAppearance['prompts'];
  readonly settings: {
    readonly weights: Readonly<Record<HybridTerm, number>>;
    readonly min_confidence: number;
    readonly pixel_sigma: number;
    readonly values: Readonly<Record<string, number>>;
    readonly free_pose_parameters: number;
    readonly landmark_offsets?: Readonly<Record<string, number>> | null;
    readonly offsets_model?: string | null;
  };
  readonly people: readonly PersonHybrid[];
  readonly skipped: readonly { readonly key: string; readonly reason: string }[];
  readonly landmarks: readonly string[];
  readonly elapsed_s: number;
  readonly fit_elapsed_s: number;
  readonly evaluations: number;
  readonly sequence?: SequenceInfo | null;
  readonly confidence?: ConfidenceInfo | null;
}

export type FrameBodies = FrameAppearance | FrameSkeletons | FrameHybrid;

/** Any approach's people, for what they share (key, mesh, feet, projected keypoints). */
export function bodyPeople(result: FrameBodies): readonly (PersonBody | PersonSkeleton | PersonHybrid)[] {
  return result.people;
}

export interface BodyRecord {
  readonly incident_id: string;
  readonly created_at: string;
  readonly people: BodyPeople;
  readonly landmarks_created_at: string | null;
  readonly ground_positions_created_at: string | null;
  /** Made quickly from this frame alone, only to look at (absent in older records). */
  readonly preview?: boolean;
  readonly result: FrameBodies;
}

export interface BodyStatus {
  readonly state: 'none' | 'current' | 'stale';
  readonly approach: BodyApproach;
  readonly record: BodyRecord | null;
  readonly reason: string | null;
}

export interface BodyModelEntry {
  readonly name: string;
  readonly weights: string;
  readonly licence: string;
  readonly approach: BodyApproach;
  readonly default: boolean;
  readonly installed: boolean;
  readonly available: boolean;
  readonly reason: string | null;
}

export interface ReconstructOptions {
  readonly people?: BodyPeople;
  // Approach A.
  readonly model?: string;
  readonly prompts?: PromptMode;
  readonly placement?: PlacementMode;
  readonly mask?: boolean;
  // Approach B: neighbouring frames each side, the hypotheses, the energy's weights.
  readonly window?: number;
  readonly hypotheses?: boolean;
  /** `measured`: the bone proportions measured for the 2D model (when there are); `template`: the template's. */
  readonly proportions?: 'measured' | 'template';
  readonly w_reprojection?: number;
  readonly w_bone?: number;
  readonly w_ground?: number;
  readonly w_pose?: number;
  readonly w_temporal?: number;
  // Approach C (with `model`, `prompts`, `mask`, `w_reprojection`, `w_ground`, `w_pose`).
  readonly w_stature?: number;
  readonly w_upright?: number;
  /** `measured`: the 2D model's definition offsets against the body model (when measured); `none`: the landmarks as given. */
  readonly offsets?: 'measured' | 'none';
  /** Neighbouring frames each side to fit each person over (0: the incident frame alone). */
  readonly frames?: number;
}

export const APPROACH_LABEL: Record<BodyApproach, string> = {
  appearance: 'A: appearance first (SAM 3D Body)',
  geometric: 'B: geometry first (fitted skeleton)',
  hybrid: 'C: hybrid (SAM 3D Body fitted to the geometry)',
};

export const HYBRID_TERMS: readonly HybridTerm[] = ['reprojection', 'ground', 'stature', 'upright', 'pose'];

export const ENERGY_TERMS: readonly EnergyTerm[] = ['reprojection', 'bone', 'ground', 'pose', 'temporal'];

const bodiesUrl = (incidentId: string) => `/api/incidents/${encodeURIComponent(incidentId)}/bodies`;

export function getBodyModels(signal?: AbortSignal): Promise<BodyModelEntry[]> {
  return requestJson<BodyModelEntry[]>('/api/body/models', { signal });
}

export function getBodies(incidentId: string, approach: BodyApproach = 'appearance', signal?: AbortSignal): Promise<BodyStatus> {
  return requestJson<BodyStatus>(`${bodiesUrl(incidentId)}?approach=${approach}`, { signal });
}

/** Reconstruct the incident frame's people; the result and meshes are saved. */
export function reconstructBodies(
  incidentId: string,
  approach: BodyApproach = 'appearance',
  options: ReconstructOptions = {},
): Promise<BodyRecord> {
  const query = new URLSearchParams({ approach });
  for (const [k, v] of Object.entries(options)) {
    if (v !== undefined) query.set(k, String(v));
  }
  return requestJson<BodyRecord>(`${bodiesUrl(incidentId)}?${query.toString()}`, { method: 'POST' });
}

/** The meshes of one reconstruction; `version` (its time) defeats the browser cache. */
export function bodyMeshUrl(incidentId: string, approach: BodyApproach, version: string): string {
  return apiUrl(`${bodiesUrl(incidentId)}/${approach}.glb?v=${encodeURIComponent(version)}`);
}

export const PROMPT_LABEL: Record<PromptMode, string> = {
  worst: 'One at a time, worst first',
  all: 'All at once',
  none: 'None',
};

export const PLACEMENT_LABEL: Record<PlacementMode, string> = {
  contact: 'Feet on the pitch (image-exact)',
  anchored: 'Model’s size, at the ground position',
};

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
 */
import type { Point2, Vector3 } from '../selection/selection-api';
import { requestJson } from '../video/api';

export type BodyApproach = 'appearance';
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
}

export interface FrameBodies {
  readonly approach: BodyApproach;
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
}

export interface BodyRecord {
  readonly incident_id: string;
  readonly created_at: string;
  readonly people: BodyPeople;
  readonly landmarks_created_at: string | null;
  readonly ground_positions_created_at: string | null;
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
  readonly model?: string;
  readonly prompts?: PromptMode;
  readonly placement?: PlacementMode;
  readonly people?: BodyPeople;
  readonly mask?: boolean;
}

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
  return `${bodiesUrl(incidentId)}/${approach}.glb?v=${encodeURIComponent(version)}`;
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

/**
 * Body landmarks of the incident frame's detected people (the backend's
 * `backend.vision.pose`): one 2D point per canonical landmark (head, neck,
 * shoulders, elbows, wrists, hips, knees, ankles, feet), keyed by detection
 * ID, each person checked against their detection.
 */
import { requestJson } from '../video/api';

export type LandmarkSource = 'model' | 'derived' | 'missing';
export type AssociationStatus = 'clear' | 'crowded' | 'sparse' | 'doubtful';

export interface LandmarkModelInfo {
  readonly name: string;
  readonly family: 'heatmap' | 'simcc';
  readonly weights: string;
  readonly licence: string;
  readonly trained_on: string;
  readonly keypoint_format: string;
  readonly input_size: readonly [number, number];
  readonly device: string;
  readonly flip_test: boolean;
  readonly landmarks: readonly string[];
  readonly sources: readonly LandmarkSource[];
  readonly confidence_threshold: number;
}

export interface LandmarkAssociation {
  readonly status: AssociationStatus;
  readonly on_person: number;
  readonly on_others: number;
  readonly overlap: number;
  readonly span: number;
  readonly reference: 'mask' | 'box';
}

export interface PersonLandmarks {
  readonly id: string;
  /** `[u, v, confidence]` per landmark, in `LandmarkModelInfo.landmarks` order; null when the model cannot give it. */
  readonly points: readonly (readonly [number, number, number] | null)[];
  readonly seen: number;
  readonly association: LandmarkAssociation;
}

export interface FrameLandmarks {
  readonly created_at: string;
  readonly width: number;
  readonly height: number;
  readonly model: LandmarkModelInfo;
  readonly people: readonly PersonLandmarks[];
  readonly elapsed_s: number;
}

export interface FrameLandmarkRecord {
  readonly incident_id: string;
  readonly created_at: string;
  readonly result: FrameLandmarks;
}

export interface FrameLandmarkStatus {
  readonly state: 'none' | 'current' | 'stale';
  readonly record: FrameLandmarkRecord | null;
}

export interface PoseModelEntry {
  readonly name: string;
  readonly keypoint_format: string;
  readonly licence: string;
  readonly confidence_threshold: number;
  readonly missing: readonly string[];
  readonly default: boolean;
  readonly installed: boolean;
}

const frameUrl = (incidentId: string) => `/api/incidents/${encodeURIComponent(incidentId)}/pose-landmarks`;

export function getPoseModels(signal?: AbortSignal): Promise<PoseModelEntry[]> {
  return requestJson<PoseModelEntry[]>('/api/pose/models', { signal });
}

export function getFrameLandmarks(incidentId: string, signal?: AbortSignal): Promise<FrameLandmarkStatus> {
  return requestJson<FrameLandmarkStatus>(frameUrl(incidentId), { signal });
}

/** Find the incident frame's people's landmarks with `model`; the result is saved. */
export function estimateFrameLandmarks(incidentId: string, model?: string): Promise<FrameLandmarkRecord> {
  const query = model ? `?model=${encodeURIComponent(model)}` : '';
  return requestJson<FrameLandmarkRecord>(`${frameUrl(incidentId)}${query}`, { method: 'POST' });
}

/** Lines between landmarks (as `backend.vision.pose.landmarks.BONES`). */
export const BONES: readonly (readonly [string, string])[] = [
  ['head_top', 'nose'], ['nose', 'neck'], ['left_eye', 'nose'], ['right_eye', 'nose'],
  ['left_ear', 'left_eye'], ['right_ear', 'right_eye'],
  ['neck', 'left_shoulder'], ['neck', 'right_shoulder'],
  ['left_shoulder', 'left_elbow'], ['left_elbow', 'left_wrist'],
  ['right_shoulder', 'right_elbow'], ['right_elbow', 'right_wrist'],
  ['neck', 'pelvis'], ['pelvis', 'left_hip'], ['pelvis', 'right_hip'],
  ['left_hip', 'left_knee'], ['left_knee', 'left_ankle'],
  ['right_hip', 'right_knee'], ['right_knee', 'right_ankle'],
  ['left_ankle', 'left_heel'], ['left_heel', 'left_big_toe'], ['left_heel', 'left_small_toe'],
  ['left_big_toe', 'left_small_toe'],
  ['right_ankle', 'right_heel'], ['right_heel', 'right_big_toe'], ['right_heel', 'right_small_toe'],
  ['right_big_toe', 'right_small_toe'],
];

/** Left side orange, right side blue, the middle white. */
export function sideColour(name: string): string {
  if (name.startsWith('left_')) return '#ff8c00';
  if (name.startsWith('right_')) return '#00a0ff';
  return '#ffffff';
}

export const STATUS_LABEL: Record<AssociationStatus, string> = {
  clear: 'clear',
  crowded: 'crowded (overlapped, landmarks on them)',
  sparse: 'too few landmarks seen to tell',
  doubtful: 'doubtful (landmarks off the person)',
};

export function countByStatus(people: readonly PersonLandmarks[]): Record<AssociationStatus, number> {
  const out: Record<AssociationStatus, number> = { clear: 0, crowded: 0, sparse: 0, doubtful: 0 };
  for (const p of people) out[p.association.status] += 1;
  return out;
}

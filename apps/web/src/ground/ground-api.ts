/**
 * Client for ground positions (the backend's `ground_positions`): where each
 * detected or tracked person stands on the pitch, found from their feet
 * (body keypoints) rather than the bottom of their box, with fallbacks
 * (mask, hips, box, or along the track) when the feet are hidden.
 *
 * Pitch coordinates are metres: `x` along the length from the left goal
 * line, `z` across from the top touchline. Image points are source pixels.
 */
import { requestJson } from '../video/api';

export type GroundMethod = 'feet' | 'temporal' | 'mask' | 'hips' | 'box';
export type GroundConfidence = 'high' | 'medium' | 'low';

export interface FootPosition {
  readonly side: 'left' | 'right';
  readonly keypoints: readonly string[];
  /** Where the foot meets (or would meet) the pitch in the image. */
  readonly image: readonly [number, number];
  /** The pitch under the foot. */
  readonly pitch_m: readonly [number, number];
  /** The foot itself: `[x, height, z]`; `null` when one frame cannot tell its height. */
  readonly world_m: readonly [number, number, number] | null;
  /** On the pitch (`true`), lifted (`false`), or unknown from one frame (`null`). */
  readonly planted: boolean | null;
  readonly height_m: number | null;
}

export interface GroundPosition {
  /** The detection's ID. */
  readonly id: string;
  readonly method: GroundMethod;
  /** The ground position drawn into the image. */
  readonly image: readonly [number, number];
  /** The horizontal ground projection. */
  readonly pitch_m: readonly [number, number];
  readonly covariance_m2: readonly [readonly [number, number], readonly [number, number]];
  /** One-sigma error in the worst direction (m). */
  readonly uncertainty_m: number;
  readonly confidence: GroundConfidence;
  readonly feet_count: number;
  readonly feet: readonly FootPosition[];
  /** Off the ground; `null`: one frame cannot tell. */
  readonly airborne: boolean | null;
  readonly airborne_height_m: number | null;
  readonly notes: readonly string[];
}

export interface PoseModelInfo {
  readonly architecture: string;
  readonly weights: string;
  readonly device: string;
  readonly keypoints: readonly string[];
}

export interface FrameGroundPositions {
  readonly schema_version: 1;
  readonly created_at: string;
  readonly width: number;
  readonly height: number;
  readonly pose_model: PoseModelInfo;
  readonly projection: { readonly kind: 'camera' | 'homography'; readonly camera_position_m: readonly number[] | null };
  readonly positions: readonly GroundPosition[];
  readonly warnings: readonly string[];
  readonly elapsed_s: number;
}

export interface FrameGroundRecord {
  readonly incident_id: string;
  readonly created_at: string;
  readonly detections_created_at: string;
  readonly detections_corrected_at: string | null;
  readonly calibration_updated_at: string;
  readonly result: FrameGroundPositions;
}

/** `stale`: the detections or the calibration changed since. */
export interface FrameGroundStatus {
  readonly state: 'none' | 'current' | 'stale';
  readonly record: FrameGroundRecord | null;
}

export interface TrackGroundPosition {
  readonly track_id: number;
  readonly frame_index: number;
  readonly time_s: number;
  readonly position: GroundPosition;
}

export interface AirborneSpan {
  readonly track_id: number;
  readonly take_off_frame: number;
  readonly landing_frame: number;
  readonly duration_s: number;
  readonly peak_height_m: number;
  readonly take_off_m: readonly [number, number];
  readonly landing_m: readonly [number, number];
}

export interface TrackGroundPositions {
  readonly schema_version: 1;
  readonly created_at: string;
  readonly calibrated_frames: number;
  readonly frames: number;
  readonly positions: readonly TrackGroundPosition[];
  readonly airborne: readonly AirborneSpan[];
  readonly warnings: readonly string[];
}

export interface TrackGroundRecord {
  readonly incident_id: string;
  readonly created_at: string;
  readonly tracks_created_at: string;
  readonly camera_track_created_at: string;
  readonly result: TrackGroundPositions;
}

/** `unavailable`: `reason` says what is missing (tracks, a camera track). */
export interface TrackGroundStatus {
  readonly state: 'none' | 'current' | 'stale' | 'unavailable';
  readonly reason: string | null;
  readonly record: TrackGroundRecord | null;
}

const frameUrl = (incidentId: string) => `/api/incidents/${encodeURIComponent(incidentId)}/ground-positions`;
const trackUrl = (incidentId: string) =>
  `/api/incidents/${encodeURIComponent(incidentId)}/player-tracks/ground-positions`;

export function getFrameGround(incidentId: string, signal?: AbortSignal): Promise<FrameGroundStatus> {
  return requestJson<FrameGroundStatus>(frameUrl(incidentId), { signal });
}

/** Estimate the incident frame's people's ground positions; the result is saved. */
export function estimateFrameGround(incidentId: string): Promise<FrameGroundRecord> {
  return requestJson<FrameGroundRecord>(frameUrl(incidentId), { method: 'POST' });
}

export function getTrackGround(incidentId: string, signal?: AbortSignal): Promise<TrackGroundStatus> {
  return requestJson<TrackGroundStatus>(trackUrl(incidentId), { signal });
}

/** Compute the tracked people's ground positions from their keypoints and the camera track. */
export function estimateTrackGround(incidentId: string): Promise<TrackGroundRecord> {
  return requestJson<TrackGroundRecord>(trackUrl(incidentId), { method: 'POST' });
}

export const CONFIDENCE_COLOUR: Record<GroundConfidence, string> = {
  high: '#3ddc84',
  medium: '#ffb000',
  low: '#ff5c5c',
};

export const METHOD_LABEL: Record<GroundMethod, string> = {
  feet: 'feet',
  temporal: 'along the track',
  mask: 'mask',
  hips: 'hips',
  box: 'box bottom',
};

/** How a count of positions was found: "from the feet", "filled along the track". */
export const METHOD_PHRASE: Record<GroundMethod, string> = {
  feet: 'from the feet',
  temporal: 'filled along the track',
  mask: 'from the mask',
  hips: 'from the hips',
  box: 'from the box bottom',
};

/** "x 52.3, z 31.0 m ±0.12". */
export function formatPitch(p: GroundPosition): string {
  return `x ${p.pitch_m[0].toFixed(1)}, z ${p.pitch_m[1].toFixed(1)} m ±${p.uncertainty_m.toFixed(2)}`;
}

/** Positions by frame index, each frame's by track ID. */
export function positionsByFrame(result: TrackGroundPositions | null | undefined): Map<number, Map<number, GroundPosition>> {
  const out = new Map<number, Map<number, GroundPosition>>();
  for (const p of result?.positions ?? []) {
    let frame = out.get(p.frame_index);
    if (frame === undefined) {
      frame = new Map();
      out.set(p.frame_index, frame);
    }
    frame.set(p.track_id, p.position);
  }
  return out;
}

/** How many positions each method gave. */
export function countByMethod(positions: readonly GroundPosition[]): Map<GroundMethod, number> {
  const out = new Map<GroundMethod, number>();
  for (const p of positions) out.set(p.method, (out.get(p.method) ?? 0) + 1);
  return out;
}

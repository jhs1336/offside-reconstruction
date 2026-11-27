/**
 * Client for tracking the people through the frames around an incident
 * (see the backend's `tracking` and `player_tracking`). Every observation
 * is a track ID, a frame (video frame index, PTS and seconds) and the
 * detection in that frame's source pixels; a track is one person's
 * observations under one ID.
 */
import type { Detection, DetectionClass, DetectorInfo } from '../detection/detection-api';
import { requestJson } from './api';

export type TrackerName = 'botsort' | 'bytetrack';

export interface PlayerTrackRequest {
  readonly video_id: string;
  readonly before_s?: number;
  readonly after_s?: number;
  readonly tracker?: TrackerName;
}

export interface TrackObservation {
  readonly track_id: number;
  readonly frame_index: number;
  readonly pts: number;
  readonly time_s: number;
  readonly detection: Detection;
}

export interface PlayerTrack {
  readonly track_id: number;
  readonly class_name: DetectionClass;
  readonly class_votes: Partial<Record<DetectionClass, number>>;
  readonly first_frame_index: number;
  readonly last_frame_index: number;
  readonly first_time_s: number;
  readonly last_time_s: number;
  readonly observations: number;
  readonly missing_frames: number;
  readonly mean_confidence: number;
}

export interface TrackedFrameInfo {
  readonly frame_index: number;
  readonly pts: number;
  readonly time_s: number;
  readonly detections: number;
  readonly tracked: number;
  readonly camera_motion: boolean;
  readonly reset: boolean;
}

export interface PlayerTracking {
  readonly schema_version: 1;
  readonly created_at: string;
  readonly tracker: { readonly name: TrackerName; readonly settings: Record<string, unknown> };
  readonly detector: DetectorInfo;
  readonly width: number;
  readonly height: number;
  readonly frames: readonly TrackedFrameInfo[];
  readonly tracks: readonly PlayerTrack[];
  readonly observations: readonly TrackObservation[];
  readonly warnings: readonly string[];
  readonly elapsed_s: number;
}

export interface PlayerTrackRecord {
  readonly schema_version: 1;
  readonly incident_id: string;
  readonly created_at: string;
  readonly video_id: string;
  readonly request: Required<PlayerTrackRequest>;
  readonly incident_frame_index: number;
  readonly cuts: readonly number[] | null;
  readonly result: PlayerTracking;
}

export interface PlayerTrackStatus {
  readonly state: 'none' | 'running' | 'done' | 'failed';
  readonly progress: { readonly done: number; readonly total: number } | null;
  readonly error: string | null;
  /** Left out while a job runs. */
  readonly record: PlayerTrackRecord | null;
}

const tracksUrl = (incidentId: string) => `/api/incidents/${encodeURIComponent(incidentId)}/player-tracks`;

export function getPlayerTracks(incidentId: string, signal?: AbortSignal): Promise<PlayerTrackStatus> {
  return requestJson<PlayerTrackStatus>(tracksUrl(incidentId), { signal });
}

export function startPlayerTracks(incidentId: string, body: PlayerTrackRequest): Promise<PlayerTrackStatus> {
  return requestJson<PlayerTrackStatus>(tracksUrl(incidentId), {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(body),
  });
}

export const TRACKER_LABEL: Record<TrackerName, string> = {
  botsort: 'BoT-SORT',
  bytetrack: 'ByteTrack',
};

/** Observations by PTS, for drawing the frame on screen. */
export function observationsByPts(result: PlayerTracking): Map<number, TrackObservation[]> {
  const out = new Map<number, TrackObservation[]>();
  for (const o of result.observations) {
    const list = out.get(o.pts);
    if (list) list.push(o);
    else out.set(o.pts, [o]);
  }
  return out;
}

/** A stable, well-separated colour per track ID (golden-ratio hues). */
export function trackColour(trackId: number): string {
  const hue = Math.round(((trackId * 0.618033988749895) % 1) * 360);
  return `hsl(${hue} 90% 60%)`;
}

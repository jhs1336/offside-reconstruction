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

/** A detected person on no track, in one frame. */
export interface FrameDetection {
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
  readonly tracker: {
    readonly name: TrackerName;
    readonly settings: Record<string, unknown>;
    /** The second pass by appearance (absent or null: not refined). */
    readonly refine?: Record<string, unknown> | null;
  };
  readonly detector: DetectorInfo;
  readonly width: number;
  readonly height: number;
  readonly frames: readonly TrackedFrameInfo[];
  readonly tracks: readonly PlayerTrack[];
  readonly observations: readonly TrackObservation[];
  /** Detected people on no track (missing in results made before they were kept). */
  readonly untracked?: readonly FrameDetection[];
  readonly warnings: readonly string[];
  readonly elapsed_s: number;
}

export type CorrectionAction = 'assign' | 'new' | 'remove';
export type CorrectionScope = 'frame' | 'forward';

/**
 * Put a detection on a track by hand: `assign` to `track_id`, a `new`
 * track, or `remove` from its track; `forward` swaps the rest of both
 * tracks from this frame on, `frame` changes this frame only.
 */
export interface TrackCorrectionRequest {
  readonly frame_index: number;
  readonly detection_id: string;
  readonly action: CorrectionAction;
  readonly track_id?: number | null;
  readonly scope: CorrectionScope;
}

export interface TrackCorrection {
  readonly frame_index: number;
  readonly detection_id: string;
  readonly box: Detection['box'];
  readonly action: CorrectionAction;
  readonly track_id: number | null;
  readonly scope: CorrectionScope;
  readonly from_track_id: number | null;
  readonly created_at: string;
}

export interface PlayerTrackRecord {
  readonly schema_version: 1;
  readonly incident_id: string;
  readonly created_at: string;
  readonly video_id: string;
  readonly request: Required<PlayerTrackRequest>;
  readonly incident_frame_index: number;
  readonly cuts: readonly number[] | null;
  /** The tracks, with `corrections` made. */
  readonly result: PlayerTracking;
  /** Hand corrections of which track a detection is on, oldest first. */
  readonly corrections?: readonly TrackCorrection[];
  readonly corrected_at?: string | null;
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

const correctionsUrl = (incidentId: string) => `${tracksUrl(incidentId)}/corrections`;

export function correctTrack(incidentId: string, body: TrackCorrectionRequest): Promise<PlayerTrackRecord> {
  return requestJson<PlayerTrackRecord>(correctionsUrl(incidentId), {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify(body),
  });
}

export function undoLastCorrection(incidentId: string): Promise<PlayerTrackRecord> {
  return requestJson<PlayerTrackRecord>(`${correctionsUrl(incidentId)}/last`, { method: 'DELETE' });
}

export function undoAllCorrections(incidentId: string): Promise<PlayerTrackRecord> {
  return requestJson<PlayerTrackRecord>(correctionsUrl(incidentId), { method: 'DELETE' });
}

/** What the tracks' teams and positions depend on: the run and its corrections. */
export function tracksVersion(record: PlayerTrackRecord | null | undefined): string | null {
  return record ? `${record.created_at}|${record.corrected_at ?? ''}` : null;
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

/** Untracked people by PTS, for drawing the frame on screen. */
export function untrackedByPts(result: PlayerTracking): Map<number, FrameDetection[]> {
  const out = new Map<number, FrameDetection[]>();
  for (const u of result.untracked ?? []) {
    const list = out.get(u.pts);
    if (list) list.push(u);
    else out.set(u.pts, [u]);
  }
  return out;
}

/** A person in the frame on screen: tracked (`trackId`) or not (`null`). */
export interface PickedPerson {
  readonly frameIndex: number;
  readonly detectionId: string;
  readonly trackId: number | null;
  readonly box: Detection['box'];
}

/**
 * The person under `point` (source pixels): the smallest box containing
 * it, tracked or not, with a little slack.
 */
export function personUnder(
  observations: readonly TrackObservation[],
  untracked: readonly FrameDetection[],
  point: { x: number; y: number },
  slack = 2,
): PickedPerson | null {
  const all: PickedPerson[] = [
    ...observations.map((o) => ({ frameIndex: o.frame_index, detectionId: o.detection.id, trackId: o.track_id, box: o.detection.box })),
    ...untracked.map((u) => ({ frameIndex: u.frame_index, detectionId: u.detection.id, trackId: null, box: u.detection.box })),
  ];
  const hits = all.filter(
    (p) =>
      point.x >= p.box.x_min - slack &&
      point.x <= p.box.x_max + slack &&
      point.y >= p.box.y_min - slack &&
      point.y <= p.box.y_max + slack,
  );
  const area = (p: PickedPerson) => (p.box.x_max - p.box.x_min) * (p.box.y_max - p.box.y_min);
  hits.sort((a, b) => area(a) - area(b));
  return hits[0] ?? null;
}

/** A stable, well-separated colour per track ID (golden-ratio hues). */
export function trackColour(trackId: number): string {
  const hue = Math.round(((trackId * 0.618033988749895) % 1) * 360);
  return `hsl(${hue} 90% 60%)`;
}

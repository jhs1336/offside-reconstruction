/**
 * Client for pass scans (the backend's `pass_scan`): every moment a player
 * touches the ball in a whole video or a stretch of it, found before any
 * incident exists. Frames are video positions; `contact_time` is the same
 * unit, continuous. Touches are suggestions: the user steps through the
 * frames around one and creates an incident at the frame they choose.
 */
import { requestJson } from '../video/api';

export type TouchKind = 'pass' | 'touch';

export interface TouchRecord {
  readonly id: string;
  readonly frame_index: number;
  readonly pts: number | null;
  readonly time_s: number | null;
  readonly contact_time: number;
  readonly frame_source: 'trajectory' | 'interaction' | 'spotter';
  /** Null for a touch the ball-action spotter found alone. */
  readonly trajectory_frame_index: number | null;
  /** Where the ball's paths meet; null when no ball was seen. */
  readonly point: readonly [number, number] | null;
  readonly confidence: number;
  readonly shown: boolean;
  readonly kind: TouchKind;
  readonly onset: boolean;
  readonly part: string | null;
  readonly toucher_box: readonly [number, number, number, number] | null;
  readonly distance: number | null;
  readonly speed_in_ms: number | null;
  readonly speed_out_ms: number | null;
  readonly angle_deg: number;
  readonly gain: number;
  /** The ball-action spotter's action there (PASS, CROSS, DRIVE...), and its score. */
  readonly action?: string | null;
  readonly spotter_score?: number | null;
}

export type ScanState = 'running' | 'stopping' | 'stopped' | 'done' | 'failed';

export interface PassScanProgress {
  readonly done_frames: number;
  readonly total_frames: number;
  readonly stage: string | null;
  readonly stage_done: number;
  readonly stage_total: number;
  readonly remaining_s: number | null;
}

export interface PassScanSummary {
  readonly id: string;
  readonly state: ScanState;
  readonly created_at: string;
  readonly first_frame_index: number;
  readonly last_frame_index: number;
  readonly first_time_s: number | null;
  readonly last_time_s: number | null;
  readonly whole_video: boolean;
  readonly progress: PassScanProgress;
  readonly touches: number;
  readonly shown: number;
  readonly error: string | null;
}

export interface PassScanRequest {
  readonly start_pts?: number | null;
  readonly end_pts?: number | null;
  readonly players?: boolean;
}

export interface PassScanRecord {
  readonly id: string;
  readonly video_id: string;
  readonly request: PassScanRequest;
  readonly first_frame_index: number;
  readonly last_frame_index: number;
  readonly chunk_frames: number;
  readonly done: readonly number[];
  readonly finished_at: string | null;
  readonly warnings: readonly string[];
}

export interface PassScanStatus {
  readonly scan: PassScanSummary;
  readonly record: PassScanRecord;
  readonly touches: readonly TouchRecord[];
  readonly cuts: readonly number[];
}

const scansUrl = (videoId: string) => `/api/videos/${encodeURIComponent(videoId)}/pass-scans`;
const post = (body?: unknown): RequestInit => ({
  method: 'POST',
  headers: { 'Content-Type': 'application/json' },
  body: body === undefined ? undefined : JSON.stringify(body),
});

export function startPassScan(videoId: string, body: PassScanRequest): Promise<PassScanStatus> {
  return requestJson<PassScanStatus>(scansUrl(videoId), post(body));
}

export function listPassScans(videoId: string, signal?: AbortSignal): Promise<{ scans: PassScanSummary[] }> {
  return requestJson<{ scans: PassScanSummary[] }>(scansUrl(videoId), { signal });
}

export function getPassScan(videoId: string, scanId: string, signal?: AbortSignal): Promise<PassScanStatus> {
  return requestJson<PassScanStatus>(`${scansUrl(videoId)}/${encodeURIComponent(scanId)}`, { signal });
}

export function stopPassScan(videoId: string, scanId: string): Promise<PassScanStatus> {
  return requestJson<PassScanStatus>(`${scansUrl(videoId)}/${encodeURIComponent(scanId)}/stop`, post());
}

export function resumePassScan(videoId: string, scanId: string): Promise<PassScanStatus> {
  return requestJson<PassScanStatus>(`${scansUrl(videoId)}/${encodeURIComponent(scanId)}/resume`, post());
}

export function deletePassScan(videoId: string, scanId: string): Promise<{ deleted: string }> {
  return requestJson<{ deleted: string }>(`${scansUrl(videoId)}/${encodeURIComponent(scanId)}`, {
    method: 'DELETE',
  });
}

export const PART_LABEL: Readonly<Record<string, string>> = {
  left_foot: 'left foot',
  right_foot: 'right foot',
  head: 'head',
  body: 'body',
};

/** A spotter action for people: "HIGH PASS" -> "High pass". */
export function actionLabel(action: string): string {
  const lower = action.toLowerCase();
  return lower.charAt(0).toUpperCase() + lower.slice(1);
}

/** The touches to list: in time order, filtered. */
export function visibleTouches(
  touches: readonly TouchRecord[],
  { passesOnly, lowConfidence }: { passesOnly: boolean; lowConfidence: boolean },
): TouchRecord[] {
  return touches
    .filter((t) => (lowConfidence || t.shown) && (!passesOnly || t.kind === 'pass'))
    .sort((a, b) => a.contact_time - b.contact_time);
}

export function isActive(state: ScanState): boolean {
  return state === 'running' || state === 'stopping';
}

export function formatDuration(seconds: number): string {
  if (seconds < 90) return `${Math.round(seconds)} s`;
  const minutes = Math.round(seconds / 60);
  if (minutes < 90) return `${minutes} min`;
  return `${Math.floor(minutes / 60)} h ${minutes % 60} min`;
}

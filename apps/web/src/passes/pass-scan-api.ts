/**
 * Client for pass scans (the backend's `pass_scan`): every moment a player
 * touches the ball in a whole video or a stretch of it, found before any
 * incident exists. Frames are video positions; `contact_time` is the same
 * unit, continuous. Touches are suggestions: the user steps through the
 * frames around one and creates an incident at the frame they choose.
 */
import { requestJson } from '../video/api';

export type TouchKind = 'pass' | 'touch';

/** One frame of a candidate's window (stage 2): how likely it is the contact frame, and why. */
export interface RefinedFrame {
  readonly frame_index: number;
  readonly probability: number;
  /** The ball's centre: the tracker's detection, a weak detection on its fitted path, or the path's prediction. */
  readonly ball: readonly [number, number] | null;
  readonly ball_source: 'detected' | 'weak' | 'path' | null;
  /** The toucher in this frame, their part nearest the ball, that part's keypoint and its distance (body heights). */
  readonly toucher_box: readonly [number, number, number, number] | null;
  readonly part: string | null;
  readonly part_point: readonly [number, number] | null;
  readonly distance: number | null;
  /** How likely the ball's path breaks in this frame (null: unknown). */
  readonly break_probability: number | null;
  readonly spotter: number | null;
}

/** Stage 2: every frame of the window around a candidate, ranked. */
export interface Refinement {
  readonly first_frame_index: number;
  readonly last_frame_index: number;
  readonly frames: readonly RefinedFrame[];
  /** The frames to step through, most likely first. */
  readonly candidates: readonly number[];
  readonly contact_time: number | null;
  readonly weak_detections: number;
  readonly model: string;
}

export interface TouchRecord {
  readonly id: string;
  readonly frame_index: number;
  readonly pts: number | null;
  readonly time_s: number | null;
  readonly contact_time: number;
  readonly frame_source: 'trajectory' | 'interaction' | 'spotter' | 'refined';
  /** Stage 1's frame, when stage 2 ranked the window (then `frame_index` is its most likely frame). */
  readonly stage1_frame_index?: number | null;
  readonly refinement?: Refinement | null;
  /** Null for a touch the ball-action spotter found alone. */
  readonly trajectory_frame_index: number | null;
  /** Where the ball's paths meet; null when no ball was seen. */
  readonly point: readonly [number, number] | null;
  readonly confidence: number;
  readonly shown: boolean;
  readonly kind: TouchKind;
  /** How likely it is a pass, and whether enough to offer it as one (null, or absent: not looked at). */
  readonly pass_confidence?: number | null;
  readonly likely_pass?: boolean | null;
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

type Box = readonly [number, number, number, number];
/** Someone who plays a pass or may get it. Boxes are in their own frame's pixels. */
export interface PassPerson {
  /** When the ball is played (null: not in view then), and where they were last looked at on its way. */
  readonly box: Box | null;
  readonly last_box: Box;
  readonly last_frame_index: number;
  readonly team: 0 | 1 | null;
  /** Their team's shirt. */
  readonly colour: string | null;
}

/** A pass: a touch whose ball went on to someone else. */
export interface PassRecord {
  readonly id: string;
  /** The touch it starts with. */
  readonly touch_id: string;
  readonly frame_index: number;
  readonly time_s: number | null;
  /** The last frame of the ball's flight that was watched. */
  readonly end_frame_index: number;
  readonly end_time_s: number | null;
  /** Who had the ball next: a team-mate, one of the others, or nobody seen. */
  readonly outcome: 'received' | 'opponent' | 'unseen';
  readonly confidence: number;
  readonly shown: boolean;
  readonly passer: PassPerson;
  /** Who got it, else whom it was most likely for. */
  readonly receiver: PassPerson | null;
  readonly receiver_probability: number | null;
  /** The ball where it was seen on its way: in that frame's pixels, and in those of the frame it was played in. */
  readonly ball: readonly { readonly frame_index: number; readonly point: readonly [number, number]; readonly at_contact: readonly [number, number] }[];
}

export type ScanState = 'running' | 'stopping' | 'stopped' | 'done' | 'failed';

export interface PassScanProgress {
  readonly done_frames: number;
  readonly total_frames: number;
  readonly stage: string | null;
  readonly stage_done: number;
  readonly stage_total: number;
  /** How much of the whole search is done, 0 to 1 (null: not running, or it has not got going yet). */
  readonly share?: number | null;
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
  /** Likely passes (null: scanned before they were looked for). */
  readonly passes?: number | null;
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
  /** Null: scanned before they were looked for, or without the players. */
  readonly passes?: readonly PassRecord[] | null;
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

export interface PassScanList {
  readonly scans: PassScanSummary[];
  /** How long a frame took in the last searches (null: none tell). */
  readonly seconds_per_frame?: number | null;
}

export function listPassScans(videoId: string, signal?: AbortSignal): Promise<PassScanList> {
  return requestJson<PassScanList>(scansUrl(videoId), { signal });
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

/** A touch for people: "Pass · right foot · 12 m/s". */
export function touchLabel(t: TouchRecord): string {
  const part = t.part !== null ? (PART_LABEL[t.part] ?? t.part) : 'nobody seen';
  const speed = t.speed_out_ms !== null ? ` · ${Math.round(t.speed_out_ms)} m/s` : '';
  const what = t.action ? actionLabel(t.action) : t.kind === 'pass' ? 'Pass' : 'Touch';
  return `${what} · ${part}${speed}`;
}

/** Frames either side of a touch without ranked frames that still count as its own. */
export const UNRANKED_WINDOW = 3;

/** The frames a touch's contact frame is chosen from: its ranked window, or a few frames either side of it. */
export function touchWindow(touch: TouchRecord): { first: number; last: number } {
  const r = touch.refinement;
  return r
    ? { first: r.first_frame_index, last: r.last_frame_index }
    : { first: touch.frame_index - UNRANKED_WINDOW, last: touch.frame_index + UNRANKED_WINDOW };
}

/** The frame the system recommends as the contact frame: the most likely ranked one, or the touch's own. */
export function recommendedFrame(touch: TouchRecord): number {
  return touch.refinement?.candidates[0] ?? touch.frame_index;
}

/** The refined frame at `frame`, if `frame` is in the touch's window. */
export function refinedFrame(touch: TouchRecord, frame: number): RefinedFrame | null {
  const r = touch.refinement;
  if (!r || frame < r.first_frame_index || frame > r.last_frame_index) return null;
  return r.frames.find((f) => f.frame_index === frame) ?? null;
}

/** What a refined frame shows, for people: "right foot 0.03 body heights from the ball · ball seen". */
export function evidenceLabel(f: RefinedFrame): string {
  const parts: string[] = [];
  if (f.part !== null && f.distance !== null) {
    parts.push(`${PART_LABEL[f.part] ?? f.part} ${f.distance.toFixed(2)} body heights from the ball`);
  } else {
    parts.push('toucher not seen');
  }
  parts.push(
    f.ball_source === 'detected'
      ? 'ball seen'
      : f.ball_source === 'weak'
        ? 'ball seen faintly'
        : f.ball_source === 'path'
          ? 'ball hidden (path)'
          : 'no ball',
  );
  if (f.break_probability !== null && f.break_probability >= 0.2) {
    parts.push(`path breaks here (${Math.round(f.break_probability * 100)}%)`);
  }
  return parts.join(' · ');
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

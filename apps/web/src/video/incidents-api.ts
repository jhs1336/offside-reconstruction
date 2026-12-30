/**
 * Client for stored incidents. A new incident is identified only by video ID
 * and PTS; the backend works out every timing value from its own frame
 * index, so no rounded browser time is ever stored.
 */
import { apiUrl } from '../api-url';
import { requestJson, type Rational, type VideoSummary } from './api';

const BASE = '/api/incidents';
const incidentUrl = (id: string) => `${BASE}/${encodeURIComponent(id)}`;
const jsonInit = (method: string, body: unknown): RequestInit => ({
  method,
  headers: { 'Content-Type': 'application/json' },
  body: JSON.stringify(body),
});

export interface AnnotationPointInput {
  readonly label: string;
  /** Original-video pixel coordinates, origin at the top-left corner. */
  readonly x: number;
  readonly y: number;
}

export interface AnnotationPoint extends AnnotationPointInput {
  readonly id: string;
  readonly created_at: string;
  readonly source: 'manual';
}

export interface AnnotationsInput {
  readonly note: string;
  readonly points: readonly AnnotationPointInput[];
}

export interface Annotations {
  readonly note: string;
  readonly points: readonly AnnotationPoint[];
  readonly updated_at: string;
  readonly coordinate_frame: 'source_pixels_top_left';
}

export interface IncidentVideo {
  readonly video_id: string;
  readonly source_path: string;
  readonly file_name: string;
  readonly size_bytes: number;
  readonly container_format: string;
  readonly codec_name: string;
  readonly pixel_format: string | null;
  readonly width: number;
  readonly height: number;
  readonly stream_index: number;
}

export interface IncidentTiming {
  readonly pts: number;
  readonly time_base: Rational;
  /** Exact presentation time in seconds, "numerator/denominator". */
  readonly time_exact: string;
  readonly time_s: number;
  /** Position among decoded frames in presentation order, 0 = first. */
  readonly frame_index: number;
  readonly frame_count: number;
  readonly stream_start_pts: number | null;
  readonly first_frame_pts: number;
  readonly measured_frame_rate: number | null;
  readonly is_variable_frame_rate: boolean;
}

export interface IncidentRecord {
  readonly schema_version: 1;
  readonly id: string;
  readonly created_at: string;
  readonly selection_method: 'manual_frame_selection' | 'automatic_candidate_confirmed';
  /** The scan's suggested touch the frame was chosen from. */
  readonly candidate?: IncidentCandidate | null;
  readonly video: IncidentVideo;
  readonly timing: IncidentTiming;
  readonly frame_image: {
    readonly width: number;
    readonly height: number;
    readonly pixel_sha256: string;
  };
  readonly annotations: Annotations;
}

export interface IncidentSummary {
  readonly id: string;
  readonly created_at: string;
  readonly file_name: string;
  readonly pts: number;
  readonly time_s: number;
  readonly frame_index: number;
  readonly note_preview: string;
  readonly point_count: number;
  readonly selection_method?: IncidentRecord['selection_method'];
  /** What the user decided (null: nothing yet). */
  readonly decision?: 'offside' | 'onside' | 'unclear' | null;
  /** What the user called its project (null: nothing). */
  readonly name?: string | null;
}

export interface IncidentVerification {
  readonly status: 'probing' | 'matches' | 'mismatch' | 'failed';
  readonly video_id: string | null;
  readonly same_video: boolean;
  readonly same_pixels: boolean | null;
  readonly frame_index: number | null;
  readonly messages: readonly string[];
}

export interface IncidentCandidate {
  readonly scan_id: string;
  readonly touch_id: string;
  readonly suggested_frame_index: number;
  readonly suggested_pts: number | null;
  readonly confidence: number;
  readonly kind: string;
  readonly part: string | null;
  /** The frame chosen minus the one suggested. */
  readonly offset_frames: number;
  /** Stage 2, when the touch's frames were ranked: stage 1's frame, the frames listed and the chosen one's probability. */
  readonly stage1_frame_index?: number | null;
  readonly candidate_frames?: readonly number[];
  readonly chosen_probability?: number | null;
}

export function createIncident(
  videoId: string,
  pts: number,
  annotations: AnnotationsInput,
  candidate: { readonly scan_id: string; readonly touch_id: string } | null = null,
): Promise<IncidentRecord> {
  return requestJson<IncidentRecord>(
    BASE,
    jsonInit('POST', { video_id: videoId, pts, annotations, ...(candidate !== null ? { candidate } : {}) }),
  );
}

export function listIncidents(signal?: AbortSignal): Promise<IncidentSummary[]> {
  return requestJson<IncidentSummary[]>(BASE, { signal });
}

export function getIncident(id: string, signal?: AbortSignal): Promise<IncidentRecord> {
  return requestJson<IncidentRecord>(incidentUrl(id), { signal });
}

export function updateAnnotations(id: string, annotations: AnnotationsInput): Promise<IncidentRecord> {
  return requestJson<IncidentRecord>(`${incidentUrl(id)}/annotations`, jsonInit('PUT', annotations));
}

/** Load the incident's source video again. Poll the video until it is ready. */
export function openIncidentVideo(id: string): Promise<VideoSummary> {
  return requestJson<VideoSummary>(`${incidentUrl(id)}/open`, { method: 'POST' });
}

export function verifyIncident(id: string, videoId: string): Promise<IncidentVerification> {
  const query = new URLSearchParams({ video_id: videoId });
  return requestJson<IncidentVerification>(`${incidentUrl(id)}/verify?${query}`);
}

export function incidentFrameUrl(id: string): string {
  return apiUrl(`${incidentUrl(id)}/frame`);
}

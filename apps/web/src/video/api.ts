/**
 * Client for the local video API. In development Vite proxies `/api` to the
 * FastAPI backend on 127.0.0.1:8000 (see vite.config.ts).
 *
 * Frames are always identified by their integer PTS. `*_s` values are for
 * display only.
 */
import { apiFetch, apiUrl } from '../api-url';

export interface Rational {
  readonly numerator: number;
  readonly denominator: number;
}

export interface VideoDetails {
  readonly width: number;
  readonly height: number;
  readonly codec_name: string;
  readonly pixel_format: string | null;
  readonly time_base: Rational;
  readonly frame_count: number;
  readonly first_pts: number;
  readonly last_pts: number;
  readonly first_time_s: number;
  readonly last_time_s: number;
  readonly presented_duration_s: number | null;
  readonly measured_frame_rate: number | null;
  readonly average_frame_rate: Rational | null;
  readonly is_variable_frame_rate: boolean;
  readonly has_audio: boolean;
  readonly warnings: readonly string[];
}

export type VideoStatus = 'probing' | 'ready' | 'failed';

export interface VideoSummary {
  readonly id: string;
  readonly status: VideoStatus;
  readonly source_kind: 'local_path';
  readonly file_name: string;
  readonly error: string | null;
  readonly details: VideoDetails | null;
}

export interface FramePtsList {
  readonly time_base: Rational;
  /** PTS of every decoded frame in presentation order. */
  readonly pts: readonly number[];
}

export class ApiError extends Error {
  readonly status: number;

  constructor(message: string, status: number) {
    super(message);
    this.name = 'ApiError';
    this.status = status;
  }
}

const BASE = '/api/videos';

const UNREACHABLE = __WEBSITE__ ? 'The server could not be reached. Check your connection.' : __DESKTOP__ ? 'The app is not running any more. Start it again from the Start menu, and then load this page again.' : 'Could not reach the backend. Is it running on port 8000?';
/** It is not there, or not for the moment: worth asking again. */
export const isUnreachable = (err: unknown): boolean => err instanceof ApiError && err.status === 0;

/** The development server answers for a backend that is not there: with an error, and nothing in it. */
async function isNobody(response: Response): Promise<boolean> {
  if (![500, 502, 503, 504].includes(response.status) || typeof response.clone !== 'function') return false;
  return (await response.clone().text().catch(() => 'something')) === '';
}

async function errorDetail(response: Response): Promise<string> {
  try {
    const body: unknown = await response.json();
    if (body !== null && typeof body === 'object' && 'detail' in body) {
      const detail = (body as { detail: unknown }).detail;
      if (typeof detail === 'string') return detail;
      if (Array.isArray(detail)) {
        return detail
          .map((item) =>
            item !== null && typeof item === 'object' && 'msg' in item
              ? String((item as { msg: unknown }).msg)
              : String(item),
          )
          .join('; ');
      }
    }
  } catch {
    // Not a JSON body; fall through to the status line.
  }
  return `${response.status} ${response.statusText}`.trim();
}

export async function requestJson<T>(url: string, init?: RequestInit): Promise<T> {
  let response: Response;
  try {
    response = await apiFetch(url, init);
  } catch (err) {
    if (init?.signal?.aborted) throw err;
    throw new ApiError(UNREACHABLE, 0);
  }
  if (!response.ok) {
    if (await isNobody(response)) throw new ApiError(UNREACHABLE, 0);
    throw new ApiError(await errorDetail(response), response.status);
  }
  return (await response.json()) as T;
}

const videoUrl = (id: string) => `${BASE}/${encodeURIComponent(id)}`;

/** Start probing a video file that is already on this machine. */
export function registerLocalVideo(path: string, signal?: AbortSignal): Promise<VideoSummary> {
  return requestJson<VideoSummary>(BASE, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ source: { kind: 'local_path', path } }),
    signal,
  });
}

export function getVideo(id: string, signal?: AbortSignal): Promise<VideoSummary> {
  return requestJson<VideoSummary>(videoUrl(id), { signal });
}

export function listFrames(id: string, signal?: AbortSignal): Promise<FramePtsList> {
  return requestJson<FramePtsList>(`${videoUrl(id)}/frames`, { signal });
}

export interface FrameImageOptions {
  /** Resize to at most this width, keeping the aspect ratio. */
  readonly maxWidth?: number;
  /** JPEG quality, 1-100. */
  readonly quality?: number;
}

export function frameImageUrl(id: string, pts: number, options: FrameImageOptions = {}): string {
  const params = new URLSearchParams();
  if (options.maxWidth !== undefined) params.set('max_width', String(options.maxWidth));
  if (options.quality !== undefined) params.set('quality', String(options.quality));
  const query = params.toString();
  return apiUrl(`${videoUrl(id)}/frames/${pts}/image${query ? `?${query}` : ''}`);
}

export function frameThumbnailUrl(id: string, pts: number, size = 240): string {
  return apiUrl(`${videoUrl(id)}/frames/${pts}/thumbnail?size=${size}`);
}

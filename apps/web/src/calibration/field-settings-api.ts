/**
 * Client for a video's ground settings: which colours of painted line the
 * pitch detectors use, and the pitch size when it is known. Every incident
 * from the video shares them. Without colours (`line_colours: null`) the
 * detectors see the frame as recorded; without a size, manual fits measure
 * what their points and lines pin down. A save changes only what it sends.
 */
import { requestJson } from '../video/api';

/** Colours as `#rrggbb`; `tolerance` is how far (CIELAB ΔE) a pixel may be from one. */
export interface LineColourFilter {
  readonly colours: readonly string[];
  readonly tolerance: number;
}

export interface FieldSettings {
  readonly schema_version: 1;
  readonly video_id: string;
  readonly updated_at: string | null;
  readonly line_colours: LineColourFilter | null;
  /** Metres, when known; null: measured where possible. */
  readonly pitch_length?: number | null;
  readonly pitch_width?: number | null;
  /** The camera never moves; it pans, tilts and zooms by software (a Veo) or on a fixed head. */
  readonly fixed_camera?: boolean;
}

/** A save's answer: what a change of pitch size did to the video's saved calibrations. */
export interface FieldSettingsSaved extends FieldSettings {
  /** Manual calibrations fitted again from their points and lines. */
  readonly refitted?: readonly string[];
  /** Automatic ones made for another size, to calibrate again. */
  readonly outdated?: readonly string[];
}

/** Where the video's calibrated frames put the camera; nothing is assumed before one has. */
export interface VideoCamera {
  readonly video_id: string;
  readonly fixed_camera: boolean;
  readonly found: boolean;
  readonly position_m: readonly [number, number, number] | null;
  readonly height_m: number | null;
  readonly sigma_m: number | null;
  readonly sources: readonly string[];
}

/** The pitch sizes an 11-a-side pitch may have, metres. */
export const LENGTH_RANGE = [90, 120] as const;
export const WIDTH_RANGE = [45, 90] as const;

/** The colour of the line at a click, and how far it stands out from the grass (ΔE). */
export interface SampledColour {
  readonly colour: string;
  readonly contrast: number;
  /** The pixel it was taken from: at or a few pixels from the click. */
  readonly u: number;
  readonly v: number;
}

export const DEFAULT_TOLERANCE = 25;
export const MIN_TOLERANCE = 5;
export const MAX_TOLERANCE = 80;
export const MAX_COLOURS = 4;
/** Below this contrast (ΔE) a sample was probably not taken on a line. */
export const MIN_CONTRAST = 12;

const settingsUrl = (videoId: string) => `/api/videos/${encodeURIComponent(videoId)}/field-settings`;
const coloursUrl = (incidentId: string) => `/api/incidents/${encodeURIComponent(incidentId)}/line-colours`;

export function getFieldSettings(videoId: string, signal?: AbortSignal): Promise<FieldSettings> {
  return requestJson<FieldSettings>(settingsUrl(videoId), { signal });
}

export function saveFieldSettings(videoId: string, lineColours: LineColourFilter | null): Promise<FieldSettings> {
  return requestJson<FieldSettings>(settingsUrl(videoId), {
    method: 'PUT',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ line_colours: lineColours }),
  });
}

export function savePitchSize(
  videoId: string,
  length: number | null,
  width: number | null,
): Promise<FieldSettingsSaved> {
  return requestJson<FieldSettingsSaved>(settingsUrl(videoId), {
    method: 'PUT',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ pitch_length: length, pitch_width: width }),
  });
}

export function saveFixedCamera(videoId: string, fixed: boolean): Promise<FieldSettingsSaved> {
  return requestJson<FieldSettingsSaved>(settingsUrl(videoId), {
    method: 'PUT',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ fixed_camera: fixed }),
  });
}

export function getVideoCamera(videoId: string, signal?: AbortSignal): Promise<VideoCamera> {
  return requestJson<VideoCamera>(`/api/videos/${encodeURIComponent(videoId)}/camera`, { signal });
}

export function sampleLineColour(incidentId: string, u: number, v: number): Promise<SampledColour> {
  return requestJson<SampledColour>(`${coloursUrl(incidentId)}/sample`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({ u, v }),
  });
}

/** The frame as the detectors would see it with `filter`, saved or not. */
export function lineColourPreviewUrl(incidentId: string, filter: LineColourFilter): string {
  const colours = filter.colours.map((c) => c.replace('#', '')).join(',');
  return `${coloursUrl(incidentId)}/preview.jpg?colours=${colours}&tolerance=${filter.tolerance}`;
}

/** Short key that changes whenever the filter does, for refitting. */
export function filterKey(filter: LineColourFilter | null): string {
  return filter === null ? 'all' : `${filter.colours.join(',')}|${filter.tolerance}`;
}

/** The developer tools' own routes (`backend/api/dev_tools.py`). Everything else they show is the app's API. */
import { requestJson } from '../../video/api';
import type { IncidentRecord } from '../../video/incidents-api';

const BASE = '/api/dev';
const post = (body?: unknown): RequestInit =>
  body === undefined ? { method: 'POST' } : { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(body) };
const incidentUrl = (id: string) => `${BASE}/incidents/${encodeURIComponent(id)}`;

export const getSession = (signal?: AbortSignal) => requestJson<unknown>(`${BASE}/session`, { signal });
export const giveKey = (key: string) => requestJson<unknown>(`${BASE}/session`, post({ key }));
export const endSession = () => requestJson<unknown>(`${BASE}/session`, { method: 'DELETE' });

export interface StoredFile {
  readonly name: string;
  readonly label: string | null;
  /** The stage of the pipeline it belongs to. */
  readonly stage: string | null;
  readonly size_bytes: number;
  readonly modified_at: string;
  readonly editable: boolean;
  readonly removable: boolean;
}
export interface TrashEntry {
  readonly id: string;
  readonly kind: 'incident' | 'files';
  readonly incident_id: string;
  readonly title: string;
  readonly names: readonly string[];
  readonly size_bytes: number;
  readonly at: string;
}

export const listFiles = (id: string, signal?: AbortSignal) => requestJson<StoredFile[]>(`${incidentUrl(id)}/files`, { signal });
export const fileUrl = (id: string, name: string) => `${incidentUrl(id)}/files/${encodeURIComponent(name)}`;
export const saveFile = (id: string, name: string, text: string) =>
  requestJson<StoredFile[]>(fileUrl(id, name), { method: 'PUT', headers: { 'Content-Type': 'application/json' }, body: text });
export const removeFiles = (id: string, names: readonly string[]) => requestJson<TrashEntry>(`${incidentUrl(id)}/files/remove`, post({ names }));
export const archiveUrl = (id: string) => `${incidentUrl(id)}/archive`;
export const copyIncident = (id: string) => requestJson<IncidentRecord>(`${incidentUrl(id)}/copy`, post());
export const removeIncident = (id: string) => requestJson<TrashEntry>(incidentUrl(id), { method: 'DELETE' });

export const listTrash = (signal?: AbortSignal) => requestJson<TrashEntry[]>(`${BASE}/trash`, { signal });
export const restore = (id: string) => requestJson<TrashEntry>(`${BASE}/trash/${encodeURIComponent(id)}/restore`, post());
export const deleteForGood = (id: string) => requestJson<TrashEntry[]>(`${BASE}/trash/${encodeURIComponent(id)}`, { method: 'DELETE' });

export interface Job {
  readonly kind: 'camera' | 'tracks' | 'ball' | 'scan' | 'calibration' | 'detection' | 'tracking' | 'preview' | 'preparation' | 'reconstruction' | 'refresh';
  /** The incident's ID; a scan's own. */
  readonly id: string;
  readonly state: 'running' | 'failed' | 'done';
  readonly stage: string | null;
  readonly done: number;
  readonly total: number;
  readonly error: string | null;
}
export const JOB_LABEL: Readonly<Record<Job['kind'], string>> = { camera: 'Camera', tracks: 'Players', ball: 'Ball', scan: 'Pass search', calibration: 'Pitch', detection: 'Detection', tracking: 'Following', preview: 'Quick bodies', preparation: 'Bodies, ahead', reconstruction: 'Bodies', refresh: 'Making it again' };
export const listJobs = (signal?: AbortSignal) => requestJson<Job[]>(`${BASE}/jobs`, { signal });

export interface Backend {
  readonly started_at: string;
  readonly python: string;
  readonly platform: string;
  readonly torch: string | null;
  readonly gpu: { readonly device: string; readonly name: string; readonly allocated_bytes: number; readonly reserved_bytes: number; readonly total_bytes: number } | null;
  readonly loaded: readonly string[];
  readonly reconstructing: boolean;
  readonly settings: readonly { readonly name: string; readonly value: string; readonly given: boolean }[];
  readonly storage: readonly { readonly label: string; readonly path: string; readonly items: number; readonly size_bytes: number }[];
  readonly disk_free_bytes: number;
}
export const getBackend = (signal?: AbortSignal) => requestJson<Backend>(`${BASE}/backend`, { signal });
export const releaseModels = () => requestJson<string[]>(`${BASE}/models/release`, post());

export interface LogLine {
  readonly number: number;
  readonly at: string;
  readonly level: string;
  readonly logger: string;
  readonly text: string;
}
export const getLog = (after: number, signal?: AbortSignal) => requestJson<LogLine[]>(`${BASE}/log?after=${after}`, { signal });

export interface KnownVideo {
  readonly id: string;
  readonly file_name: string | null;
  readonly source_path: string | null;
  readonly found: boolean;
  readonly state: 'closed' | 'probing' | 'ready' | 'failed';
  readonly incidents: readonly string[];
  readonly files: readonly { readonly name: string; readonly size_bytes: number; readonly modified_at: string }[];
}
export const listKnownVideos = (signal?: AbortSignal) => requestJson<KnownVideo[]>(`${BASE}/videos`, { signal });
export const videoFileUrl = (id: string, name: string) => `${BASE}/videos/${encodeURIComponent(id)}/files/${name.split('/').map(encodeURIComponent).join('/')}`;

export const getRoutes = (signal?: AbortSignal) => requestJson<import('./openapi').OpenApi>(`${BASE}/routes`, { signal });

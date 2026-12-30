/**
 * Projects and their jobs (`backend/api/projects.py`, `jobs.py`). Work that
 * takes a model runs in the background: starting it answers at once with a
 * job, which is then asked about until it has ended.
 */
import { apiUrl } from '../api-url';
import type { BodyApproach, BodyPeople } from '../bodies/bodies-api';
import { isUnreachable, requestJson } from '../video/api';

/** How far the stage in hand is, when it can say; `part`: which part of it this counts. */
export interface JobProgress {
  readonly done: number;
  readonly total: number;
  readonly part: string | null;
  /** How much of the whole stage is done, 0 to 1, when its parts take unlike times. */
  readonly share: number | null;
}

export interface JobStage {
  readonly label: string;
  readonly id: string | null;
  readonly started_at: string;
  /** Null: it is at it, or never finished it. */
  readonly finished_at: string | null;
}

export interface Job {
  readonly id: string;
  readonly kind: 'calibration' | 'detection' | 'tracking' | 'preview' | 'preparation' | 'reconstruction' | 'refresh';
  readonly project_id: string;
  readonly incident_id: string;
  readonly state: 'queued' | 'running' | 'done' | 'failed' | 'cancelled';
  /** Asked to stop, and will as soon as it can. */
  readonly cancelling: boolean;
  /** What it is doing, in words. */
  readonly stage: string | null;
  /** The part of the incident that makes (`app/incident/plan`). */
  readonly stage_id: string | null;
  readonly stage_started_at: string | null;
  /** Stages finished, of how many (0 until it runs). */
  readonly done: number;
  readonly total: number;
  readonly progress: JobProgress | null;
  /** The first progress of the stage with something done, and when: its speed is told from there. */
  readonly first_progress: JobProgress | null;
  readonly first_progress_at: string | null;
  /** Every stage it has reached, in order. */
  readonly stages: readonly JobStage[];
  readonly created_at: string;
  readonly started_at: string | null;
  readonly finished_at: string | null;
  readonly error: string | null;
  /** Where its result is, once it is done. */
  readonly result_url: string;
}

export type TrackingPart = 'camera' | 'tracks' | 'places' | 'ball';
export interface TrackingOptions {
  /** What to make, whether or not it is there already. */
  readonly parts: readonly TrackingPart[];
  /** Whether the camera rests on the saved pitch, or on the frames around alone. */
  readonly use_saved?: boolean;
}

export interface ReconstructionOptions {
  readonly approach: BodyApproach;
  readonly people: BodyPeople;
  /** Neighbouring frames used on each side (`hybrid` only). */
  readonly frames: number;
}

const POLL_MS = 700;
const post = (body?: unknown): RequestInit =>
  body === undefined ? { method: 'POST' } : { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(body) };
const projectUrl = (id: string) => `/api/projects/${encodeURIComponent(id)}`;

/** The project of an incident, made if it has none. */
export async function projectOf(incidentId: string): Promise<string> {
  return (await requestJson<{ readonly id: string }>('/api/projects', post({ incident_id: incidentId }))).id;
}

export const startDetection = (projectId: string) => requestJson<Job>(`${projectUrl(projectId)}/detection`, post());

/** Follow the camera, the players or the ball through the seconds around the moment. */
export const startTracking = (projectId: string, options: TrackingOptions) => requestJson<Job>(`${projectUrl(projectId)}/tracking`, post(options));

/** Rebuild the people in 3D, and first whatever the bodies rest on that is missing or out of date. */
export const startReconstruction = (projectId: string, options: ReconstructionOptions) =>
  requestJson<Job>(`${projectUrl(projectId)}/reconstruction`, post(options));

/** Do the first rebuild's work ahead: nothing is saved but what the models found. Refused where that would not be quick. */
export const startPreparation = (projectId: string) => requestJson<Job>(`${projectUrl(projectId)}/preparation`, post());

/** Remove quick bodies from this frame alone. The app makes none. */
export const dropPreview = (projectId: string) => requestJson<unknown>(`${projectUrl(projectId)}/preview`, { method: 'DELETE' });

/** Make again whatever was made by a model that has been replaced since, and what rests on it. */
export const startRefresh = (projectId: string) => requestJson<Job>(`${projectUrl(projectId)}/refresh`, post());

export const getJob = (id: string) => requestJson<Job>(`/api/jobs/${encodeURIComponent(id)}`);

/** An incident's jobs that are queued or running, the newest first. */
export const activeJobs = (incidentId: string, signal?: AbortSignal) =>
  requestJson<readonly Job[]>(`/api/jobs?active=true&incident_id=${encodeURIComponent(incidentId)}`, { signal });

/** An incident's latest jobs, the newest first, also those from before the backend started. */
export const listJobs = (incidentId: string, signal?: AbortSignal) =>
  requestJson<readonly Job[]>(`/api/jobs?limit=30&incident_id=${encodeURIComponent(incidentId)}`, { signal });

interface ProjectSummary {
  readonly name: string;
  /** The user called it that; else it is its video and time. */
  readonly named: boolean;
  readonly moment: { readonly incident_id: string } | null;
}
/** What the user called an incident's project (null: nothing yet). */
export async function projectName(incidentId: string, signal?: AbortSignal): Promise<string | null> {
  const all = await requestJson<readonly ProjectSummary[]>('/api/projects', { signal });
  return all.find((p) => p.named && p.moment?.incident_id === incidentId)?.name ?? null;
}
/** Call it something else (empty: back to its video and time). The name it has now, or null. */
export async function renameIncident(incidentId: string, name: string): Promise<string | null> {
  const made = await requestJson<ProjectSummary>(projectUrl(await projectOf(incidentId)), { method: 'PATCH', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify({ name: name.trim() || null }) });
  return made.named ? made.name : null;
}

/** A project in the trash. */
export interface DeletedProject {
  readonly id: string;
  readonly incident_id: string;
  readonly name: string;
  readonly size_bytes: number;
  readonly deleted_at: string;
}
/** To the trash, with everything made for it. Its video stays. */
export const deleteIncident = async (incidentId: string) => requestJson<DeletedProject>(projectUrl(await projectOf(incidentId)), { method: 'DELETE' });
export const listDeleted = (signal?: AbortSignal) => requestJson<readonly DeletedProject[]>('/api/projects/deleted', { signal });
const deletedUrl = (id: string) => `/api/projects/deleted/${encodeURIComponent(id)}`;
/** Both answer with what is still there. */
export const putBack = (id: string) => requestJson<readonly DeletedProject[]>(`${deletedUrl(id)}/restore`, { method: 'POST' });
export const deleteForGood = (id: string) => requestJson<readonly DeletedProject[]>(deletedUrl(id), { method: 'DELETE' });

/** Everything of a project as one file. */
export const exportUrl = (projectId: string, video: boolean) => apiUrl(`${projectUrl(projectId)}/export?video=${video}`);

export interface ImportedProject {
  readonly project_id: string;
  /** Null: it had no moment yet. */
  readonly incident_id: string | null;
  readonly name: string;
  /** It was here already: this is a second one. */
  readonly copy_of_one_here: boolean;
  readonly video_found: boolean;
  /** Files a later version of the app put in it. */
  readonly left_out: readonly string[];
}
export function importProject(file: File): Promise<ImportedProject> {
  const body = new FormData();
  body.append('file', file);
  return requestJson<ImportedProject>('/api/projects/import', { method: 'POST', body });
}

/** Stop a job as soon as it can be; it says `cancelling` until it has. */
export const cancelJob = (id: string) => requestJson<Job>(`/api/jobs/${encodeURIComponent(id)}/cancel`, post());

/** Thrown when a job was stopped: nothing went wrong. */
export class Stopped extends Error {
  constructor() {
    super('It was stopped.');
    this.name = 'Stopped';
  }
}

interface Waiting {
  /** Told of every stage the job reaches. */
  readonly onStage?: (job: Job) => void;
  /** Told how far it is, every time it is asked. */
  readonly onPoll?: (job: Job) => void;
  /** Stop waiting. The job itself goes on. */
  readonly signal?: AbortSignal;
}

/** How long the backend may not answer before a job is given up: it can be busy, or starting again. */
const PATIENCE_MS = 60_000;
/** A job, asked about again while the backend does not answer: the job goes on without being asked about. */
async function askAgain(id: string, signal?: AbortSignal): Promise<Job> {
  for (const until = Date.now() + PATIENCE_MS; ; ) {
    try {
      return await getJob(id);
    } catch (err) {
      if (!isUnreachable(err) || Date.now() > until) throw err;
      await new Promise((resolve) => setTimeout(resolve, POLL_MS));
      signal?.throwIfAborted();
    }
  }
}

/** Wait until a job is done; throws what went wrong, or `Stopped`. */
export async function finished(started: Job, { onStage, onPoll, signal }: Waiting = {}): Promise<void> {
  let stage: string | null = null;
  for (let job = started; ; job = await askAgain(job.id, signal)) {
    if (job.state === 'done') return;
    if (job.state === 'failed') throw new Error(job.error ?? 'It did not work.');
    if (job.state === 'cancelled') throw new Stopped();
    onPoll?.(job);
    if (job.stage !== null && job.stage !== stage) onStage?.(job);
    stage = job.stage;
    await new Promise((resolve) => setTimeout(resolve, POLL_MS));
    signal?.throwIfAborted();
  }
}

/**
 * What the incident has, what is out of date and what would better it, as
 * the backend works it out from the saved records (`api/pipeline`). The app
 * makes what is missing in this order, so that each part has what helps it.
 */
import { requestJson } from '../../video/api';

export type StageId = 'moment' | 'pitch' | 'people' | 'teams' | 'feet' | 'camera' | 'tracks' | 'places' | 'ball' | 'landmarks' | 'bodies';
/** `improvable`: usable, but something known now would better it. `failed`: trying again would give the same. */
export type StageState = 'done' | 'missing' | 'outdated' | 'improvable' | 'failed';
export interface Stage {
  readonly id: StageId;
  readonly state: StageState;
  readonly reason: string | null;
  /** Stages it cannot be made without that are not there. */
  readonly needs: readonly StageId[];
  readonly people: readonly string[];
  readonly made_at: string | null;
  /** As the backend words them; `warnings.ts` has what the user is told. */
  readonly warnings: readonly string[];
  /** The models that made it; `version`: a hash of the file (null: not known). */
  readonly models?: readonly { readonly part: string; readonly weights: string; readonly version: string | null }[];
  /** Whether they are the ones in use (null: no model made it). */
  readonly models_state?: 'current' | 'replaced' | 'unknown' | null;
}
export interface SuggestedMoment {
  readonly scan_id: string;
  readonly touch_id: string;
  readonly frame_index: number;
  /** Frames from the chosen one: negative is earlier. */
  readonly offset: number;
  readonly confidence: number;
}
export interface Pipeline {
  readonly incident_id: string;
  readonly stages: readonly Stage[];
  readonly suggested_moment: SuggestedMoment | null;
}

export const getPipeline = (incidentId: string, signal?: AbortSignal) =>
  requestJson<Pipeline>(`/api/incidents/${encodeURIComponent(incidentId)}/pipeline`, { signal });

/** Incidents with something made by a model that has been replaced since. */
export const listReplaced = (signal?: AbortSignal) => requestJson<readonly { readonly incident_id: string; readonly replaced: readonly StageId[] }[]>('/api/models/replaced', { signal });

export const stageIn = (plan: Pipeline | null, id: StageId): Stage | null => plan?.stages.find((s) => s.id === id) ?? null;

/**
 * What runs behind the user, in order: whether the moment is right, as
 * everything is made for that frame; the camera, whose cuts end everyone's
 * tracks; the players; where they ran, through the camera; the ball, which
 * leaves the players out.
 */
export const PARTS = ['moment', 'camera', 'tracks', 'places', 'ball'] as const;
export type Part = (typeof PARTS)[number];
export const PART_LABEL: Readonly<Record<Part, string>> = {
  moment: 'Checking the moment',
  camera: 'Following the camera',
  tracks: 'Following the players',
  places: 'Working out where everyone ran',
  ball: 'Following the ball',
};

/** One attempt at a part: tried again only once what it had to go on has changed. */
export const attempt = (stage: Stage, calibration: string | null) => `${stage.id}|${stage.made_at}|${stage.id === 'camera' ? calibration : ''}`;

/** The parts still to make, in order, leaving out what was tried and what needs something that will not come. `making`: running now, so on its way. */
export function partsToDo(plan: Pipeline | null, tried: ReadonlySet<string>, calibration: string | null, making: Part | null = null): readonly Part[] {
  const todo: Part[] = [];
  for (const part of PARTS) {
    const s = stageIn(plan, part);
    if (s === null || (s.state !== 'missing' && s.state !== 'outdated') || tried.has(attempt(s, calibration))) continue;
    if (s.needs.every((n) => n === making || (todo as readonly StageId[]).includes(n))) todo.push(part);
  }
  return todo;
}

/** Something that would make a finished answer better, and what to do about it. */
export interface Better {
  readonly id: StageId;
  readonly text: string;
  readonly act: string;
}
const FOLLOWED: readonly StageId[] = ['camera', 'tracks', 'places', 'ball'];
/** The first thing that would better the answer, as what comes first is what the rest is made from. */
export function better(plan: Pipeline | null): Better | null {
  const pitch = stageIn(plan, 'pitch');
  if (pitch?.state === 'improvable') return { id: 'pitch', text: `The pitch can be better. ${pitch.reason ?? ''}`.trim(), act: 'Go to Pitch' };
  const parts = FOLLOWED.map((id) => stageIn(plan, id)).filter((s) => s !== null);
  const missing = parts.filter((s) => s.state === 'missing' && s.needs.every((n) => FOLLOWED.includes(n) && stageIn(plan, n)?.state !== 'failed'));
  if (missing.some((s) => s.id === 'camera' || s.id === 'tracks')) {
    return { id: 'tracks', text: 'The seconds around this were not followed, so nobody is known to be in the air.', act: 'Follow the play' };
  }
  if (missing.some((s) => s.id === 'ball')) return { id: 'ball', text: 'The ball was not followed, so its height is less sure.', act: 'Follow the ball' };
  const old = parts.find((s) => s.state === 'outdated');
  if (old || missing.length > 0) return { id: (old ?? missing[0]).id, text: old?.reason ?? 'Where everyone ran has not been worked out.', act: 'Bring it up to date' };
  const bodies = stageIn(plan, 'bodies');
  if (bodies?.state === 'improvable') return { id: 'bodies', text: bodies.reason ?? 'The bodies can be better.', act: 'Rebuild in 3D' };
  return null;
}

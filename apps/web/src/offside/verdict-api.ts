/** What the user decided once they had seen the answer, and the page that says so (`backend/api/verdict.py`, `report.py`). */
import { apiUrl } from '../api-url';
import { requestJson } from '../video/api';
import type { Classification } from './offside-api';

export type Decision = 'offside' | 'onside' | 'unclear';
export interface DecidedOn {
  readonly key: string;
  readonly margin_m: number;
  readonly range_m: number;
  readonly classification: Classification;
  readonly line_goal_distance_m: number;
}
export interface VerdictStatus {
  /** Null: not decided yet. */
  readonly verdict: { readonly decided_at: string; readonly decision: Decision; readonly note: string; readonly answer: DecidedOn } | null;
  /** What the answer says of the same attacker now (null: they are not measured any more). */
  readonly now: DecidedOn | null;
  /** It is another answer than was decided on. */
  readonly changed: boolean;
}

const url = (id: string) => `/api/incidents/${encodeURIComponent(id)}/verdict`;
export const getVerdict = (id: string, signal?: AbortSignal) => requestJson<VerdictStatus>(url(id), { signal });
/** Decide, or decide again, on the answer as it is now. `about`: the attacker. */
export const decide = (id: string, decision: Decision, note: string, about: string) =>
  requestJson<VerdictStatus>(url(id), { method: 'PUT', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify({ decision, note, about }) });
export const undecide = (id: string) => requestJson<VerdictStatus>(url(id), { method: 'DELETE' });

/** The report as a PDF. `names`: what everyone is called, by key, and `team0` and `team1`. */
export async function makeReport(id: string, footage: Blob, scene: Blob | null, names: Readonly<Record<string, string>>): Promise<Blob> {
  const body = new FormData();
  body.append('footage', footage, 'footage.png');
  if (scene !== null) body.append('scene', scene, 'scene.png');
  body.append('names', JSON.stringify(names));
  const response = await fetch(apiUrl(`/api/incidents/${encodeURIComponent(id)}/report`), { method: 'POST', body });
  if (response.ok) return response.blob();
  const problem = (await response.json().catch(() => null)) as { readonly detail?: unknown } | null;
  throw new Error(typeof problem?.detail === 'string' ? problem.detail : 'The report could not be made.');
}

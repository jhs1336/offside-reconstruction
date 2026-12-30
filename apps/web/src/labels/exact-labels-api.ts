/**
 * Client for the exact contact frames marked by hand (the backend's
 * `exact_labels`): one moment at a time, a couple of dozen frames each. The
 * backend does not say what a moment was made from, so that nothing steers
 * the answer.
 */
import { requestJson } from '../video/api';

/** `nobody`: nobody plays the ball in these frames; `unclear`: it cannot be told. */
export type ExactVerdict = 'frame' | 'nobody' | 'unclear';

export interface ExactAnswer {
  readonly verdict: ExactVerdict;
  readonly frame: number | null;
}

export interface ExactMoment {
  readonly id: string;
  /** Its frames, both included. */
  readonly first: number;
  readonly last: number;
  readonly width: number;
  readonly height: number;
  /** Where the ball is about when it is played. */
  readonly at: readonly [number, number];
  readonly answer: ExactAnswer | null;
}

const URL_OF = '/api/labels/exact';
const itemUrl = (id: string) => `${URL_OF}/${encodeURIComponent(id)}`;

export const exactFrameUrl = (id: string, frame: number) => `${itemUrl(id)}/frames/${frame}`;

export const listExact = (signal?: AbortSignal) => requestJson<{ moments: ExactMoment[] }>(URL_OF, { signal }).then((r) => r.moments);

export const saveExact = (id: string, answer: ExactAnswer) =>
  requestJson<{ moments: ExactMoment[] }>(itemUrl(id), { method: 'PUT', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(answer) }).then((r) => r.moments);

export const dropExact = (id: string) => requestJson<{ moments: ExactMoment[] }>(itemUrl(id), { method: 'DELETE' }).then((r) => r.moments);

/** The next moment without an answer after `index`, from the start again if need be (null: all are answered). */
export function nextOpen(moments: readonly ExactMoment[], index: number): number | null {
  for (let step = 1; step <= moments.length; step += 1) {
    const i = (index + step) % moments.length;
    if (moments[i].answer === null) return i;
  }
  return null;
}

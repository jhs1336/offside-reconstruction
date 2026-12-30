/**
 * Client for the exact contact frames marked by hand (the backend's
 * `exact_labels`): one moment at a time, a couple of dozen frames each. The
 * backend does not say what a moment was made from, so that nothing steers
 * the answer.
 */
import { requestJson } from '../video/api';

/** `train`: the moments the contact frame is fitted on; `score`: those it is scored on. */
export type ExactSet = 'train' | 'score';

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

export interface ExactMoments {
  /** In the order to mark them in. */
  readonly moments: readonly ExactMoment[];
  /** How many answers are enough (null: all are wanted). */
  readonly goal: number | null;
}

const URL_OF = '/api/labels/exact';
const itemUrl = (set: ExactSet, id: string, rest = '') => `${URL_OF}/${encodeURIComponent(id)}${rest}?set=${set}`;

export const exactFrameUrl = (set: ExactSet, id: string, frame: number) => itemUrl(set, id, `/frames/${frame}`);

export const listExact = (set: ExactSet, signal?: AbortSignal) => requestJson<ExactMoments>(`${URL_OF}?set=${set}`, { signal });

export const saveExact = (set: ExactSet, id: string, answer: ExactAnswer) =>
  requestJson<ExactMoments>(itemUrl(set, id), { method: 'PUT', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(answer) });

export const dropExact = (set: ExactSet, id: string) => requestJson<ExactMoments>(itemUrl(set, id), { method: 'DELETE' });

/** The next moment without an answer after `index`, from the start again if need be (null: all are answered). */
export function nextOpen(moments: readonly ExactMoment[], index: number): number | null {
  for (let step = 1; step <= moments.length; step += 1) {
    const i = (index + step) % moments.length;
    if (moments[i].answer === null) return i;
  }
  return null;
}

/**
 * The desktop app itself (`backend/api/this_app.py`): where it keeps things, and that it goes on for as long as a page
 * of it is open. It has no window of its own to close.
 */
import { useEffect } from 'react';
import { apiUrl } from '../api-url';
import { requestJson } from '../video/api';

export interface AboutTheApp {
  readonly version: string;
  /** What its packages were made for (null: not set up by the installer). */
  readonly runs_on: 'cpu' | 'xpu' | 'cu128' | null;
  readonly folder: string;
  readonly is_usual: boolean;
  readonly projects_bytes: number;
  readonly cache_bytes: number;
  readonly free_bytes: number;
  /** Something runs that stopping the app would cut off. */
  readonly busy: boolean;
}
export interface PlaceFound {
  readonly folder: string;
  /** `use`: there are projects there already, and those are opened instead. */
  readonly how: 'move' | 'use';
  readonly bytes: number;
}

const ROOT = '/api/app';
const post = <T>(path: string, body?: unknown) =>
  requestJson<T>(`${ROOT}${path}`, { method: 'POST', ...(body === undefined ? {} : { headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(body) }) });

export const aboutTheApp = (signal?: AbortSignal) => requestJson<AboutTheApp>(ROOT, { signal });
export const showFolder = () => post<null>('/folder/show');
/** Null: none was chosen. Nothing is moved yet. */
export const chooseFolder = () => post<PlaceFound | null>('/folder/choose');
export const emptyCache = () => requestJson<unknown>('/api/cache', { method: 'DELETE' });
/** These two end the app, which then starts again: `untilItIsBack`. */
export const goToFolder = (folder: string) => post<null>('/folder', { folder });
export const chooseCard = () => post<null>('/set-up');

const LOOK_EVERY_MS = 300;
/** Load the page again as soon as the app has started again: first what it shows meanwhile, then the app. */
export async function untilItIsBack(reload: () => void = () => location.reload()): Promise<void> {
  for (let wasAway = false; ; await new Promise((done) => setTimeout(done, LOOK_EVERY_MS))) {
    try {
      const answer = await fetch(apiUrl('/setup/state'), { cache: 'no-store' });
      if (answer.ok || wasAway) return reload();
    } catch {
      wasAway = true;
    }
  }
}

/**
 * Keeps one request going while a page is open. One for all the app's tabs: a browser has six lines to an address, and
 * six tabs would take them all. When the tab that has it is closed, another one takes over.
 */
export function useStayOpen(on: boolean): void {
  useEffect(() => {
    if (!on || typeof EventSource === 'undefined') return;
    const over = new AbortController();
    const hold = () => new Promise<void>((done) => {
      const line = new EventSource(apiUrl(`${ROOT}/open`)); // it connects again by itself
      over.signal.addEventListener('abort', () => {
        line.close();
        done();
      });
    });
    if (navigator.locks === undefined) void hold();
    else navigator.locks.request('the app is open', { signal: over.signal }, hold).catch(() => undefined);
    return () => over.abort();
  }, [on]);
}

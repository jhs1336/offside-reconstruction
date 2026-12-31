/** The Worker's `/door` (deploy/website/worker): how things stand for this visitor, starting a backend, and leaving it. */
import type { Standing, Why } from '../../../../deploy/website/worker/src/limits';

export type { Standing, Why };

const read = async (response: Response): Promise<Standing> => (await response.json()) as Standing;

/** It starts nothing. */
export async function askDoor(signal?: AbortSignal): Promise<Standing> {
  const response = await fetch('/door', { signal });
  if (!response.ok) throw new Error('The website could not say whether it is open.');
  return read(response);
}

/** A backend for this visitor: the one there is, or a new one. `lost`: the one there was does not answer any more. */
export async function openDoor(lost: boolean): Promise<Standing> {
  const response = await fetch(lost ? '/door/start?lost' : '/door/start', { method: 'POST' }).catch(() => {
    throw new Error('The website could not be reached. Check your connection.');
  });
  if (response.ok || response.status === 503) return read(response);
  throw new Error('The server could not be started. Try again in a moment.');
}

/** The page is being closed, or loaded again. */
export const leaveDoor = (): void => void navigator.sendBeacon('/door/leave');

/** The app for Windows, which has none of the website's limits. */
export const DOWNLOAD_URL = 'https://github.com/jhs1336/offside-reconstruction/releases';

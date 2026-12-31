/** Sends a file to the backend in parts (`backend/api/uploads.py`): the Worker cannot take more than 100 MB at once, and this way it can say how far it is. */
import { ApiError } from '../video/api';
import { isBackends, NoBackend, pause } from './ask';

const PART = 8 << 20;
/** Tries for a part that does not arrive, a little later each time. */
const TRIES = 5;

export type OnShare = (share: number) => void;

/** The ID it is there under. `onShare`: how much has arrived, 0 to 1. */
export async function sendFile(file: Blob, onShare: OnShare = () => {}, signal?: AbortSignal): Promise<string> {
  const id = `upl_${Array.from(crypto.getRandomValues(new Uint8Array(16)), (b) => b.toString(16).padStart(2, '0')).join('')}`;
  let there = 0;
  for (let tries = 1; there < file.size; ) {
    signal?.throwIfAborted();
    const response = await fetch(`/api/uploads/${id}?offset=${there}`, { method: 'PUT', body: file.slice(there, there + PART), signal }).catch((err: unknown) => {
      if (signal?.aborted) throw err;
      return null;
    });
    if (response !== null && isBackends(response)) {
      const said = (await response.json()) as { readonly received?: number; readonly detail?: unknown };
      // Also when the part does not fit on what is there: one that was not heard of had arrived.
      if (typeof said.received !== 'number') throw new ApiError(typeof said.detail === 'string' ? said.detail : 'The file could not be sent.', response.status);
      if (said.received > there) tries = 1;
      there = said.received;
      onShare(there / file.size);
      if (response.ok) continue;
    } else if (response?.status === 401) throw new NoBackend(true);
    if (tries++ >= TRIES) throw new NoBackend(false);
    await pause(400 * tries);
  }
  return id;
}

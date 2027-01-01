/** Choosing a video in Windows' own dialog, which the backend shows (`backend/api/file_dialog.py`): a browser does not tell a page where a file is. */
import { ApiError, requestJson } from './api';
import { openIncidentVideo } from './incidents-api';

/** Waits for the user. Null: they chose none. */
export const chooseVideo = async (): Promise<string | null> => (await requestJson<{ path: string | null }>('/api/videos/choose', { method: 'POST' })).path;

/** Have the user show where an incident's video is. Whether it was found; null: they chose none. */
export async function showVideo(incidentId: string): Promise<boolean | null> {
  if ((await chooseVideo()) === null) return null;
  try {
    await openIncidentVideo(incidentId);
    return true;
  } catch (err) {
    // It is known by what is in it, whatever it is called: this is another one.
    if (err instanceof ApiError && (err.status === 403 || err.status === 409)) return false;
    throw err;
  }
}

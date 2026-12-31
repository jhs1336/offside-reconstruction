/** Opening a project's file on the website: it goes to the backend, and from there into this browser. */
import type { ImportedProject } from '../projects/projects-api';
import { ask, askJson } from './ask';
import { bring, tookIn } from './backend';
import { getKept } from './shelf';
import { sendFile, type OnShare } from './upload';

async function once(file: File, onShare: OnShare): Promise<ImportedProject> {
  const body = new FormData();
  body.append('upload', await sendFile(file, onShare));
  return askJson<ImportedProject>('/api/projects/import', { method: 'POST', body });
}

export async function bringIn(file: File, onShare: OnShare): Promise<ImportedProject> {
  await bring({});
  let made = await once(file, onShare);
  // One of this name is saved here, which the backend does not know. What came in must not take its place, so it
  // is thrown away and comes in again: a name that was used before is not used twice.
  if (made.incident_id !== null && !made.copy_of_one_here && (await getKept(made.incident_id)) !== undefined) {
    await ask(`/api/projects/${made.project_id}`, { method: 'DELETE' });
    made = await once(file, onShare);
  }
  if (made.incident_id !== null) tookIn(made.incident_id);
  return made;
}

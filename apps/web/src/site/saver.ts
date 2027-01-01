/**
 * Saves the open incident in the browser: after each finished step, a few
 * seconds after a change, and before leaving it. An idle backend stops long
 * after that, so nothing is left to save by then. A new save replaces the old
 * one only once it is whole.
 *
 * After each save of a finished incident comes what is needed to look at it
 * without a backend (`look.ts`). That can wait, and can fail: the incident
 * then opens on a backend, as an unfinished one does.
 */
import { doneOf } from '../app/library/done';
import { renameIncident } from '../projects/projects-api';
import type { IncidentRecord, IncidentSummary } from '../video/incidents-api';
import type { SceneListEntry } from '../world/scene-api';
import { ApiError } from '../video/api';
import { ask, askJson, NoBackend, withJson } from './ask';
import { backend, deleteThere, listen, lookAfterIt, openIncident, tellUnsaved } from './backend';
import { ANSWERS_OF, belongsTo, snapshotOf } from './look';
import { askToStay, fileOf, getKept, getLook, isFull, putKept, putLook, removeKept, removeLook, renameKept } from './shelf';
import { makeStore } from './store';
import { saveVideo } from './video-files';
import { joinZips, largeOf } from './zip';

export interface SaverState {
  /** `waiting`: something changed, and is saved in a moment. */
  readonly state: 'saved' | 'waiting' | 'saving' | 'failed';
  readonly at: string | null;
  readonly error: string | null;
  /** It failed because the browser has no room left. */
  readonly full: boolean;
  /** The incident is saved, but there was no room for its video. */
  readonly noVideo: boolean;
}
export const saver = makeStore<SaverState>({ state: 'saved', at: null, error: null, full: false, noVideo: false });

const AFTER_A_CHANGE_MS = 4000;
const AFTER_A_STEP_MS = 800;
const AGAIN_MS = 10_000;

const unsaved = new Set<string>();
let timer: ReturnType<typeof setTimeout> | undefined;
let saving: Promise<void> | null = null;
export const isUnsaved = (): boolean => unsaved.size > 0 || saving !== null;
tellUnsaved(isUnsaved);

function later(ms: number): void {
  clearTimeout(timer);
  timer = setTimeout(() => void saveNow(), ms);
}

/** The project's file as it is now: what is saved here already is not fetched again. */
async function exported(project: string, id: string): Promise<Blob> {
  const url = `/api/projects/${project}/export?video=false`;
  const whole = async () => (await ask(url)).blob();
  const before = await fileOf(id).catch(() => undefined);
  if (before === undefined) return whole();
  try {
    const response = await ask(url + (await largeOf(before, 'incident/', true)).map((e) => `&have=${encodeURIComponent(e)}`).join(''));
    const same = (response.headers.get('x-offside-unchanged') ?? '').split(',').filter(Boolean);
    return await joinZips(await response.blob(), before, same);
  } catch (err) {
    if (err instanceof NoBackend) throw err;
    return whole(); // what is saved here cannot be read this way
  }
}

const projectOf = async (id: string) => (await askJson<{ readonly id: string }>('/api/projects', withJson('POST', { incident_id: id }))).id;

let making: AbortController | null = null;
/** Make what is needed to look at an incident as it is saved now, unless it is there. */
async function makeLook(id: string): Promise<void> {
  making?.abort();
  const { signal } = (making = new AbortController());
  try {
    const [entry, file, before] = await Promise.all([getKept(id), fileOf(id), getLook(id)]);
    if (!entry || !file || entry.done < 6 || (before?.of === entry.saved_at && before.version === ANSWERS_OF)) return;
    const url = `/api/projects/${await projectOf(id)}/snapshot`;
    const get = async (have: readonly string[]) => {
      const response = await ask(url + have.map((name, i) => `${i === 0 ? '?' : '&'}have=${encodeURIComponent(name)}`).join(''), { signal });
      const same = (response.headers.get('x-offside-unchanged') ?? '').split(',').filter(Boolean);
      return before === undefined ? response.blob() : joinZips(await response.blob(), before.file, same);
    };
    const answers = await get(before === undefined ? [] : await largeOf(before.file, 'answers/').catch(() => []));
    // Of what is saved here, and nothing later: a change is saved in a moment, and this is made again.
    if (signal.aborted || unsaved.has(id) || !(await belongsTo(await snapshotOf(answers), file))) return;
    await putLook(id, { of: entry.saved_at, version: ANSWERS_OF, file: answers }, file.size);
  } catch (err) {
    if (signal.aborted) return;
    // It is not finished any more: there is nothing to look at like that.
    if (err instanceof ApiError && err.status === 409) await removeLook(id).catch(() => undefined);
    else console.debug('It cannot be made ready to look at without the server:', err);
  }
}

async function save(id: string): Promise<void> {
  const project = await projectOf(id);
  const [record, all, scenes, picture, file] = await Promise.all([
    askJson<IncidentRecord>(`/api/incidents/${id}`),
    askJson<readonly IncidentSummary[]>('/api/incidents'),
    askJson<readonly SceneListEntry[]>('/api/scenes'),
    ask(`/api/incidents/${id}/thumbnail?size=480`).then((r) => r.blob()),
    exported(project, id),
  ]);
  const summary = all.find((i) => i.id === id);
  await putKept({
    id,
    name: summary?.name ?? null,
    file_name: record.video.file_name,
    time_s: record.timing.time_s,
    note: record.annotations.note.slice(0, 200),
    decision: summary?.decision ?? null,
    done: doneOf(scenes.find((s) => s.id === id) ?? null),
    picture,
    video_id: record.video.video_id,
    bytes: file.size,
    saved_at: new Date().toISOString(),
  }, file);
  // The incident is what matters: without its video it opens all the same.
  await saveVideo(record.video.video_id).then(() => saver.set({ noVideo: false }), () => saver.set({ noVideo: true }));
  void askToStay();
  void makeLook(id);
}

/** Save what has changed, now. */
export async function saveNow(): Promise<void> {
  clearTimeout(timer);
  while (saving !== null) await saving;
  if (unsaved.size === 0) return;
  saving = (async () => {
    saver.set({ state: 'saving' });
    const { round } = backend.get();
    for (const id of [...unsaved]) {
      // Taken off first: what changes while it is saved is saved again after it.
      unsaved.delete(id);
      try {
        await save(id);
        saver.set({ at: new Date().toISOString() });
      } catch (err) {
        // A new backend has it as it was saved last: there is nothing of it left to save.
        if (backend.get().round !== round) continue;
        unsaved.add(id);
        const full = isFull(err);
        saver.set({ state: 'failed', full, error: full ? 'This browser has no room left for it.' : err instanceof Error ? err.message : String(err) });
        later(full ? 6 * AGAIN_MS : AGAIN_MS);
        if (err instanceof NoBackend) lookAfterIt();
        return;
      }
    }
    saver.set({ state: unsaved.size > 0 ? 'waiting' : 'saved', error: null, full: false });
    if (unsaved.size > 0) later(AFTER_A_CHANGE_MS);
  })().finally(() => void (saving = null));
  await saving;
}

/** It was deleted: it must not come back by being saved. */
export function forgetUnsaved(id: string): void {
  unsaved.delete(id);
  if (unsaved.size === 0 && saver.get().state !== 'saving') saver.set({ state: 'saved', error: null, full: false });
}
/** The project's file as Export gives it, from what is saved here; null: only a backend can make it, as something is not in it yet. */
export async function savedFile(id: string): Promise<Blob | null> {
  await saveNow();
  const entry = await getKept(id);
  return entry === undefined || entry.renamed || entry.own || unsaved.has(id) ? null : ((await fileOf(id)) ?? null);
}
/** Call it something else: here alone while no backend is needed for it, which is told when there is one. */
export async function renameHere(id: string, name: string): Promise<string | null> {
  if (backend.get().look === 'none') return renameIncident(id, name);
  await renameKept(id, name.trim() || null);
  return name.trim() || null;
}
/** Delete an incident from this browser, and from the backend if that has it. */
export async function deleteHere(id: string): Promise<void> {
  forgetUnsaved(id);
  await removeKept(id);
  void deleteThere(id);
}

export function startSaving(): void {
  listen(({ kind, incident }) => {
    const id = incident ?? openIncident();
    if (id === null) return;
    if (kind === 'opened') {
      // Saved before there was such a thing, or by an earlier version of the website. Once the screen has what it needs.
      setTimeout(() => void (openIncident() === id && !isUnsaved() && makeLook(id)), AFTER_A_CHANGE_MS);
      return;
    }
    unsaved.add(id);
    if (saver.get().state !== 'saving') saver.set({ state: 'waiting' });
    later(kind === 'finished' ? AFTER_A_STEP_MS : AFTER_A_CHANGE_MS);
  });
}

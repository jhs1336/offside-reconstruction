/**
 * What is saved in this browser: each incident as the file that Export makes,
 * a small entry of it for the list, what is needed to look at it without a
 * backend (`look.ts`), and the videos, where there is room. The entries are
 * apart from the files, so that the list reads none of those.
 */
/** What the user set without a backend: a part of the workspace, as that is sent (`app/incident/use-workspace.ts`). */
export interface Own {
  readonly names?: Readonly<Record<string, string>>;
  readonly confirmed?: number;
  readonly flights?: readonly string[];
}
export interface Kept {
  readonly id: string;
  /** What the user called it (null: nothing). */
  readonly name: string | null;
  /** Renamed in the list: its file still has the old name. */
  readonly renamed?: boolean;
  /** Set while there was no backend: not in its file yet. */
  readonly own?: Own;
  readonly file_name: string;
  readonly time_s: number;
  readonly note: string;
  readonly decision: 'offside' | 'onside' | 'unclear' | null;
  /** Steps with a saved result, of six. */
  readonly done: number;
  readonly picture: Blob;
  readonly video_id: string;
  readonly bytes: number;
  readonly saved_at: string;
}
export interface KeptVideo {
  readonly id: string;
  readonly name: string;
  readonly bytes: number;
  readonly saved_at: string;
}

/** What a backend would answer about a finished incident (backend/api/snapshot.py). */
export interface KeptLook {
  /** `saved_at` of the save it belongs to: with any other, it is out of date. */
  readonly of: string;
  /** Of the code that gave the answers. */
  readonly version: string;
  readonly file: Blob;
}

const STORES = ['incidents', 'files', 'looks', 'videos', 'video-files'] as const;
type StoreName = (typeof STORES)[number];

let opened: Promise<IDBDatabase> | null = null;
function open(): Promise<IDBDatabase> {
  opened ??= new Promise<IDBDatabase>((done, fail) => {
    const request = indexedDB.open('offside', 2);
    request.onupgradeneeded = () => {
      const there = request.result.objectStoreNames;
      for (const name of STORES) if (!there.contains(name)) request.result.createObjectStore(name);
    };
    request.onsuccess = () => {
      // Another page has a newer version of this: make way for it.
      request.result.onversionchange = () => {
        request.result.close();
        opened = null;
      };
      done(request.result);
    };
    request.onerror = () => fail(request.error);
  }).catch((err: unknown) => {
    opened = null;
    throw err;
  });
  return opened;
}

const got = <T,>(request: IDBRequest<T>) => new Promise<T>((done, fail) => {
  request.onsuccess = () => done(request.result);
  request.onerror = () => fail(request.error);
});
async function read<T>(name: StoreName, act: (store: IDBObjectStore) => IDBRequest<T>): Promise<T> {
  return got(act((await open()).transaction(name).objectStore(name)));
}
/** All of it is written, or none: what was there before stays until then. */
async function write(act: (store: (name: StoreName) => IDBObjectStore) => void): Promise<void> {
  const change = (await open()).transaction([...STORES], 'readwrite', { durability: 'strict' });
  const ended = new Promise<void>((done, fail) => {
    change.oncomplete = () => done();
    change.onabort = () => fail(change.error ?? new Error('This browser did not save it.'));
  });
  try {
    act((name) => change.objectStore(name));
  } catch (err) {
    change.abort();
    await ended.catch(() => undefined);
    throw err;
  }
  await ended;
}

/** The latest first. */
export async function listKept(): Promise<Kept[]> {
  return (await read<Kept[]>('incidents', (s) => s.getAll())).sort((a, b) => b.saved_at.localeCompare(a.saved_at));
}
export const getKept = (id: string): Promise<Kept | undefined> => read('incidents', (s) => s.get(id));
export const fileOf = (id: string): Promise<Blob | undefined> => read('files', (s) => s.get(id));
export const putKept = (entry: Kept, file: Blob): Promise<void> => write((store) => {
  store('incidents').put(entry, entry.id);
  store('files').put(file, entry.id);
});
/** Change its entry, if it is still there. Null: leave it as it is. */
const changeKept = (id: string, by: (entry: Kept, store: (name: StoreName) => IDBObjectStore) => Kept | null): Promise<void> => write((store) => {
  const there = store('incidents').get(id) as IDBRequest<Kept | undefined>;
  there.onsuccess = () => {
    const after = there.result && by(there.result, store);
    if (after) store('incidents').put(after, id);
  };
});
export const renameKept = (id: string, name: string | null): Promise<void> => changeKept(id, (entry) => ({ ...entry, name, renamed: true }));
export const noteOwn = (id: string, own: Own): Promise<void> => changeKept(id, (entry) => ({ ...entry, own: { ...entry.own, ...own, names: { ...entry.own?.names, ...own.names } } }));

export const getLook = (id: string): Promise<KeptLook | undefined> => read('looks', (s) => s.get(id));
/** `fileBytes`: how large the incident's file is. Nothing happens when it was saved again meanwhile. */
export const putLook = (id: string, look: KeptLook, fileBytes: number): Promise<void> => changeKept(id, (entry, store) => {
  if (entry.saved_at !== look.of) return null;
  store('looks').put(look, id);
  return { ...entry, bytes: fileBytes + look.file.size };
});
export const removeLook = (id: string): Promise<void> => write((store) => void store('looks').delete(id));
/** With its video, unless another incident is from it. */
export async function removeKept(id: string): Promise<void> {
  const all = await listKept();
  const video = all.find((k) => k.id === id)?.video_id;
  const shared = all.some((k) => k.id !== id && k.video_id === video);
  await write((store) => {
    store('incidents').delete(id);
    store('files').delete(id);
    store('looks').delete(id);
    if (video === undefined || shared) return;
    store('videos').delete(video);
    store('video-files').delete(video);
  });
}
export const removeEverything = (): Promise<void> => write((store) => STORES.forEach((name) => void store(name).clear()));

/** The latest first. */
export async function listVideos(): Promise<KeptVideo[]> {
  return (await read<KeptVideo[]>('videos', (s) => s.getAll())).sort((a, b) => b.saved_at.localeCompare(a.saved_at));
}
export const putVideo = (id: string, name: string, file: Blob): Promise<void> => write((store) => {
  store('videos').put({ id, name, bytes: file.size, saved_at: new Date().toISOString() } satisfies KeptVideo, id);
  store('video-files').put(file, id);
});
export async function getVideoFile(id: string): Promise<{ readonly name: string; readonly file: Blob } | null> {
  const [video, file] = [await read<KeptVideo | undefined>('videos', (s) => s.get(id)), await read<Blob | undefined>('video-files', (s) => s.get(id))];
  return video && file ? { name: video.name, file } : null;
}
export const removeVideos = (ids: readonly string[]): Promise<void> => write((store) => ids.forEach((id) => {
  store('videos').delete(id);
  store('video-files').delete(id);
}));

export const isFull = (err: unknown): boolean => err instanceof DOMException && err.name === 'QuotaExceededError';
let asked = false;
/** Ask the browser not to clear any of it by itself. Some ask the user: once a visit, and only when there is something. */
export async function askToStay(): Promise<void> {
  if (asked) return;
  asked = true;
  if (!(await navigator.storage?.persisted?.())) await navigator.storage?.persist?.();
}

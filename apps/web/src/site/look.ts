/**
 * A saved incident without a backend. What one would answer is saved beside
 * its file (backend/api/snapshot.py), so looking at it starts nothing and
 * costs nothing. Whatever is not in there, above all every change, needs a
 * backend after all: `answer` then gives none, and `backend.ts` starts one.
 *
 * Names and steps are the exception, as nothing is worked out from them: they
 * are noted here, and a backend is told once there is one.
 */
import { sameQuestion } from './same-question';
import { fileOf, getKept, getLook, noteOwn, type Own } from './shelf';
import { contentOf, entriesOf } from './zip';

/** `snapshot.json`, as the backend writes it. */
interface Snapshot {
  /** What the project's file has in it when it is saved in the same state: each entry's checksum. */
  readonly files: Readonly<Record<string, string>>;
  readonly answers: Readonly<Record<string, { readonly status: number; readonly type: string; readonly entry: string }>>;
}
export const INDEX = 'snapshot.json';
/** The backend's code at the time of this build: other code may answer something else, or in another form. */
export const ANSWERS_OF: string = __ANSWERS__;

export async function snapshotOf(zip: Blob): Promise<Snapshot> {
  const index = (await entriesOf(zip)).find((e) => e.name === INDEX);
  if (index === undefined) throw new Error('There are no answers in this file.');
  return JSON.parse(await (await contentOf(zip, index)).text()) as Snapshot;
}
/** Whether the answers are about exactly what is in this file of the project. */
export async function belongsTo(snapshot: Snapshot, file: Blob): Promise<boolean> {
  const there = (await entriesOf(file)).filter((e) => e.name !== 'project.json');
  return there.length === Object.keys(snapshot.files).length && there.every((e) => snapshot.files[e.name] === e.crc.toString(16));
}

export interface Look {
  readonly id: string;
  /** The backend's answer; null: this needs a backend. */
  readonly answer: (url: string, init?: RequestInit) => Promise<Response | null>;
  /** Its pictures, by question. Whoever opened the first look at an incident lets go of them. */
  readonly pictures: ReadonlyMap<string, string>;
}

const says = (value: unknown, status = 200) => Response.json(value, { status });
/** What the interface may set without a backend. The rest changes the answer, or has something made. */
const ALONE = new Set(['names', 'confirmed', 'flights']);
const NOTHING_SAVED = { names: {}, confirmed: 1, skipped_bodies: false, moment_kept: false, referees: [], flights: [], held: false };
type Names = Readonly<Record<string, string>>;
const withOwn = (saved: { readonly names: Names } | null, own: Own) => {
  const names = Object.entries({ ...saved?.names, ...own.names }).filter(([, name]) => name.trim() !== '');
  return { ...NOTHING_SAVED, ...saved, ...own, names: Object.fromEntries(names) };
};

/** Null: it cannot be looked at without a backend. `before`: another look at it, whose pictures are on screen. */
export async function openLook(id: string, before: Look | null = null): Promise<Look | null> {
  try {
    const [entry, look, file] = await Promise.all([getKept(id), getLook(id), fileOf(id)]);
    if (!entry || !look || !file || look.of !== entry.saved_at || look.version !== ANSWERS_OF) return null;
    const [{ answers }, ...lists] = await Promise.all([snapshotOf(look.file), entriesOf(look.file), entriesOf(file)]);
    const zips = [look.file, file];
    const places = new Map(lists.flatMap((list, i) => list.map((e) => [e.name, [zips[i]!, e]] as const)));
    if (Object.values(answers).some((a) => !places.has(a.entry))) return null;
    const read = async (question: string): Promise<Blob> => {
      const { entry: name, type } = answers[question]!;
      const content = await contentOf(...places.get(name)!);
      return content.slice(0, content.size, type);
    };
    let pictures = before?.id === id ? before.pictures : null;
    if (pictures === null) {
      const drawn = Object.keys(answers).filter((q) => answers[q]!.type.startsWith('image/') && answers[q]!.status === 200);
      pictures = new Map(await Promise.all(drawn.map(async (q) => [q, URL.createObjectURL(await read(q))] as const)));
    }

    const of = `/api/incidents/${id}`;
    const saidOf = async (question: string) => new Response(await read(question), { status: answers[question]!.status, headers: { 'content-type': answers[question]!.type } });
    const workspace = async () => {
      const { own } = (await getKept(id)) ?? {};
      const saved = await saidOf(`${of}/workspace`);
      return own === undefined ? saved : says(withOwn((await saved.json()) as { names: Names } | null, own));
    };
    return {
      id,
      pictures,
      answer: async (url, init) => {
        const [method, question] = [init?.method ?? 'GET', sameQuestion(url)];
        switch (`${method} ${question}`) {
          case `GET ${of}/workspace`:
            return workspace();
          case `PATCH ${of}/workspace`: {
            const change = JSON.parse(String(init!.body)) as Own;
            if (!Object.keys(change).every((k) => ALONE.has(k))) return null;
            await noteOwn(id, change);
            return workspace();
          }
          case 'GET /api/projects': {
            // It can have been renamed since.
            const name = (await getKept(id))?.name ?? null;
            return says([{ name: name ?? '', named: name !== null, moment: { incident_id: id } }]);
          }
          case `GET /api/jobs?active=true&incident_id=${id}`:
            return says([]);
          case `POST ${of}/open`:
            return says({ detail: 'The video has to be loaded again.' }, 409);
        }
        return method === 'GET' && question in answers ? saidOf(question) : null;
      },
    };
  } catch (err) {
    console.debug('It cannot be looked at without the server:', err);
    return null;
  }
}

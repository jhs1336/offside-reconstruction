// @vitest-environment node
import { afterEach, beforeEach, expect, it, vi } from 'vitest';
import { text, zip } from '../test/zip';
import { ANSWERS_OF, belongsTo, INDEX, openLook, snapshotOf } from './look';
import type { Kept, KeptLook, Own } from './shelf';
import { entriesOf } from './zip';

const shelf = vi.hoisted(() => ({ entry: null as Kept | null, file: null as Blob | null, look: null as KeptLook | null }));
vi.mock('./shelf', () => ({
  getKept: async () => shelf.entry ?? undefined,
  fileOf: async () => shelf.file ?? undefined,
  getLook: async () => shelf.look ?? undefined,
  noteOwn: async (_: string, own: Own) => void (shelf.entry = { ...shelf.entry!, own: { ...shelf.entry!.own, ...own, names: { ...shelf.entry!.own?.names, ...own.names } } }),
}));

const ID = `inc_${'a'.repeat(32)}`;
const OF = `/api/incidents/${ID}`;
const json = (value: unknown) => new TextEncoder().encode(JSON.stringify(value));
const SAVED = { names: { det_001: 'Nine', det_002: 'Ten' }, confirmed: 4, skipped_bodies: false, moment_kept: true, referees: [], flights: ['offside'], held: false };
const FILE = zip({ 'project.json': text(50, 'p'), 'incident/bodies_hybrid.glb': text(5000, 'b'), 'incident/frame.png': text(700, 'f'), 'incident/workspace.json': json(SAVED) });
const snapshotFor = async (file: Blob) => zip({
  'answers/1': json({ id: ID }), 'answers/2': json({ detail: 'Nothing was decided.' }),
  [INDEX]: json({
    files: Object.fromEntries((await entriesOf(file)).filter((e) => e.name !== 'project.json').map((e) => [e.name, e.crc.toString(16)])),
    answers: {
      [OF]: { status: 200, type: 'application/json', entry: 'answers/1' },
      [`${OF}/verdict`]: { status: 404, type: 'application/json', entry: 'answers/2' },
      [`${OF}/bodies/hybrid.glb`]: { status: 200, type: 'model/gltf-binary', entry: 'incident/bodies_hybrid.glb' },
      [`${OF}/frame`]: { status: 200, type: 'image/png', entry: 'incident/frame.png' },
      [`${OF}/workspace`]: { status: 200, type: 'application/json', entry: 'incident/workspace.json' },
    },
  }),
});
beforeEach(async () => {
  let n = 0;
  vi.stubGlobal('URL', Object.assign(URL, { createObjectURL: () => `blob:${++n}`, revokeObjectURL: () => {} }));
  shelf.entry = { id: ID, name: 'Cup final', saved_at: 'now', done: 6 } as Kept;
  shelf.file = FILE;
  shelf.look = { of: 'now', version: ANSWERS_OF, file: await snapshotFor(FILE) };
});
afterEach(() => vi.unstubAllGlobals());
const told = async (url: string, init?: RequestInit) => {
  const answer = await (await openLook(ID))!.answer(url, init);
  return answer && [answer.status, await answer.json()];
};

it('a saved incident is answered as its backend did, from its own file where that has it', async () => {
  expect(await told(OF)).toEqual([200, { id: ID }]);
  expect(await told(`${OF}/verdict`)).toEqual([404, { detail: 'Nothing was decided.' }]);
  const look = (await openLook(ID))!;
  expect(await (await look.answer(`${OF}/bodies/hybrid.glb?v=2026`))!.text()).toBe('b'.repeat(5000));
  expect(look.pictures.get(`${OF}/frame`)).toMatch(/^blob:/);
  expect((await openLook(ID, look))!.pictures).toBe(look.pictures);
});
it('what is not saved, and every change, needs a backend', async () => {
  expect(await told(`${OF}/world`)).toBeNull();
  expect(await told(`${OF}/verdict`, { method: 'PUT', body: '{}' })).toBeNull();
  expect(await told('/api/projects', { method: 'POST', body: '{}' })).toBeNull();
  // The answer is worked out from this one.
  expect(await told(`${OF}/workspace`, { method: 'PATCH', body: JSON.stringify({ moment_kept: false }) })).toBeNull();
  expect(shelf.entry!.own).toBeUndefined();
});
it('names and steps are noted here, and there the next time', async () => {
  const change = (body: unknown) => told(`${OF}/workspace`, { method: 'PATCH', body: JSON.stringify(body) });
  expect(await change({ names: { det_001: '', det_003: 'Two' }, flights: [] })).toEqual([200, { ...SAVED, names: { det_002: 'Ten', det_003: 'Two' }, flights: [] }]);
  await change({ confirmed: 5 });
  expect(await told(`${OF}/workspace`)).toEqual([200, { ...SAVED, names: { det_002: 'Ten', det_003: 'Two' }, flights: [], confirmed: 5 }]);
  // A backend is told that a name was taken away.
  expect(shelf.entry!.own).toEqual({ names: { det_001: '', det_003: 'Two' }, flights: [], confirmed: 5 });
});
it('its name is the one it was given last, and nothing runs', async () => {
  expect(await told('/api/projects')).toEqual([200, [{ name: 'Cup final', named: true, moment: { incident_id: ID } }]]);
  expect(await told(`/api/jobs?active=true&incident_id=${ID}`)).toEqual([200, []]);
});
it('answers of another save, of other code or without their file are not used', async () => {
  const whole = shelf.look!;
  for (const look of [null, { ...whole, of: 'before' }, { ...whole, version: 'other' }, { ...whole, file: new Blob(['damaged, and long enough to be a file']) }]) {
    shelf.look = look;
    expect(await openLook(ID)).toBeNull();
  }
  [shelf.look, shelf.file] = [whole, zip({ 'project.json': text(50, 'p') })];
  expect(await openLook(ID)).toBeNull();
});
it('answers belong to a file only when everything in it is the same', async () => {
  const snapshot = await snapshotOf(await snapshotFor(FILE));
  expect(await belongsTo(snapshot, FILE)).toBe(true);
  const others = { 'incident/bodies_hybrid.glb': text(5000, 'b'), 'incident/frame.png': text(700, 'f') };
  expect(await belongsTo(snapshot, zip({ ...others, 'incident/workspace.json': json({ ...SAVED, confirmed: 5 }) }))).toBe(false);
  expect(await belongsTo(snapshot, zip(others))).toBe(false);
  expect(await belongsTo(snapshot, zip({ ...others, 'incident/workspace.json': json(SAVED), 'incident/selection.json': text(9, 's') }))).toBe(false);
});

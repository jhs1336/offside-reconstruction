/** The website's part of the interface, against a Worker and a backend that are only pretended. */
import { act, fireEvent, render, screen, waitFor } from '@testing-library/react';
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import { putBetween } from '../api-url';
import { FeaturesContext } from '../app/features';
import offers from './offers.json';
import { requestJson } from '../video/api';
import { backend, bring, forgetBackend, needNothing, pictureFailed, send, show, showFrames } from './backend';
import { bringIn } from './bring-in';
import { ChooseFile } from './ChooseFile';
import type { Standing } from './door';
import { Gate } from './Gate';
import type { Look } from './look';
import { deleteHere, isUnsaved, renameHere, savedFile, saver, saveNow, startSaving } from './saver';
import type { Kept, KeptLook, KeptVideo, Own } from './shelf';
import { SiteLibrary } from './SiteLibrary';
import { sendFile } from './upload';
import { sendVideo } from './video-files';

vi.mock('./on', () => ({ WEBSITE: true }));

/** What this browser has saved: the real one needs a database that jsdom does not have. */
const shelf = vi.hoisted(() => ({ kept: new Map<string, Kept>(), files: new Map<string, Blob>(), videos: new Map<string, { name: string; file: Blob }>(), looks: new Map<string, KeptLook>(), full: false }));
vi.mock('./shelf', () => ({
  listKept: async () => [...shelf.kept.values()],
  getKept: async (id: string) => shelf.kept.get(id),
  fileOf: async (id: string) => shelf.files.get(id),
  putKept: async (entry: Kept, file: Blob) => {
    if (shelf.full) throw new DOMException('no', 'QuotaExceededError');
    shelf.kept.set(entry.id, entry);
    shelf.files.set(entry.id, file);
  },
  renameKept: async (id: string, name: string | null) => void shelf.kept.set(id, { ...shelf.kept.get(id)!, name, renamed: true }),
  removeKept: async (id: string) => { shelf.kept.delete(id); shelf.files.delete(id); },
  getLook: async (id: string) => shelf.looks.get(id),
  putLook: async (id: string, look: KeptLook) => void shelf.looks.set(id, look),
  removeLook: async (id: string) => void shelf.looks.delete(id),
  noteOwn: async (id: string, own: Own) => void shelf.kept.set(id, { ...shelf.kept.get(id)!, own }),
  removeEverything: async () => { shelf.kept.clear(); shelf.files.clear(); shelf.videos.clear(); },
  listVideos: async () => [...shelf.videos].map(([id, v]): KeptVideo => ({ id, name: v.name, bytes: v.file.size, saved_at: '' })),
  getVideoFile: async (id: string) => shelf.videos.get(id) ?? null,
  putVideo: async (id: string, name: string, file: Blob) => void shelf.videos.set(id, { name, file }),
  removeVideos: async (ids: readonly string[]) => ids.forEach((id) => shelf.videos.delete(id)),
  isFull: (err: unknown) => err instanceof DOMException && err.name === 'QuotaExceededError',
  askToStay: async () => {},
}));

/** What is saved to look at, without the zips it is really in (look.test.ts). */
const snapshots = vi.hoisted(() => ({ same: true }));
vi.mock('./look', () => ({
  ANSWERS_OF: 'this',
  snapshotOf: async () => ({}),
  belongsTo: async () => snapshots.same,
  openLook: async (id: string): Promise<Look | null> => {
    if (shelf.looks.get(id)?.of !== shelf.kept.get(id)?.saved_at || !shelf.looks.has(id)) return null;
    return {
      id,
      pictures: new Map(),
      answer: async (url, init) => ((init?.method ?? 'GET') === 'GET' && !url.includes('/world') ? Response.json({ saved: true }) : null),
    };
  },
}));

const A = `inc_${'a'.repeat(32)}`;
const VIDEO = `vid_${'1'.repeat(32)}`;
const kept = (id: string, more: Partial<Kept> = {}): Kept => ({ id, name: null, file_name: 'final.mp4', time_s: 12.5, note: '', decision: null, done: 6, picture: new Blob(['p']), video_id: VIDEO, bytes: 9e6, saved_at: '2027-01-01T10:00:00Z', ...more });

/** A backend: what it was sent, by name. It is another one after each start. */
interface Server { incidents: Map<string, { name: string | null; from: string }>; trash: Set<string>; uploads: Map<string, number>; videos: Set<string>; jobs: Map<string, string> }
const newServer = (): Server => ({ incidents: new Map(), trash: new Set(), uploads: new Map(), videos: new Set(), jobs: new Map() });
let server: Server | null;
/** Its session has ended, and the Worker does not know yet: it gives the same one again, unless it is told. */
let ended: boolean;
let standing: Standing;
let asked: string[];
let starts: string[];
/** Answers to give before the usual ones, by request. */
let instead: Map<string, () => Response | Promise<Response>>;

const answer = (value: unknown, status = 200) => new Response(typeof value === 'string' ? value : JSON.stringify(value), { status, headers: { 'x-offside-backend': '1', 'content-type': 'application/json' } });
async function world(url: string, init: RequestInit = {}): Promise<Response> {
  const method = init.method ?? 'GET';
  const [path] = url.split('?') as [string];
  asked.push(`${method} ${url}`);
  const special = instead.get(`${method} ${path}`);
  if (special) return special();
  if (path === '/door') return Response.json(standing);
  if (path === '/door/start') {
    starts.push(url);
    if (!standing.open) return Response.json(standing, { status: 503 });
    if ((server === null && !ended) || url.endsWith('?lost')) [server, ended] = [newServer(), false];
    return Response.json(standing);
  }
  if (server === null) return Response.json({ detail: 'gone', door: 'gone' }, { status: 401 });
  const s = server;
  if (path === '/api/features') return answer({});
  const upload = /^\/api\/uploads\/(\w+)(\/video)?$/.exec(path);
  if (upload?.[2]) {
    s.videos.add(VIDEO);
    return answer({ id: VIDEO, status: 'ready' }, 202);
  }
  if (upload) {
    const there = s.uploads.get(upload[1]!) ?? 0;
    if (Number(new URL(url, 'http://x').searchParams.get('offset')) !== there) return answer({ received: there }, 409);
    s.uploads.set(upload[1]!, there + (init.body as Blob).size);
    return answer({ received: s.uploads.get(upload[1]!) });
  }
  if (path === '/api/incidents' && method === 'GET') return answer([...s.incidents].map(([id, i]) => ({ id, name: i.name, decision: null })));
  if (path === '/api/scenes') return answer([...s.incidents.keys()].map((id) => ({ id, calibration: true, detections: true, bodies: ['hybrid'] })));
  if (path.endsWith('/snapshot')) return answer('the answers');
  if (path === '/api/projects/import') {
    const id = s.incidents.has(A) || s.trash.has(A) ? `inc_${'c'.repeat(32)}` : A;
    s.incidents.set(id, { name: null, from: 'import' });
    return answer({ project_id: `prj_${id}`, incident_id: id, name: 'n', copy_of_one_here: id !== A, video_found: false, left_out: [] }, 201);
  }
  if (path === '/api/projects') return answer({ id: `prj_${(JSON.parse(init.body as string) as { incident_id: string }).incident_id}` });
  if (path.endsWith('/export')) return answer('the file');
  if (path.startsWith('/api/projects/prj_')) {
    const id = path.split('/')[3]!.slice(4);
    if (method === 'DELETE') { s.incidents.delete(id); s.trash.add(id); }
    if (method === 'PATCH') s.incidents.get(id)!.name = (JSON.parse(init.body as string) as { name: string }).name;
    return answer({});
  }
  if (path.startsWith('/api/videos/')) return s.videos.has(path.split('/')[3]!) ? answer({ id: VIDEO, status: 'ready' }) : answer({ detail: 'Unknown video id.' }, 404);
  if (path.startsWith('/api/jobs/')) return answer({ id: path.split('/')[3], state: s.jobs.get(path.split('/')[3]!) ?? 'done' });
  if (path.endsWith('/thumbnail')) return answer('picture');
  if (/^\/api\/incidents\/\w+$/.test(path)) return answer({ id: path.split('/')[3], video: { video_id: VIDEO, file_name: 'final.mp4' }, timing: { time_s: 12.5 }, annotations: { note: '' } });
  return answer({ ok: true });
}
const count = (what: RegExp) => asked.filter((a) => what.test(a)).length;

beforeEach(() => {
  vi.useFakeTimers({ shouldAdvanceTime: true, advanceTimeDelta: 20 });
  [server, ended, asked, starts, instead] = [null, false, [], [], new Map()];
  standing = { open: true, why: null, again: null, left: 2, a_day: 2, running: false, age_s: 1, idle_s: 120 };
  [shelf.kept, shelf.files, shelf.videos, shelf.looks].forEach((m) => m.clear());
  shelf.full = false;
  snapshots.same = true;
  vi.stubGlobal('fetch', vi.fn(world));
  URL.createObjectURL = () => 'blob:x';
  URL.revokeObjectURL = () => {};
  forgetBackend();
  saver.set({ state: 'saved', at: null, error: null, full: false, noVideo: false });
  putBetween({ url: (p) => p, send, failed: pictureFailed });
  startSaving();
});
afterEach(async () => {
  instead.clear();
  await vi.advanceTimersByTimeAsync(20_000);
  putBetween(null);
  vi.useRealTimers();
  vi.unstubAllGlobals();
});
const saveOne = (more: Partial<Kept> = {}) => {
  shelf.kept.set(A, kept(A, more));
  shelf.files.set(A, new Blob(['a saved incident']));
};
/** The container is taken away. `gone`: its session has ended too. */
const lose = (gone: boolean) => {
  if (gone) [server, ended] = [null, true];
  else {
    const away = () => Response.json({ detail: 'away', door: 'away' }, { status: 502 });
    for (const what of ['GET /api/features', `PUT /api/incidents/${A}/verdict`, `GET /api/incidents/${A}`, 'GET /api/jobs/job_1']) instead.set(what, away);
    instead.set('POST /door/start', () => {
      instead.clear();
      starts.push('/door/start?lost');
      server = newServer();
      return Response.json(standing);
    });
  }
};

it('an incident that was only just made is there, though nothing of it is saved yet', async () => {
  await bring({});
  await bring({ incident: A });
  expect(backend.get().phase).toBe('ready');
  expect(count(/import/)).toBe(0);
});

describe('a backend', () => {
  it('is started once for all who need it, and sent what is saved, under the same name', async () => {
    saveOne();
    await Promise.all([bring({ incident: A }), bring({ incident: A })]);
    expect(starts).toEqual(['/door/start']);
    expect(server!.incidents.has(A)).toBe(true);
    expect(count(/import/)).toBe(1);
    expect(backend.get().phase).toBe('ready');
  });
  it('that is still there after a reload is not sent the incident again', async () => {
    saveOne();
    server = newServer();
    server.incidents.set(A, { name: null, from: 'before' });
    await bring({ incident: A });
    expect(count(/import/)).toBe(0);
  });
  it('is told of a new name that was given in the list', async () => {
    saveOne({ name: 'Cup final', renamed: true });
    await bring({ incident: A });
    expect(server!.incidents.get(A)!.name).toBe('Cup final');
  });
  it('that ended while the page was being loaded again is replaced', async () => {
    saveOne();
    lose(true);
    await bring({ incident: A });
    expect(starts).toEqual(['/door/start', '/door/start?lost']);
  });
  it('that was lost before the page was opened is not waited for as if it were starting', async () => {
    saveOne();
    server = newServer();
    standing = { ...standing, running: true, age_s: 400 };
    lose(false);
    instead.delete('POST /door/start');
    instead.set('POST /door/start', () => {
      if (!asked.at(-1)!.endsWith('?lost')) return Response.json(standing);
      instead.clear();
      server = newServer();
      return Response.json({ ...standing, age_s: 0 });
    });
    void bring({ incident: A });
    await vi.advanceTimersByTimeAsync(7000);
    expect(backend.get().phase).toBe('ready');
    expect(server.incidents.has(A)).toBe(true);
  });
  it('that ended before the next incident was opened is replaced', async () => {
    saveOne();
    await bring({});
    lose(true);
    await bring({ incident: A });
    expect(starts).toHaveLength(2);
    expect(server!.incidents.has(A)).toBe(true);
  });
  it('says why there is none', async () => {
    standing = { ...standing, open: false, why: 'credit', again: '2027-02-01T00:00:00.000Z' };
    saveOne();
    render(<Gate need={{ incident: A }}>The incident</Gate>);
    expect(await screen.findByText(/graphics time for this month/)).toBeInTheDocument();
    expect(screen.getByText(/from February 1|from 1 February/)).toBeInTheDocument();
    expect(screen.getByRole('link', { name: 'App for Windows' })).toBeInTheDocument();
    expect(screen.queryByText('The incident')).toBeNull();
  });
  it('is not started for an incident that is not here', async () => {
    render(<Gate need={{ incident: A }}>The incident</Gate>);
    expect(await screen.findByText(/not saved in this browser/)).toBeInTheDocument();
    expect(starts).toEqual([]);
  });
});

describe('a backend that is gone', () => {
  const change = () => requestJson(`/api/incidents/${A}/verdict`, { method: 'PUT', body: '{}' });
  it('because nothing was asked of it is brought back, and what was asked is done then', async () => {
    saveOne();
    await bring({ incident: A });
    lose(true);
    await expect(change()).resolves.toEqual({ ok: true });
    expect(starts).toEqual(['/door/start', '/door/start?lost']);
    expect(server!.incidents.has(A)).toBe(true);
    // The screen stays as it is.
    expect(backend.get()).toMatchObject({ phase: 'ready', round: 0, lostWork: false });
  });
  it('is started once, however many requests find it gone', async () => {
    saveOne();
    await bring({ incident: A });
    lose(true);
    await Promise.all([change(), change(), requestJson(`/api/incidents/${A}`)]);
    expect(starts).toHaveLength(2);
    expect(count(/import/)).toBe(2);
  });
  it('and was at work has the screen opened afresh, and says so', async () => {
    saveOne();
    let drawn = 0;
    const Screen = () => {
      drawn += 1;
      return <p>The incident</p>;
    };
    render(<Gate need={{ incident: A }}><Screen /></Gate>);
    await screen.findByText('The incident');
    server!.jobs.set('job_1', 'running');
    await requestJson('/api/jobs/job_1');
    lose(false);
    const before = drawn;
    let settled = false;
    void requestJson('/api/jobs/job_1').finally(() => { settled = true; });
    await act(() => vi.advanceTimersByTimeAsync(4000));
    expect(await screen.findByText(/The server was lost while it worked/)).toBeInTheDocument();
    expect(starts.at(-1)).toBe('/door/start?lost');
    expect(backend.get().round).toBe(1);
    expect(drawn).toBeGreaterThan(before);
    // The old screen's question is not answered from the new backend, which does not know the job.
    expect(settled).toBe(false);
    fireEvent.click(screen.getByRole('button', { name: 'OK' }));
    expect(screen.queryByText(/was lost/)).toBeNull();
  });
  it('is not taken for gone because one request failed', async () => {
    await bring({});
    let failed = false;
    instead.set(`GET /api/incidents/${A}`, () => {
      instead.delete(`GET /api/incidents/${A}`);
      failed = true;
      return Response.json({ door: 'away' }, { status: 502 });
    });
    await expect(requestJson(`/api/incidents/${A}`)).resolves.toMatchObject({ id: A });
    expect(failed).toBe(true);
    expect(starts).toHaveLength(1);
  });
  it('is found out by a picture too, and the screen opened afresh', async () => {
    saveOne();
    await bring({ incident: A });
    pictureFailed(`/api/incidents/${A}/frame`);
    await vi.advanceTimersByTimeAsync(200);
    expect(starts).toHaveLength(1); // the backend is there: the picture is not
    lose(true);
    pictureFailed(`/api/incidents/${A}/frame`);
    await waitFor(() => expect(backend.get()).toMatchObject({ phase: 'ready', round: 1, lostWork: false }));
  });
  it('is brought back with the video where its frames are shown', async () => {
    saveOne();
    await bring({});
    await sendVideo(new File(['frames'], 'final.mp4'), 'final.mp4');
    await bring({ video: VIDEO });
    showFrames(true);
    lose(true);
    void requestJson(`/api/videos/${VIDEO}`);
    await waitFor(() => expect(backend.get().round).toBe(1));
    expect(server!.videos.has(VIDEO)).toBe(true);
    needNothing();
  });
  it('and cannot be had again leaves the screen to look at', async () => {
    saveOne();
    render(<Gate need={{ incident: A }}>The incident</Gate>);
    await screen.findByText('The incident');
    lose(true);
    standing = { ...standing, open: false, why: 'time', again: '2027-01-02T00:00:00.000Z' };
    await act(async () => { await change().catch(() => undefined); });
    expect(await screen.findByText('You have used your time for today')).toBeInTheDocument();
    fireEvent.click(screen.getByRole('button', { name: 'Close' }));
    expect(screen.queryByText('You have used your time for today')).toBeNull();
    expect(screen.getByText('The incident')).toBeInTheDocument();
  });
});

describe('saving', () => {
  beforeEach(async () => {
    saveOne();
    await bring({ incident: A });
  });
  it('comes a few seconds after a change, once for several', async () => {
    const before = shelf.kept.get(A)!.saved_at;
    for (let i = 0; i < 3; i++) await requestJson(`/api/incidents/${A}/verdict`, { method: 'PUT', body: '{}' });
    expect(saver.get().state).toBe('waiting');
    expect(isUnsaved()).toBe(true);
    await vi.advanceTimersByTimeAsync(5000);
    expect(saver.get().state).toBe('saved');
    expect(shelf.kept.get(A)!.saved_at).not.toBe(before);
    expect(count(/export/)).toBe(1);
    expect(isUnsaved()).toBe(false);
  });
  it('comes after a job has made something, and not for what changes nothing', async () => {
    await requestJson(`/api/incidents/${A}/calibration/solve`, { method: 'POST', body: '{}' });
    await requestJson(`/api/incidents/${A}/open`, { method: 'POST' });
    expect(saver.get().state).toBe('saved');
    server!.jobs.set('job_1', 'running');
    await requestJson('/api/jobs/job_1');
    server!.jobs.set('job_1', 'done');
    await requestJson('/api/jobs/job_1');
    await waitFor(() => expect(saver.get().state).toBe('waiting'));
    await saveNow();
    expect(saver.get().state).toBe('saved');
  });
  it('takes in the last change of a screen that is closed already', async () => {
    needNothing();
    await requestJson(`/api/incidents/${A}/workspace`, { method: 'PATCH', body: '{}' });
    expect(isUnsaved()).toBe(true);
    await saveNow();
    expect(count(/export/)).toBe(1);
  });
  it('that fails for want of room says so, keeps the old save, and is tried again', async () => {
    const before = shelf.files.get(A);
    shelf.full = true;
    await requestJson(`/api/incidents/${A}/verdict`, { method: 'PUT', body: '{}' });
    await saveNow();
    expect(saver.get()).toMatchObject({ state: 'failed', full: true });
    expect(shelf.files.get(A)).toBe(before);
    shelf.full = false;
    await saveNow();
    expect(saver.get()).toMatchObject({ state: 'saved', full: false });
  });
  it('does not bring back what was deleted', async () => {
    await requestJson(`/api/incidents/${A}/verdict`, { method: 'PUT', body: '{}' });
    await deleteHere(A);
    await saveNow();
    await vi.advanceTimersByTimeAsync(6000);
    expect(shelf.kept.size).toBe(0);
    expect(server!.incidents.has(A)).toBe(false);
  });
});

describe('a finished incident that is saved', () => {
  const saveFinished = () => {
    saveOne();
    shelf.looks.set(A, { of: kept(A).saved_at, version: 'this', file: new Blob(['answers']) });
  };
  const change = () => requestJson(`/api/incidents/${A}/verdict`, { method: 'PUT', body: '{}' });
  const read = () => requestJson(`/api/incidents/${A}`);
  const open = async () => {
    render(<Gate need={{ incident: A }}>The incident</Gate>);
    await screen.findByText('The incident');
  };
  it('is looked at without a backend, also when there is none to be had', async () => {
    standing = { ...standing, open: false, why: 'credit', again: '2027-02-01T00:00:00.000Z' };
    saveFinished();
    await open();
    await expect(read()).resolves.toEqual({ saved: true });
    await vi.advanceTimersByTimeAsync(200_000);
    expect(asked).toEqual([]);
    expect(screen.queryByRole('dialog')).toBeNull();
  });
  it('has one started for the first change, once, which is made then on the same screen', async () => {
    saveFinished();
    await open();
    await act(async () => { await Promise.all([expect(change()).resolves.toEqual({ ok: true }), expect(change()).resolves.toEqual({ ok: true })]); });
    expect(starts).toEqual(['/door/start']);
    expect(count(/import/)).toBe(1);
    expect(backend.get()).toMatchObject({ phase: 'ready', look: 'none', round: 0 });
    // From here on, a backend answers: it knows of the change.
    await expect(read()).resolves.toMatchObject({ id: A });
    expect(isUnsaved()).toBe(true);
  });
  it('asks a backend for what is not saved', async () => {
    saveFinished();
    await open();
    await act(async () => { await expect(requestJson(`/api/incidents/${A}/world`)).resolves.toEqual({ ok: true }); });
    expect(starts).toHaveLength(1);
  });
  it('can be looked at further when a change has no backend, and says why', async () => {
    standing = { ...standing, open: false, why: 'time', again: '2027-01-02T00:00:00.000Z' };
    saveFinished();
    await open();
    await act(async () => { await expect(change()).rejects.toThrow('You have used your time for today'); });
    expect(screen.getByRole('dialog')).toBeInTheDocument();
    fireEvent.click(screen.getByRole('button', { name: 'Close' }));
    expect(screen.queryByRole('dialog')).toBeNull();
    await expect(read()).resolves.toEqual({ saved: true });
    // What is sent again by itself does not bring that back every few seconds.
    await expect(requestJson(`/api/incidents/${A}/workspace`, { method: 'PATCH', body: '{"moment_kept":true}' })).rejects.toThrow('You have used your time for today');
    expect(screen.queryByRole('dialog')).toBeNull();
    expect(starts).toHaveLength(1);
    // Another change does, and is made when there is one again.
    standing = { ...standing, open: true, why: null };
    await act(async () => { await expect(change()).resolves.toEqual({ ok: true }); });
    expect(screen.queryByRole('dialog')).toBeNull();
  });
  it('is looked at as it was saved once its backend has ended, and has another for the next change', async () => {
    saveOne();
    await open();
    await change();
    await saveNow();
    await waitFor(() => expect(shelf.looks.get(A)?.of).toBe(shelf.kept.get(A)!.saved_at));
    lose(true);
    await act(async () => { await expect(read()).resolves.toEqual({ saved: true }); });
    expect(starts).toHaveLength(1);
    expect(screen.queryByRole('dialog')).toBeNull();
    await act(async () => { await expect(change()).resolves.toEqual({ ok: true }); });
    expect(starts).toEqual(['/door/start', '/door/start?lost']);
    expect(server!.incidents.has(A)).toBe(true);
    expect(backend.get().round).toBe(0);
  });
  it('is not looked at while a change to it is not saved, or something is being made', async () => {
    saveFinished();
    await bring({ incident: A });
    await change();
    await show({ incident: A });
    expect(backend.get().look).toBe('none');
    await saveNow();
    server!.jobs.set('job_1', 'running');
    await requestJson('/api/jobs/job_1');
    await show({ incident: A });
    expect(backend.get().look).toBe('none');
    server!.jobs.set('job_1', 'done');
    await requestJson('/api/jobs/job_1');
    await waitFor(() => expect(isUnsaved()).toBe(true)); // what it made
    await saveNow();
    await waitFor(() => expect(shelf.looks.get(A)?.of).toBe(shelf.kept.get(A)!.saved_at));
    await show({ incident: A });
    expect(backend.get().look).toBe('open');
  });
  it('that is closed before it is open starts nothing', async () => {
    saveOne();
    const { unmount } = render(<Gate need={{ incident: A }}>The incident</Gate>);
    unmount();
    await vi.advanceTimersByTimeAsync(5000);
    expect(asked).toEqual([]);
  });
  it('is renamed here, and a backend is told that and the names given when there is one', async () => {
    saveFinished();
    await open();
    expect(await renameHere(A, ' Semi-final ')).toBe('Semi-final');
    shelf.kept.set(A, { ...shelf.kept.get(A)!, own: { names: { det_001: 'Nine' } } });
    expect(asked).toEqual([]);
    expect(await savedFile(A)).toBeNull(); // the file does not have it
    await act(async () => { await change(); });
    expect(server!.incidents.get(A)!.name).toBe('Semi-final');
    expect(asked).toContain(`PATCH /api/incidents/${A}/workspace`);
    await saveNow();
    expect(shelf.kept.get(A)).not.toHaveProperty('own');
    expect(await savedFile(A)).toBe(shelf.files.get(A));
  });
});

describe('what is needed to look at an incident', () => {
  it('is saved after the incident, and only when it is about what was saved', async () => {
    saveOne();
    await bring({ incident: A });
    snapshots.same = false;
    await requestJson(`/api/incidents/${A}/verdict`, { method: 'PUT', body: '{}' });
    await saveNow();
    await vi.advanceTimersByTimeAsync(500);
    expect(count(/snapshot/)).toBe(1);
    expect(shelf.looks.size).toBe(0);
    snapshots.same = true;
    await requestJson(`/api/incidents/${A}/verdict`, { method: 'PUT', body: '{}' });
    await saveNow();
    await waitFor(() => expect(shelf.looks.get(A)).toMatchObject({ of: shelf.kept.get(A)!.saved_at, version: 'this' }));
  });
  it('is made when an incident is opened that was saved without it, once', async () => {
    saveOne();
    await show({ incident: A });
    await vi.advanceTimersByTimeAsync(6000);
    await waitFor(() => expect(shelf.looks.has(A)).toBe(true));
    expect(count(/export/)).toBe(0);
    needNothing();
    await show({ incident: A });
    expect(backend.get().look).toBe('open');
    await vi.advanceTimersByTimeAsync(6000);
    expect(count(/snapshot/)).toBe(1);
  });
  it('goes when the incident is not finished any more', async () => {
    saveOne();
    shelf.looks.set(A, { of: 'before', version: 'this', file: new Blob(['answers']) });
    await bring({ incident: A });
    instead.set(`GET /api/projects/prj_${A}/snapshot`, () => answer({ detail: 'It is not finished.' }, 409));
    await requestJson(`/api/incidents/${A}/verdict`, { method: 'PUT', body: '{}' });
    await saveNow();
    await waitFor(() => expect(shelf.looks.size).toBe(0));
    expect(saver.get().state).toBe('saved');
  });
});

describe('sending a file', () => {
  const BIG = 20 << 20;
  it('goes in parts, and goes on after one that failed or was not heard of', async () => {
    await bring({});
    const shares: number[] = [];
    let n = 0;
    const usual = fetch;
    vi.stubGlobal('fetch', vi.fn(async (url: string, init?: RequestInit) => {
      if (init?.method === 'PUT') {
        n += 1;
        if (n === 2) return Response.json({ door: 'away' }, { status: 502 });
        if (n === 4) {
          await usual(url, init); // it arrived, and nobody heard
          throw new TypeError('Failed to fetch');
        }
      }
      return usual(url, init);
    }));
    const id = await sendFile(new Blob([new Uint8Array(BIG)]), (s) => shares.push(s));
    expect(server!.uploads.get(id)).toBe(BIG);
    expect(shares.at(-1)).toBe(1);
    expect(shares).toEqual([...shares].sort((a, b) => a - b));
  });
});

describe('choosing a file', () => {
  const choose = () => render(<FeaturesContext value={offers as never}><ChooseFile /></FeaturesContext>);
  it('says what is taken, and what is wrong with a file before anything is started for it', async () => {
    choose();
    expect(await screen.findByText(/up to 30 seconds and 200 MB.*2 new incidents a day/)).toBeInTheDocument();
    fireEvent.change(screen.getByLabelText('A video'), { target: { files: [new File(['x'], 'notes.txt')] } });
    expect(await screen.findByText(/notes.txt is not a video/)).toBeInTheDocument();
    expect(starts).toEqual([]);
  });
  it('is not possible once there are none left for the day', async () => {
    standing = { ...standing, left: 0 };
    choose();
    expect(await screen.findByText('That is all for today')).toBeInTheDocument();
    expect(screen.getByRole('button', { name: 'Choose a file' })).toBeDisabled();
  });
});

describe('a project’s file', () => {
  it('does not take the place of the same incident saved here', async () => {
    saveOne({ name: 'Mine' });
    const made = await bringIn(new File(['x'], 'a.offside.zip'), () => {});
    expect(made.incident_id).not.toBe(A);
    await saveNow();
    expect(shelf.kept.get(A)!.name).toBe('Mine');
    expect(shelf.kept.size).toBe(2);
  });
});

describe('the first screen', () => {
  it('starts no backend, and says what can be done', async () => {
    render(<SiteLibrary />);
    expect(await screen.findByText(/You can check 2 new incidents a day/)).toBeInTheDocument();
    expect(screen.getByText(/There is no account/)).toBeInTheDocument();
    expect(asked).toEqual(['GET /door']);
  });
  it('lists what is saved, renames it and deletes it without a backend', async () => {
    saveOne({ name: 'Cup final' });
    render(<SiteLibrary />);
    expect(await screen.findByText('Cup final')).toBeInTheDocument();
    expect(screen.getByText(/saved in this browser, and nowhere else/)).toBeInTheDocument();
    fireEvent.click(screen.getByRole('button', { name: 'Change Cup final' }));
    fireEvent.click(screen.getByRole('button', { name: 'Rename' }));
    fireEvent.change(screen.getByRole('textbox', { name: 'Name of the project' }), { target: { value: 'Semi-final' } });
    fireEvent.submit(screen.getByRole('textbox', { name: 'Name of the project' }));
    expect(await screen.findByText('Semi-final')).toBeInTheDocument();
    fireEvent.click(screen.getByRole('button', { name: 'Change Semi-final' }));
    fireEvent.click(screen.getByRole('button', { name: 'Delete' }));
    expect(screen.getByText(/cannot be put back/)).toBeInTheDocument();
    fireEvent.click(screen.getByRole('button', { name: 'Delete' }));
    await waitFor(() => expect(shelf.kept.size).toBe(0));
    expect(asked.filter((a) => !a.includes('/door'))).toEqual([]);
    expect(starts).toEqual([]);
  });
  it('asks before deleting everything', async () => {
    saveOne();
    shelf.videos.set(VIDEO, { name: 'final.mp4', file: new Blob(['v']) });
    shelf.videos.set('vid_nobody', { name: 'old.mp4', file: new Blob(['v']) });
    render(<SiteLibrary />);
    fireEvent.click(await screen.findByRole('button', { name: 'Delete everything' }));
    expect([...shelf.videos.keys()]).toEqual([VIDEO]); // one that belongs to nothing is not kept
    expect(shelf.kept.size).toBe(1);
    fireEvent.click(screen.getByRole('button', { name: 'Delete' }));
    await waitFor(() => expect(shelf.kept.size + shelf.videos.size).toBe(0));
  });
  it('is closed when the credit is used up, with the download as the way out', async () => {
    standing = { ...standing, open: false, why: 'credit', again: '2027-02-01T00:00:00.000Z' };
    saveOne({ name: 'Cup final' });
    render(<SiteLibrary />);
    expect(await screen.findByText(/graphics time for this month/)).toBeInTheDocument();
    expect(screen.getByRole('button', { name: 'New incident' })).toBeDisabled();
    expect(screen.getByRole('link', { name: 'App for Windows' })).toBeInTheDocument();
    expect(screen.getByText('Cup final')).toBeInTheDocument();
  });
});

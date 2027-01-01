/**
 * The visitor's backend: started when something needs it, and brought back
 * when it is gone. It ends by itself after two minutes without a request, and
 * now and then Modal takes one away in the middle of its work. What was saved
 * in the browser is then sent to a new one, under the same addresses.
 *
 * A page that only waited goes on where it was: its request is sent again. One
 * that had something running, or changes that were not saved yet, is opened
 * afresh, as it shows things the new backend does not have.
 *
 * A finished incident that is only looked at needs none (`look.ts`). One is
 * started for the first change, which is made as soon as it runs; and when it
 * has ended with everything saved, the screen goes on with what is saved.
 */
import { ApiError, type VideoSummary } from '../video/api';
import { ask, askJson, fromBackend, NoBackend, pause, withJson } from './ask';
import { askDoor, openDoor, type Standing } from './door';
import { openLook, type Look } from './look';
import { sameQuestion } from './same-question';
import { fileOf, getKept } from './shelf';
import { makeStore } from './store';
import { sendFile } from './upload';
import { sendVideo, videoFileOf } from './video-files';
import { whyNot } from './words';

export type Phase =
  /** None was needed yet. */
  | 'off'
  | 'starting'
  /** It runs, and is sent what the page needs. */
  | 'sending'
  | 'ready'
  /** No backend, and why: `standing`. */
  | 'refused'
  /** Something else went wrong: `error`. */
  | 'failed';

export interface BackendState {
  readonly phase: Phase;
  /**
   * What is on screen is `open` as it was saved, and no backend is asked.
   * `waking`: one is being started for a change. `stuck`: there is none to be
   * had, and why is in `phase`. `none`: a backend answers.
   */
  readonly look: 'none' | 'open' | 'waking' | 'stuck';
  /** It was there before: the page is still on screen. */
  readonly again: boolean;
  /** How much of what is being sent has arrived, 0 to 1. */
  readonly share: number | null;
  readonly standing: Standing | null;
  readonly error: string | null;
  /** Goes up when the screen has to be opened afresh. */
  readonly round: number;
  /** Work was lost with the last one: what was made after the last save. */
  readonly lostWork: boolean;
}
export const backend = makeStore<BackendState>({ phase: 'off', look: 'none', again: false, share: null, standing: null, error: null, round: 0, lostWork: false });

/** What the open screen is about: what a new backend has to be sent. */
export interface Need {
  readonly incident?: string;
  readonly video?: string;
}
let need: Need = {};
/** The screen shows the video's frames: it cannot go on with a backend that has no video yet. */
let framesShown = false;
export const showFrames = (on: boolean): void => void (framesShown = on);
/** Answers while nothing is changed. */
let look: Look | null = null;
/** The first one of this screen, whose pictures stay on it: they are the same, whoever answers. */
let drawn: Look | null = null;
/** Moved to when its backend had ended: the screen can show things that a saved incident does not have, as the video. */
let movedToLook = false;
/** The backend is known to have ended. */
let ended = false;
/** The screen that needed something is closed. */
export function needNothing(): void {
  need = {};
  framesShown = false;
  look = null;
  drawn?.pictures.forEach((url) => URL.revokeObjectURL(url));
  drawn = null;
  if (backend.get().look !== 'none') backend.set({ look: 'none' });
}
/** Where a picture of the open screen really is. */
export const lookUrl = (path: string): string => drawn?.pictures.get(sameQuestion(path)) ?? path;
export const openIncident = (): string | null => need.incident ?? null;
/** What the backend has. */
const incidents = new Set<string>();
/** A video the open screen has used, which a new backend does not have yet. */
let usedVideo: string | null = null;
let sendingVideo: Promise<unknown> | null = null;
/** Jobs under way, as far as this page has heard. */
const jobs = new Set<string>();
/** Asked by `saver` and set there: whether changes are not saved yet. */
let hasUnsaved: () => boolean = () => false;
export const tellUnsaved = (it: () => boolean): void => void (hasUnsaved = it);

/** The visitor has used up something, or there is no place: thrown while starting. */
export class Refused extends Error {
  readonly standing: Standing;
  constructor(standing: Standing) {
    super('The server cannot be started now.');
    this.name = 'Refused';
    this.standing = standing;
  }
}
/** It is not in this browser: deleted, or opened from another one's address. */
export class NotKept extends Error {
  constructor(message: string) {
    super(message);
    this.name = 'NotKept';
  }
}

/** A container at Modal takes 16 seconds, up to 30; one that has not come by then is not coming. */
const PATIENCE_MS = 180_000;
/** One that is older than this has been up: if it does not answer, it is lost, but for a request that fails now and then. */
const STARTED_BY_S = 90;
const LOST_AFTER_MS = 3000;
async function waitUntilUp(patience: number): Promise<void> {
  for (const until = Date.now() + patience; ; ) {
    try {
      await ask('/api/features');
      return;
    } catch (err) {
      if (!(err instanceof NoBackend) || err.gone || Date.now() > until) throw err;
      await pause(700);
    }
  }
}
/** Goes up with every new backend, so that a request knows whether the one it failed with is gone already. */
let generation = 0;
/** Whether the screen went on with the last one, or was opened afresh. */
let wentOn = false;
/**
 * `lost`: the one there was did not answer, or is known to have ended. It is
 * always said: the Worker learns of a session's end some time after Modal
 * has ended it, and would give the same one again until then.
 */
async function start(lost: boolean): Promise<void> {
  backend.set({ phase: 'starting', share: null, error: null, standing: null });
  const standing = await openDoor(lost);
  if (!standing.open) throw new Refused(standing);
  await waitUntilUp((standing.age_s ?? 0) > STARTED_BY_S ? LOST_AFTER_MS : PATIENCE_MS);
  generation += 1;
  wentOn = ended = false;
  incidents.clear();
  jobs.clear();
  for (const i of await askJson<readonly { readonly id: string }[]>('/api/incidents')) incidents.add(i.id);
}

const onShare = (share: number) => backend.set({ share });
const NOT_HERE = { incident: 'This incident is not saved in this browser. It may have been deleted, or it was made in another one.', video: 'The video is not here any more. Choose it again.' };
/** Whether a backend is of any use: not for something that is neither here nor on one that runs already. */
async function checkThatItIsSomewhere({ incident, video }: Need): Promise<void> {
  const missing = incident !== undefined && !(await getKept(incident)) ? NOT_HERE.incident : video !== undefined && (await videoFileOf(video)) === null ? NOT_HERE.video : null;
  if (missing !== null && !(await askDoor()).running) throw new NotKept(missing);
}
/** Send it an incident that is saved here. */
async function bringIncident(id: string): Promise<void> {
  const [entry, file] = [await getKept(id), await fileOf(id)];
  if (!entry || !file) {
    // Not saved yet, and made on this very backend.
    const there = await askJson<{ readonly id: string }>(`/api/incidents/${id}`).catch((err: unknown) => {
      if (err instanceof ApiError) throw new NotKept(NOT_HERE.incident);
      throw err;
    });
    incidents.add(there.id);
    return;
  }
  backend.set({ phase: 'sending', share: 0 });
  const upload = await sendFile(file, onShare);
  const body = new FormData();
  body.append('upload', upload);
  const made = await askJson<{ readonly incident_id: string | null }>('/api/projects/import', { method: 'POST', body });
  if (made.incident_id !== id) throw new Error('The saved incident could not be opened under its own name.');
  incidents.add(id);
  // What was set without a backend.
  if (entry.renamed) {
    const { id: project } = await askJson<{ readonly id: string }>('/api/projects', withJson('POST', { incident_id: id }));
    await ask(`/api/projects/${project}`, withJson('PATCH', { name: entry.name }));
  }
  if (entry.own) await ask(`/api/incidents/${id}/workspace`, withJson('PATCH', entry.own));
  if (entry.renamed || entry.own) listener({ kind: 'changed', incident: id });
}
/** Send it a video, unless it has that. */
async function bringVideo(id: string): Promise<void> {
  const there = await askJson<VideoSummary>(`/api/videos/${id}`).catch((err: unknown) => {
    if (err instanceof ApiError && err.status === 404) return null;
    throw err;
  });
  if (there !== null) return;
  const video = await videoFileOf(id);
  if (video === null) throw new NotKept(NOT_HERE.video);
  backend.set({ phase: 'sending', share: 0 });
  await sendVideo(video.file, video.name, onShare);
}

/** One at a time: whoever else needs the backend waits for the same. */
let working: Promise<unknown> | null = null;
function alone<T>(act: () => Promise<T>): Promise<T> {
  const before = working ?? Promise.resolve();
  const mine = before.catch(() => undefined).then(act);
  working = mine;
  const over = () => {
    if (working === mine) working = null;
  };
  mine.then(over, over);
  return mine;
}
function fail(err: unknown): void {
  if (err instanceof Refused) backend.set({ phase: 'refused', standing: err.standing, share: null });
  else backend.set({ phase: 'failed', error: err instanceof Error ? err.message : String(err), share: null });
}

async function sendNeeded(): Promise<void> {
  if (need.incident !== undefined && !incidents.has(need.incident)) await bringIncident(need.incident);
  if (need.video !== undefined) await bringVideo(need.video);
}
/**
 * Have a backend that has what the screen needs. What goes wrong is in
 * `backend`, and thrown. `lost`: the one there was did not answer.
 */
export function bring(what: Need, lost = false): Promise<void> {
  need = what;
  usedVideo = null;
  return alone(async () => {
    const { phase } = backend.get();
    try {
      const running = phase === 'ready' && !lost;
      if (!running) await checkThatItIsSomewhere(what);
      if (!running) backend.set({ again: false, lostWork: false });
      try {
        if (!running) await start(lost);
        await sendNeeded();
      } catch (err) {
        // It has ended since it was last asked, or was lost: once more, with a new one.
        if (!(err instanceof NoBackend)) throw err;
        await start(true);
        await sendNeeded();
      }
      backend.set({ phase: 'ready', share: null });
    } catch (err) {
      // Nothing is wrong with the backend, if there is one.
      if (err instanceof NotKept) backend.set({ phase: backend.get().phase === phase ? phase : 'ready', share: null });
      else fail(err);
      throw err;
    }
  });
}
/** Look at an incident as it was saved, if that can be done now. */
async function lookAt(what: Need): Promise<boolean> {
  // What a backend has and this browser has not is not to be missed.
  if (what.incident === undefined || what.video !== undefined || jobs.size > 0 || hasUnsaved()) return false;
  const found = await openLook(what.incident, drawn);
  if (found === null) return false;
  if (need !== what || hasUnsaved()) {
    if (found.pictures !== drawn?.pictures) found.pictures.forEach((url) => URL.revokeObjectURL(url));
    return false;
  }
  look = found;
  drawn ??= found;
  backend.set({ look: 'open' });
  return true;
}
/** Have what a screen shows: an incident as it was saved, where it can be looked at like that, else a backend that has it. */
export async function show(what: Need): Promise<void> {
  need = what;
  movedToLook = false;
  // Of another screen.
  if (['refused', 'failed'].includes(backend.get().phase)) backend.set({ phase: 'off' });
  if (await lookAt(what)) return;
  if (need !== what) return forNobody();
  await bring(what, ended);
  if (what.incident !== undefined) listener({ kind: 'opened', incident: what.incident });
}
let waking: Promise<void> | null = null;
/** The backend is needed after all. What goes wrong is in `backend`, and thrown. */
export function wake(): Promise<void> {
  if (look === null) return Promise.resolve();
  const [what, video] = [need, usedVideo];
  waking ??= (async () => {
    backend.set({ look: 'waking' });
    try {
      await bring(what, ended);
      if (need !== what) return;
      look = null;
      backend.set({ look: 'none' });
      if (video !== null) sendAgain(video);
    } catch (err) {
      if (err instanceof NotKept) fail(err);
      if (need === what) backend.set({ look: 'stuck' });
      throw err;
    } finally {
      waking = null;
    }
  })();
  return waking;
}
/** Go on looking without one. */
export const lookOn = (): void => backend.set({ look: 'open' });

/** After something went wrong: from the beginning, for the same screen. */
export function tryAgain(): void {
  if (look !== null) return void wake().catch(() => undefined);
  backend.set({ phase: 'off', round: backend.get().round + 1 });
}
/** An incident has been brought in from a file: it is not saved here yet. */
export function tookIn(id: string): void {
  incidents.add(id);
  listener({ kind: 'changed', incident: id });
}
/** Do the same to an incident on the backend as was done to the saved one, if it has it. Nothing depends on it: a new one is told by the saved one. */
async function alsoThere(id: string, init: RequestInit): Promise<void> {
  if (!incidents.has(id)) return;
  try {
    const { id: project } = await askJson<{ readonly id: string }>('/api/projects', withJson('POST', { incident_id: id }));
    await ask(`/api/projects/${project}`, init);
  } catch {
    incidents.delete(id);
  }
}
export const renameThere = (id: string, name: string | null) => alsoThere(id, withJson('PATCH', { name }));
export const deleteThere = async (id: string) => {
  await alsoThere(id, { method: 'DELETE' });
  incidents.delete(id);
};
/** What was lost with the last backend has been said. */
export const saidSo = (): void => backend.set({ lostWork: false });

/** Whether there is one after all: a single request can fail. */
async function isThere(): Promise<boolean> {
  for (let tries = 0; tries < 3; tries++) {
    if (tries > 0) await pause(1200);
    try {
      await ask('/api/features');
      return true;
    } catch (err) {
      if (err instanceof NoBackend && err.gone) return false;
    }
  }
  return false;
}
/**
 * Bring the backend back. Whether the screen can go on: if not, it is opened
 * afresh. `failedWith`: the generation that did not answer; `afresh`: the
 * screen cannot go on in any case.
 */
function bringBack(gone: boolean, failedWith: number, afresh = false): Promise<boolean> {
  return alone(async () => {
    if (look !== null) return true;
    if (generation !== failedWith) return wentOn; // done already, for another request
    if (!gone && (await isThere())) return !afresh;
    if (!afresh && !framesShown && (await lookAt(need))) {
      movedToLook = ended = true;
      backend.set({ phase: 'off' });
      return true;
    }
    const lostWork = jobs.size > 0 || hasUnsaved();
    const goOn = !afresh && !lostWork && !framesShown;
    backend.set({ again: true, lostWork });
    try {
      await start(true);
      await sendNeeded();
    } catch (err) {
      fail(err);
      throw err;
    }
    wentOn = goOn;
    const video = usedVideo;
    usedVideo = null;
    // Not waited for: most of what is left to do on a screen that goes on needs no video.
    if (goOn && video !== null) sendAgain(video);
    backend.set({ phase: 'ready', again: false, share: null, round: backend.get().round + (goOn ? 0 : 1) });
    return goOn;
  });
}
function sendAgain(video: string): void {
  sendingVideo = videoFileOf(video).then(async (v) => {
    if (v !== null) await sendVideo(v.file, v.name);
    usedVideo = video;
  }).catch(() => undefined).finally(() => void (sendingVideo = null));
}
const NEEDS_VIDEO = /^\/api\/(videos\/|projects\/[^/]+\/(tracking|refresh|moment)|incidents\/[^/]+\/open)/;

/** Never: what the old screen still waits for is of no use to the new one. */
const forNobody = () => new Promise<never>(() => {});

/** From what is saved; null: a backend runs by now. */
async function lookUp(at: Look, url: string, init?: RequestInit): Promise<Response | null> {
  const answer = await at.answer(url, init);
  if (init?.signal?.aborted) throw new DOMException('It was not wanted any more.', 'AbortError');
  if (answer !== null) return answer;
  const cannot = (why: string) => Response.json({ detail: why }, { status: 503 });
  const { phase, standing } = backend.get();
  // This is sent again by itself until it is saved: to be told once that there is no backend is enough.
  if (phase === 'refused' && standing !== null && url.endsWith('/workspace')) return cannot(whyNot(standing).title);
  console.debug('This needs the server:', init?.method ?? 'GET', url);
  try {
    await wake();
  } catch (err) {
    if (look !== at) return forNobody();
    return cannot(err instanceof Refused ? whyNot(err.standing).title : err instanceof Error ? err.message : String(err));
  }
  return look === null ? null : forNobody(); // another screen is open
}

/** `fetch` for everything the interface asks of the backend. */
export async function send(url: string, init?: RequestInit): Promise<Response> {
  for (let tries = 0; ; tries++) {
    if (look !== null) {
      const answer = await lookUp(look, url, init);
      if (answer !== null) return answer;
    }
    // While it is being brought back, everything waits.
    await working?.catch(() => undefined);
    if (look !== null) continue;
    if (sendingVideo !== null && NEEDS_VIDEO.test(url)) await sendingVideo;
    const askedOf = generation;
    try {
      const response = await fromBackend(url, init);
      heard(url, init?.method ?? 'GET', response);
      return response;
    } catch (err) {
      if (!(err instanceof NoBackend)) throw err;
      if (init?.signal?.aborted) throw new DOMException('It was not wanted any more.', 'AbortError');
      if (tries >= 3) throw new ApiError('The server does not answer. Try again in a moment.', 503);
      if (!(await bringBack(err.gone, askedOf))) return forNobody();
    }
  }
}

/** A picture did not come. If that is for want of a backend, the screen is opened afresh with a new one: pictures do not try again. */
export function pictureFailed(url: string): void {
  if (!url.startsWith('/api/')) return;
  if (look === null) lookAfterIt();
  // One of the video, which went with the backend.
  else if (movedToLook) backend.set({ round: backend.get().round + 1 });
}
/** Bring the backend back if it is gone, and open the screen afresh. */
export function lookAfterIt(): void {
  if (working !== null || backend.get().phase !== 'ready') return;
  const askedOf = generation;
  ask('/api/features').catch((err: unknown) => {
    if (err instanceof NoBackend) bringBack(err.gone, askedOf, true).catch(() => undefined);
  });
}

// --- what is learnt from the answers that go by ----------------------------------

type Listener = (what: { readonly kind: 'changed' | 'finished' | 'opened'; readonly incident: string | null }) => void;
let listener: Listener = () => {};
/** `changed`: something in the open incident is not as it was saved. `finished`: a job has made something. `opened`: on a backend, as it is saved. */
export const listen = (to: Listener): void => void (listener = to);

/** These leave everything as it is. (Whoever is confirmed, renamed or placed is a change.) */
const CHANGES_NOTHING = /(\/(open|solve|warm-up|report|sample|cancel|preparation|import)|\/api\/projects|\/api\/uploads\/.*)$/;

function heard(url: string, method: string, response: Response): void {
  const path = url.split('?')[0]!;
  if (method === 'GET') {
    const video = /^\/api\/videos\/([^/]+)\/frames$/.exec(path);
    if (video && response.ok) usedVideo = video[1]!;
    if (response.ok && /^\/api\/(jobs(\/|$)|videos\/[^/]+\/pass-scans\/)/.test(path)) void readJobs(response.clone());
    return;
  }
  if (!response.ok) return;
  if (path === '/api/incidents') {
    void response.clone().json().then(({ id }: { id: string }) => {
      incidents.add(id);
      listener({ kind: 'changed', incident: id });
    }, () => undefined);
  } else if (method === 'DELETE' && /^\/api\/projects\/[^/]+$/.test(path)) return; // whoever deletes it sees to the rest
  else if (response.status === 202) void readJobs(response.clone());
  // By its own name where it has one: the last change of a screen is sent as that is closed.
  else if (!CHANGES_NOTHING.test(path)) listener({ kind: 'changed', incident: /^\/api\/incidents\/(inc_\w+)/.exec(path)?.[1] ?? null });
}

interface SomeJob {
  readonly id: string;
  readonly state: string;
}
const isUnderWay = (state: string) => ['queued', 'running', 'stopping'].includes(state);
async function readJobs(response: Response): Promise<void> {
  const said = (await response.json().catch(() => null)) as SomeJob | readonly SomeJob[] | { readonly scan: SomeJob } | null;
  if (said === null) return;
  for (const job of 'scan' in said ? [said.scan] : Array.isArray(said) ? (said as readonly SomeJob[]) : [said as SomeJob]) {
    if (typeof job.id !== 'string') continue;
    if (isUnderWay(job.state)) jobs.add(job.id);
    else if (jobs.delete(job.id)) listener({ kind: 'finished', incident: null });
  }
}

/** For tests: as if the page had just been opened. */
export function forgetBackend(): void {
  needNothing();
  incidents.clear();
  jobs.clear();
  usedVideo = null;
  sendingVideo = null;
  working = null;
  waking = null;
  generation = 0;
  wentOn = movedToLook = ended = false;
  backend.set({ phase: 'off', look: 'none', again: false, share: null, standing: null, error: null, round: 0, lostWork: false });
}

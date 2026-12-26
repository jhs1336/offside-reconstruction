import { afterEach, beforeEach, expect, it, vi } from 'vitest';
import { activeJobs, cancelJob, finished, projectOf, startReconstruction, Stopped, type Job } from './projects-api';

const job = (more: Partial<Job>): Job => ({
  id: 'job_1', kind: 'reconstruction', project_id: 'prj_1', incident_id: 'inc_1', state: 'running', stage: null, done: 0, total: 0, cancelling: false, progress: null, stage_id: null, stage_started_at: null, first_progress: null, first_progress_at: null, stages: [],
  created_at: '', started_at: null, finished_at: null, error: null, result_url: '', ...more,
});
/** What the backend answers, one after another. */
let answers: unknown[];
let calls: [string, RequestInit | undefined][];

beforeEach(() => {
  vi.useFakeTimers();
  calls = [];
  vi.stubGlobal('fetch', async (url: string, init?: RequestInit) => {
    calls.push([url, init]);
    return { ok: true, status: 200, json: async () => answers.shift() };
  });
});
afterEach(() => {
  vi.useRealTimers();
  vi.unstubAllGlobals();
});

it('asks about a job until it is done, and tells of each stage once', async () => {
  answers = [job({ stage: 'Finding heads', total: 2 }), job({ stage: 'Finding heads', total: 2 }), job({ stage: 'Rebuilding', done: 1, total: 2 }), job({ state: 'done', done: 2, total: 2 })];
  const stages: (string | null)[] = [];
  const end = finished(job({ state: 'queued' }), { onStage: (j) => stages.push(j.stage) });
  await vi.runAllTimersAsync();
  await end;
  expect(stages).toEqual(['Finding heads', 'Rebuilding']);
  expect(calls.map(([url]) => url)).toEqual(Array(4).fill('/api/jobs/job_1'));
});

it('throws why a job failed', async () => {
  answers = [job({ state: 'failed', error: 'The detector could not be loaded.' })];
  const end = expect(finished(job({}))).rejects.toThrow('The detector could not be loaded.');
  await vi.runAllTimersAsync();
  await end;
});

it('says when a job was stopped, and stops asking when nobody waits any more', async () => {
  answers = [job({ state: 'cancelled' })];
  let end = expect(finished(job({}))).rejects.toThrow(Stopped);
  await vi.runAllTimersAsync();
  await end;
  const leaving = new AbortController();
  const progress = { done: 3, total: 9, part: 'flow', share: null };
  answers = [job({ progress }), job({ progress })];
  const seen: unknown[] = [];
  calls = [];
  end = expect(finished(job({}), { onPoll: (j) => seen.push(j.progress), signal: leaving.signal })).rejects.toThrow();
  await vi.advanceTimersByTimeAsync(800);
  leaving.abort();
  await vi.runAllTimersAsync();
  await end;
  expect(seen).toEqual([null, progress]);
  expect(calls).toHaveLength(1);
});

it('finds the jobs of an incident that still run, and stops one', async () => {
  answers = [[job({})], job({ cancelling: true })];
  const [running] = await activeJobs('inc_1');
  expect((await cancelJob(running.id)).cancelling).toBe(true);
  expect(calls.map(([url, init]) => [init?.method ?? 'GET', url])).toEqual([['GET', '/api/jobs?active=true&incident_id=inc_1'], ['POST', '/api/jobs/job_1/cancel']]);
});

it('finds the project of an incident and starts its reconstruction', async () => {
  answers = [{ id: 'prj_1' }, job({ state: 'queued' })];
  const started = await startReconstruction(await projectOf('inc_1'), { approach: 'hybrid', people: 'roles', frames: 2 });
  expect(started.state).toBe('queued');
  expect(calls.map(([url, init]) => [init?.method, url, JSON.parse(String(init?.body))])).toEqual([
    ['POST', '/api/projects', { incident_id: 'inc_1' }],
    ['POST', '/api/projects/prj_1/reconstruction', { approach: 'hybrid', people: 'roles', frames: 2 }],
  ]);
});

it('waits for a backend that does not answer for a moment, as the job goes on without being asked about', async () => {
  const answering = fetch;
  let away = 3;
  // Not there at all, then the development server answering in its place, with nothing in it.
  vi.stubGlobal('fetch', async (url: string, init?: RequestInit) => {
    if (away-- <= 0) return answering(url, init);
    if (away > 0) throw new TypeError('Failed to fetch');
    return new Response(null, { status: 500 });
  });
  answers = [job({ state: 'done' })];
  const end = finished(job({}));
  await vi.runAllTimersAsync();
  await end;
  expect(calls).toHaveLength(1);
});

it('gives up on one that stays away, and takes an error of its own at its word', async () => {
  vi.stubGlobal('fetch', async () => {
    throw new TypeError('Failed to fetch');
  });
  let end = expect(finished(job({}))).rejects.toThrow('Could not reach the backend');
  await vi.runAllTimersAsync();
  await end;
  vi.stubGlobal('fetch', async () => new Response('Internal Server Error', { status: 500, statusText: 'Internal Server Error' }));
  end = expect(finished(job({}))).rejects.toThrow('500 Internal Server Error');
  await vi.runAllTimersAsync();
  await end;
});

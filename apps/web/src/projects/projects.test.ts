import { afterEach, beforeEach, expect, it, vi } from 'vitest';
import { finished, projectOf, startReconstruction, type Job } from './projects-api';

const job = (more: Partial<Job>): Job => ({
  id: 'job_1', kind: 'reconstruction', project_id: 'prj_1', incident_id: 'inc_1', state: 'running', stage: null, done: 0, total: 0, cancelling: false, progress: null,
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
  let end = expect(finished(job({}))).rejects.toThrow('It was stopped.');
  await vi.runAllTimersAsync();
  await end;
  const leaving = new AbortController();
  const progress = { done: 3, total: 9, part: 'flow' };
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

it('finds the project of an incident and starts its reconstruction', async () => {
  answers = [{ id: 'prj_1' }, job({ state: 'queued' })];
  const started = await startReconstruction(await projectOf('inc_1'), { approach: 'hybrid', people: 'roles', frames: 2 });
  expect(started.state).toBe('queued');
  expect(calls.map(([url, init]) => [init?.method, url, JSON.parse(String(init?.body))])).toEqual([
    ['POST', '/api/projects', { incident_id: 'inc_1' }],
    ['POST', '/api/projects/prj_1/reconstruction', { approach: 'hybrid', people: 'roles', frames: 2 }],
  ]);
});

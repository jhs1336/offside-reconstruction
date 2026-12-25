// @vitest-environment node
import { expect, it } from 'vitest';
import type { Job } from '../../projects/projects-api';
import { JUST_STARTED, runOf, timeLeft, timeText } from './run';

const at = (share: number | null, seconds: number | null = 0, from: { share: number; at: number } | null = null) => ({ share, since: seconds === null ? null : 0, from });
const job = (more: Partial<Job>) => ({ state: 'running', cancelling: false, stage_started_at: null, first_progress: null, first_progress_at: null, progress: null, ...more }) as unknown as Job;

it('goes by what it usually takes at first, then by its own speed', () => {
  expect(timeLeft(at(null), 60, 20_000)).toBe(40);
  // Twice as slow as usual, and well on its way.
  expect(timeLeft(at(0.5), 60, 60_000)).toBe(60);
  expect(timeLeft(at(1), 60, 60_000)).toBe(0);
});

it('leaves the time that loading the models took out of its speed', () => {
  // Loaded for 27 s, then a fifth done in 5 s: as in a real first rebuild.
  const loaded = { share: 0.1, at: 27_000 };
  expect(timeLeft(at(0.3, 0, loaded), null, 32_000)).toBeCloseTo(17.5);
  expect(timeLeft(at(0.6, 0, loaded), 76, 47_000)).toBeCloseTo(16);
  // Nothing more is done yet than when it was first heard of.
  expect(timeLeft(at(0.1, 0, loaded), 76, 28_000)).toBeCloseTo(68.4);
});

it('does not guess when there is nothing to go by', () => {
  expect(timeLeft(at(null), null, 20_000)).toBeNull();
  expect(timeLeft(at(0.01), null, 20_000)).toBeNull();
  expect(timeLeft(at(0.25), null, 20_000)).toBe(60);
  // Longer than usual already.
  expect(timeLeft(at(null), 60, 70_000)).toBeNull();
  expect(timeLeft(at(0.5, null), 60, 70_000)).toBe(30);
});

it('says it in words', () => {
  const run = { ...JUST_STARTED, since: 0 };
  expect(timeText(run, 60, 20_000)).toBe('about 40 s left');
  expect(timeText(run, 300, 20_000)).toBe('about 5 min left');
  expect(timeText(run, 60, 61_000)).toBeNull();
  expect(timeText(run, 60, 100_000)).toBe('Longer than usual, still going');
  expect(timeText({ ...run, share: 1 }, 60, 20_000)).toBe('Finishing');
  expect(timeText({ ...run, stopping: true }, 60, 20_000)).toBe('Stopping');
  expect(timeText(run, null, 20_000)).toBeNull();
});

it('reads a job', () => {
  const bodies = { done: 7, total: 14, part: 'bodies', share: 0.35 };
  expect(runOf(job({ progress: bodies, stage_started_at: '2026-12-25T10:00:00Z' }))).toMatchObject({ share: 0.35, since: Date.UTC(2026, 11, 25, 10), detail: 'Estimating the bodies', canStop: true });
  expect(runOf(job({ progress: { ...bodies, part: null, share: null } })).share).toBe(0.5);
  expect(runOf(job({ progress: bodies, first_progress: { ...bodies, share: 0.1 }, first_progress_at: '2026-12-25T10:00:00Z' })).from).toEqual({ share: 0.1, at: Date.UTC(2026, 11, 25, 10) });
  expect(runOf(job({ state: 'queued' }))).toMatchObject({ share: null, since: null, detail: 'Waiting for its turn' });
});

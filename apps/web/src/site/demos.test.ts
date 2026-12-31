import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import { answerDemo, demoUrl, isDemo, loadDemos } from './demos';
import { sameQuestion } from './same-question';
import { whyUnfit } from './unfit';

const ID = `inc_${'d'.repeat(32)}`;
const FILES: Record<string, unknown> = {
  '/demos/index.json': [{ id: ID, name: 'A demo', file_name: 'a.mp4', about: '', time_s: 1, picture: '/demos/p.jpg', answers: {
    [`/api/incidents/${ID}`]: '/demos/record.json', [`/api/incidents/${ID}/bodies?approach=hybrid`]: '/demos/hybrid.json',
    [`/api/incidents/${ID}/workspace`]: '/demos/workspace.json', '/api/projects': '/demos/projects.json',
  } }],
  '/demos/record.json': { id: ID }, '/demos/hybrid.json': { state: 'current' }, '/demos/workspace.json': { names: { team0: 'Reds' }, confirmed: 5 }, '/demos/projects.json': [],
};
beforeEach(async () => {
  vi.stubGlobal('fetch', vi.fn(async (url: string) => (url in FILES ? Response.json(FILES[url]) : new Response('', { status: 404 }))));
  await loadDemos();
});
afterEach(() => {
  location.hash = '';
  vi.unstubAllGlobals();
});
const told = async (url: string, init?: RequestInit) => {
  const response = await answerDemo(url, init);
  return response && [response.status, await response.json()];
};

describe('a demo', () => {
  it('is answered from its files, however the question is written', async () => {
    expect(isDemo(ID)).toBe(true);
    expect(demoUrl(`/api/incidents/${ID}/bodies?v=2026&approach=hybrid`)).toBe('/demos/hybrid.json');
    expect(await told(`/api/incidents/${ID}`)).toEqual([200, { id: ID }]);
    expect(await told(`/api/incidents/${ID}/verdict`)).toEqual([404, expect.anything()]);
  });
  it('is what a question without a name is about while it is open, and only then', async () => {
    expect(await told('/api/jobs?active=true')).toBeNull();
    expect(demoUrl('/api/projects')).toBe('/api/projects');
    location.hash = `#/incident/${ID}/offside`;
    expect(await told('/api/jobs?active=true')).toEqual([200, []]);
    expect(await told('/api/projects')).toEqual([200, []]);
    expect(await told('/api/incidents/inc_other')).toEqual([404, expect.anything()]);
  });
  it('cannot be changed, but remembers names and steps for this visit', async () => {
    expect(await told(`/api/incidents/${ID}/verdict`, { method: 'PUT', body: '{}' })).toEqual([403, { detail: expect.stringContaining('demo') }]);
    await told(`/api/incidents/${ID}/workspace`, { method: 'PATCH', body: JSON.stringify({ names: { det_001: 'Nine' } }) });
    expect(await told(`/api/incidents/${ID}/workspace`)).toEqual([200, { names: { team0: 'Reds', det_001: 'Nine' }, confirmed: 5 }]);
  });
  it('is not there when its files are not', async () => {
    // A host that answers every address with the page itself.
    vi.stubGlobal('fetch', vi.fn(async () => new Response('<!doctype html>', { headers: { 'content-type': 'text/html' } })));
    await loadDemos();
    expect(isDemo(ID)).toBe(false);
  });
});

it('a question is the same in any order, and whatever only avoids an old picture is left out', () => {
  expect(sameQuestion('/api/x?b=2&a=1&t=9')).toBe('/api/x?a=1&b=2');
  expect(sameQuestion('/api/x?v=1')).toBe('/api/x');
  expect(sameQuestion('/api/x')).toBe('/api/x');
});

describe('a file', () => {
  const LIMITS = { largest_video_mb: 200, longest_video_s: 30 };
  const file = (name: string, size = 1) => Object.defineProperty(new File(['x'], name), 'size', { value: size });
  it('is looked at before anything is started for it', async () => {
    const long = (s: number | null) => async () => s;
    expect(await whyUnfit(file('clip.MP4'), LIMITS, long(30.6))).toBeNull();
    expect(await whyUnfit(file('clip.mkv'), LIMITS, long(null))).toBeNull(); // the browser cannot tell
    expect(await whyUnfit(file('clip.mp4'), LIMITS, long(95))).toMatch(/1:35 long/);
    expect(await whyUnfit(file('clip.mp4', 201e6), LIMITS, long(5))).toMatch(/201 MB/);
    expect(await whyUnfit(file('clip.txt'), LIMITS, long(5))).toMatch(/not a video/);
    expect(await whyUnfit(file('match.mp4', 9e9), { largest_video_mb: null, longest_video_s: null })).toBeNull();
  });
});

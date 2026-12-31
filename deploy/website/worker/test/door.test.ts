import { beforeEach, describe, expect, it, vi } from 'vitest';
import { answer, type Keeper, type Setup } from '../src/door.ts';
import { addressOf, seal, unseal } from '../src/seal.ts';

const SITE = 'https://site.example';
const STANDING = { open: true, why: null, again: null, left: 2, a_day: 2, running: false, age_s: null, idle_s: 120 } as const;

let book: Keeper & { ran: ReturnType<typeof vi.fn>; start: ReturnType<typeof vi.fn>; seen: ReturnType<typeof vi.fn> };
let upstream: ReturnType<typeof vi.fn<(url: string, init: RequestInit) => Promise<Response>>>;
let setup: Setup;
let clock = 1e12;
beforeEach(() => {
  clock += 1e9;
  book = {
    standing: async () => STANDING, start: vi.fn(async () => ({ id: `s${clock}`, token: 'secret token' })),
    seen: vi.fn(async () => {}), leave: async () => {}, mayRun: async () => 'inc_1', ran: vi.fn(async () => {}),
  };
  upstream = vi.fn(async () => new Response('{}', { headers: { 'x-offside-backend': '1' } }));
  setup = { book, modalUrl: 'https://modal.example/', sealKey: 'key', fetch: upstream as unknown as typeof fetch, now: () => clock };
});
/** A browser: it keeps its cookies, and sends them back. */
function browser() {
  const cookies = new Map<string, string>();
  return async (method: string, path: string, headers: Record<string, string> = {}) => {
    const response = await answer(new Request(SITE + path, { method, headers: { cookie: [...cookies].map(([k, v]) => `${k}=${v}`).join('; '), 'cf-connecting-ip': '203.0.113.9', ...headers } }), setup);
    for (const c of response.headers.getSetCookie()) {
      expect(c).toContain('Path=/; Secure; HttpOnly; SameSite=Strict');
      const [name, value] = c.split(';')[0]!.split('=') as [string, string];
      cookies.set(name, value);
    }
    return response;
  };
}
const sent = (n = -1) => {
  const [url, init] = upstream.mock.calls.at(n)!;
  return { url, headers: new Headers(init.headers) };
};

describe('the door', () => {
  it('says how things stand without starting anything', async () => {
    const ask = browser();
    expect(await (await ask('GET', '/door')).json()).toEqual(STANDING);
    expect(book.start).not.toHaveBeenCalled();
    expect(upstream).not.toHaveBeenCalled();
  });
  it('gives a session whose token the browser cannot read', async () => {
    const ask = browser();
    const response = await ask('POST', '/door/start');
    expect(response.headers.get('set-cookie')).not.toContain('secret token');
    await ask('GET', '/api/incidents?x=1');
    expect(sent().url).toBe('https://modal.example/api/incidents?x=1');
    expect(sent().headers.get('modal-authorization')).toBe('Bearer secret token');
  });
  it('says why there is none', async () => {
    book.start = vi.fn(async () => ({ why: 'credit' as const }));
    const response = await browser()('POST', '/door/start');
    expect(response.status).toBe(503);
    expect(await response.json()).toMatchObject({ open: false, why: 'credit' });
  });
  it('knows a browser again', async () => {
    const ask = browser();
    await ask('POST', '/door/start');
    await ask('POST', '/door/start?lost');
    const [[first, a], [second, b]] = book.start.mock.calls as [[{ browser: string }, boolean], [{ browser: string }, boolean]];
    expect(first).toEqual(second);
    expect([a, b]).toEqual([false, true]);
    await browser()('POST', '/door/start');
    expect((book.start.mock.calls[2] as [{ browser: string }])[0].browser).not.toBe(first.browser);
  });
  it('is not opened from another site', async () => {
    expect((await browser()('POST', '/door/start', { origin: 'https://other.example' })).status).toBe(403);
    expect(book.start).not.toHaveBeenCalled();
    expect((await browser()('POST', '/door/start', { origin: SITE })).status).toBe(200);
  });
});

describe('what is passed on', () => {
  let ask: ReturnType<typeof browser>;
  beforeEach(async () => {
    ask = browser();
    await ask('POST', '/door/start');
  });
  it('is nothing without a session', async () => {
    const response = await browser()('GET', '/api/incidents');
    expect(response.status).toBe(401);
    expect(await response.json()).toMatchObject({ door: 'gone' });
    expect(upstream).not.toHaveBeenCalled();
  });
  it('leaves out cookies and whatever is between the Worker and the backend', async () => {
    await ask('POST', '/api/incidents/inc_1/open', { 'x-offside-may-run': '*', 'modal-key': 'k', 'content-type': 'application/json' });
    const { headers } = sent();
    expect(headers.get('cookie')).toBeNull();
    expect(headers.get('modal-key')).toBeNull();
    expect(headers.get('content-type')).toBe('application/json');
    // It runs no model: none may be run by it, should the backend think otherwise.
    expect(headers.get('x-offside-may-run')).toBe('');
  });
  it('says which incidents a model may be run for, and counts the one it was', async () => {
    upstream.mockResolvedValue(new Response('{}', { status: 202, headers: { 'x-offside-backend': '1', 'x-offside-ran': 'inc_1', 'set-cookie': 'a=b' } }));
    const response = await ask('POST', '/api/projects/prj_1/tracking');
    expect(sent().headers.get('x-offside-may-run')).toBe('inc_1');
    expect(book.ran).toHaveBeenCalledWith(expect.objectContaining({ browser: expect.any(String) }), 'inc_1');
    expect(response.status).toBe(202);
    expect(response.headers.get('x-offside-ran')).toBeNull();
    expect(response.headers.get('set-cookie')).toBeNull();
    // A search in a video, too; and written another way it is none at all.
    await ask('POST', '/api/videos/vid_1/pass-scans');
    expect(sent().headers.get('x-offside-may-run')).toBe('inc_1');
    await ask('POST', '/api/projects/prj_1/%74racking');
    expect(sent().headers.get('x-offside-may-run')).toBe('');
    await ask('GET', '/api/incidents');
    expect(sent().headers.has('x-offside-may-run')).toBe(false);
  });
  it('tells Modal’s answers from the backend’s', async () => {
    const door = async (response: Response | Error) => {
      if (response instanceof Error) upstream.mockRejectedValueOnce(response);
      else upstream.mockResolvedValueOnce(response);
      const got = await ask('GET', '/api/incidents/inc_1');
      return [got.status, ((await got.json()) as { door?: string }).door];
    };
    expect(await door(new Response('{"error":"session"}', { status: 401 }))).toEqual([401, 'gone']);
    expect(await door(new Response('', { status: 502 }))).toEqual([502, 'away']);
    expect(await door(new Response('Starting', { status: 503 }))).toEqual([502, 'away']);
    expect(await door(new Error('no connection'))).toEqual([502, 'away']);
    expect(await door(new Response('{"detail":"Unknown"}', { status: 404, headers: { 'x-offside-backend': '1' } }))).toEqual([404, undefined]);
  });
  it('is not written down each time', async () => {
    for (let i = 0; i < 5; i++) await ask('GET', '/api/jobs/job_1');
    expect(book.seen).toHaveBeenCalledTimes(1);
    clock += 30_000;
    await ask('GET', '/api/jobs/job_1');
    expect(book.seen).toHaveBeenCalledTimes(2);
  });
});

describe('what is sealed', () => {
  it('comes back with the same key only', async () => {
    const sealed = await seal({ id: 1 }, 'key');
    expect(await unseal(sealed, 'key')).toEqual({ id: 1 });
    expect(await unseal(sealed, 'other')).toBeNull();
    expect(await unseal(`${sealed.slice(0, -3)}AAA`, 'key')).toBeNull();
    for (const nothing of [null, '', 'a', 'a.b', '%%.%%']) expect(await unseal(nothing, 'key')).toBeNull();
  });
  it('counts a whole IPv6 network as one address', async () => {
    const of = (ip: string) => addressOf(ip, 'key');
    expect(await of('2001:db8:1:2::9')).toBe(await of('2001:0db8:0001:0002:aaaa:bbbb:cccc:dddd'));
    expect(await of('2001:db8:1:2::9')).not.toBe(await of('2001:db8:1:3::9'));
    expect(await of('2001:db8::1')).toBe(await of('2001:db8:0:0:5::'));
    expect(await of('203.0.113.9')).not.toBe(await of('203.0.113.8'));
    expect(await of('203.0.113.9')).not.toContain('203');
  });
});

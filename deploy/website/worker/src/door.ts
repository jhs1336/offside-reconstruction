/**
 * What the Worker answers. `/door` is about the session: how things stand,
 * starting one, leaving. `/api` is the backend's, passed on with the token of
 * the visitor's session, which their browser never sees. Everything else is a
 * file, and does not come here.
 */
import runs from '../../runs-models.json';
import { SEEN_EVERY_MS, type Started, type Visitor } from './ledger.ts';
import type { Standing } from './limits.ts';
import { addressOf, seal, unseal } from './seal.ts';

/** The ledger, wherever it is (`Book` in index.ts). */
export interface Keeper {
  standing(who: Visitor): Promise<Standing>;
  start(who: Visitor, lost: boolean): Promise<Started>;
  seen(id: string): Promise<void>;
  leave(who: Visitor): Promise<void>;
  mayRun(who: Visitor): Promise<string>;
  ran(who: Visitor, incident: string): Promise<void>;
}
export interface Setup {
  readonly book: Keeper;
  /** The backend's address at Modal. */
  readonly modalUrl: string;
  readonly sealKey: string;
  readonly fetch: typeof fetch;
  readonly now: () => number;
}

const BROWSER = '__Host-offside-browser';
const SESSION = '__Host-offside-session';
const FOR_THIS_SITE = 'Path=/; Secure; HttpOnly; SameSite=Strict';
/** What of a request the backend is told. */
const PASSED_ON = ['accept', 'content-type', 'content-length', 'if-none-match', 'if-modified-since', 'range'];
/** Between the Worker and the backend only. */
const [MARK, MAY_RUN, RAN] = ['x-offside-backend', 'x-offside-may-run', 'x-offside-ran'];
const RUNS_A_MODEL = [...runs.for_an_incident, ...runs.for_a_video].map((route) => new RegExp(`^${route.replaceAll('*', '[^/]+')}$`));

interface Session {
  readonly id: string;
  readonly token: string;
}

const cookieOf = (request: Request, name: string) =>
  (request.headers.get('cookie') ?? '').split('; ').find((c) => c.startsWith(`${name}=`))?.slice(name.length + 1) ?? null;
const json = (value: unknown, status = 200, headers: HeadersInit = {}) => {
  const response = Response.json(value, { status, headers });
  response.headers.set('cache-control', 'no-store');
  return response;
};
/** There is no answer from a backend: `gone` for good, or `away`, which can also be still starting. */
const none = (door: 'gone' | 'away') => json({ detail: door === 'gone' ? 'There is no backend for this page any more.' : 'The backend does not answer.', door }, door === 'gone' ? 401 : 502);

/** When a session was last said to be in use, as far as this copy of the Worker knows. */
const told = new Map<string, number>();

export async function answer(request: Request, setup: Setup): Promise<Response> {
  const url = new URL(request.url);
  // Another site's page has no business here, above all not starting anything.
  const from = request.headers.get('origin');
  if (from !== null && from !== url.origin) return json({ detail: 'This is for the site’s own pages.' }, 403);

  const known = cookieOf(request, BROWSER);
  const browser = known !== null && /^[0-9a-f-]{36}$/.test(known) ? known : crypto.randomUUID();
  const who: Visitor = { browser, address: await addressOf(request.headers.get('cf-connecting-ip') ?? 'unknown', setup.sealKey) };
  const introduce = (response: Response) => {
    if (browser !== known) response.headers.append('set-cookie', `${BROWSER}=${browser}; Max-Age=31536000; ${FOR_THIS_SITE}`);
    return response;
  };

  switch (`${request.method} ${url.pathname}`) {
    case 'GET /door':
      return introduce(json(await setup.book.standing(who)));
    case 'POST /door/start': {
      const made = await setup.book.start(who, url.searchParams.has('lost'));
      const standing = await setup.book.standing(who);
      if ('why' in made) return introduce(json({ ...standing, open: false, why: made.why }, 503));
      const session: Session = { id: made.id, token: made.token };
      return introduce(json(standing, 200, { 'set-cookie': `${SESSION}=${await seal(session, setup.sealKey)}; ${FOR_THIS_SITE}` }));
    }
    case 'POST /door/leave':
      await setup.book.leave(who);
      return new Response(null, { status: 204 });
  }
  if (!url.pathname.startsWith('/api/')) return json({ detail: 'Not Found' }, 404);
  const session = await unseal<Session>(cookieOf(request, SESSION), setup.sealKey);
  return session === null ? none('gone') : passOn(request, url, session, who, setup);
}

async function passOn(request: Request, url: URL, session: Session, who: Visitor, { book, modalUrl, fetch, now }: Setup): Promise<Response> {
  const headers = new Headers({ 'modal-authorization': `Bearer ${session.token}` });
  for (const name of PASSED_ON) {
    const value = request.headers.get(name);
    if (value !== null) headers.set(name, value);
  }
  const reads = request.method === 'GET' || request.method === 'HEAD';
  // Said with everything that is not only read: without it, the backend sets no limit.
  if (!reads) headers.set(MAY_RUN, RUNS_A_MODEL.some((r) => r.test(`${request.method} ${url.pathname}`)) ? await book.mayRun(who) : '');
  if (now() - (told.get(session.id) ?? 0) > SEEN_EVERY_MS) {
    told.set(session.id, now());
    await book.seen(session.id);
  }

  let response: Response;
  try {
    response = await fetch(`${modalUrl.replace(/\/+$/, '')}${url.pathname}${url.search}`, { method: request.method, headers, body: reads ? null : request.body, redirect: 'manual', ...(reads ? {} : { duplex: 'half' }) } as RequestInit);
  } catch {
    return none('away');
  }
  if (response.headers.get(MARK) === null) {
    await response.body?.cancel();
    return none([401, 403, 404, 410].includes(response.status) ? 'gone' : 'away');
  }
  const ran = response.headers.get(RAN);
  if (ran !== null) await book.ran(who, ran);
  const passed = new Response(response.body, response);
  for (const name of [RAN, 'set-cookie', 'server']) passed.headers.delete(name);
  passed.headers.set('x-content-type-options', 'nosniff');
  return passed;
}

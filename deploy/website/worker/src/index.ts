/** The website's Worker: puts `door` and `ledger` on Cloudflare. */
import { DurableObject } from 'cloudflare:workers';
import { answer, type Keeper } from './door.ts';
import { Ledger, type Sessions, type Visitor } from './ledger.ts';
import type { Limits } from './limits.ts';

interface Env extends Limits {
  readonly BOOK: DurableObjectNamespace<Book>;
  readonly MODAL_URL: string;
  /** A proxy token of the Modal account, `wk-….ws-…`: it may start sessions. */
  readonly MODAL_TOKEN: string;
  readonly SEAL_KEY: string;
}

/** Modal's own addresses for sessions (its guide, "Sticky sessions"). */
function sessionsOf(env: Env): Sessions {
  const ask = async (what: string, headers: Record<string, string>) => {
    const response = await fetch(`${env.MODAL_URL.replace(/\/+$/, '')}/_modal/sessions/${what}`, { method: 'POST', headers: { authorization: `Bearer ${env.MODAL_TOKEN}`, ...headers } });
    if (!response.ok) throw new Error(`${what}: ${response.status} ${(await response.text()).slice(0, 300)}`);
    return response;
  };
  return {
    start: async () => (await (await ask('start', { 'x-modal-server-session-idle-timeout': String(env.IDLE_S) })).json<{ token: string }>()).token,
    end: async (token) => void (await ask('terminate', { 'x-modal-server-session-token': token })),
  };
}

/** One for the whole site, so that everything is counted in one place. */
export class Book extends DurableObject<Env> implements Keeper {
  private readonly ledger = new Ledger(this.ctx.storage, sessionsOf(this.env), this.env);

  standing(who: Visitor) { return this.ledger.standing(who); }
  start(who: Visitor, lost: boolean) { return this.ledger.start(who, lost); }
  seen(id: string) { return this.ledger.seen(id); }
  leave(who: Visitor) { return this.ledger.leave(who); }
  mayRun(who: Visitor) { return this.ledger.mayRun(who); }
  ran(who: Visitor, incident: string) { return this.ledger.ran(who, incident); }
  override alarm() { return this.ledger.alarm(); }
}

export default {
  fetch(request, env): Promise<Response> {
    const book = env.BOOK.get(env.BOOK.idFromName('the book')) as unknown as Keeper;
    return answer(request, { book, modalUrl: env.MODAL_URL, sealKey: env.SEAL_KEY, fetch: (...args) => fetch(...args), now: Date.now });
  },
} satisfies ExportedHandler<Env>;

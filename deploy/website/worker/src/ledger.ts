/**
 * Who uses how much: the sessions there are, what each visitor has used
 * today, and what the month has cost. A visitor is a browser (a cookie) at an
 * address; both are counted, as a cookie is easily thrown away and an address
 * is shared by a household.
 *
 * It ends sessions too: Modal does so once nothing has been asked for a while,
 * but not when somebody has left or has used up their time.
 */
import type { Limits, Standing, Why } from './limits.ts';

/** As a Durable Object keeps things. */
export interface Store {
  get<T>(key: string): Promise<T | undefined>;
  put<T>(key: string, value: T): Promise<void>;
  delete(key: string): Promise<boolean>;
  list<T>(options: { prefix: string }): Promise<Map<string, T>>;
  setAlarm(at: number): Promise<void>;
}
/** The two things that are asked of Modal. */
export interface Sessions {
  start(): Promise<string>;
  end(token: string): Promise<void>;
}
export interface Visitor {
  readonly browser: string;
  readonly address: string;
}

/** A session, or why there is none. */
export type Started = { readonly id: string; readonly token: string } | { readonly why: Why };

interface Used {
  readonly day: string;
  readonly incidents: readonly string[];
  readonly seconds: number;
}
interface Visit extends Visitor {
  readonly id: string;
  /** Null while Modal is starting it. */
  readonly token: string | null;
  readonly started: number;
  readonly seen: number;
  /** When the page was closed; null while it is open. */
  readonly leaving: number | null;
}

/** A page that is loaded again says goodbye first: so long it is waited for. */
const RELOAD_MS = 15_000;
const LOOK_EVERY_MS = 15_000;
/** The Worker does not pass on every request, so what is known of the last one can be this old. */
export const SEEN_EVERY_MS = 20_000;
/** A session that Modal has not started by then is not coming. */
const STARTING_MS = 6 * 60_000;

const dayOf = (now: number) => new Date(now).toISOString().slice(0, 10);
const monthOf = (now: number) => dayOf(now).slice(0, 7);
const nextDay = (now: number) => new Date(Date.parse(dayOf(now)) + 86_400_000).toISOString();
function nextMonth(now: number): string {
  const at = new Date(now);
  return new Date(Date.UTC(at.getUTCFullYear(), at.getUTCMonth() + 1, 1)).toISOString();
}

export class Ledger {
  private readonly store: Store;
  private readonly sessions: Sessions;
  private readonly limits: Limits;
  private readonly now: () => number;
  private claiming: Promise<unknown> = Promise.resolve();

  constructor(store: Store, sessions: Sessions, limits: Limits, now: () => number = Date.now) {
    this.store = store;
    this.sessions = sessions;
    this.limits = limits;
    this.now = now;
  }

  /** How things stand for a visitor. Whoever asks is there: they have not left. */
  async standing(who: Visitor): Promise<Standing> {
    const visits = await this.visits();
    const mine = this.of(who, visits);
    if (mine?.leaving != null) await this.keep({ ...mine, leaving: null });
    const why = await this.refusal(who, visits, mine);
    return {
      open: why === null,
      why,
      again: why === 'credit' ? nextMonth(this.now()) : why === 'time' ? nextDay(this.now()) : null,
      left: await this.left(who),
      a_day: this.limits.INCIDENTS_A_DAY,
      running: mine?.token != null,
      age_s: mine === null ? null : Math.round(this.secondsOf(mine, this.now())),
      idle_s: this.limits.IDLE_S,
    };
  }

  /** The visitor's session, or a new one. `lost`: the one there was does not answer any more. */
  async start(who: Visitor, lost: boolean): Promise<Started> {
    // One after another: two that look at once would both find a place free, or neither the other's session.
    const claimed = this.claiming.then(() => this.claim(who, lost));
    this.claiming = claimed.catch(() => undefined);
    const got = await claimed;
    if (!('visit' in got)) return got;
    const { visit } = got;
    if (!got.isNew) return this.sameAs(visit);
    try {
      const token = await this.sessions.start();
      await this.keep({ ...visit, token, seen: this.now() });
      return { id: visit.id, token };
    } catch (err) {
      console.error('Modal gave no session:', err);
      await this.store.delete(`visit:${visit.id}`);
      return { why: 'broken' };
    }
  }

  /** The session there is, one that is on its way, or a place for a new one. */
  private async claim(who: Visitor, lost: boolean): Promise<Started | { readonly visit: Visit; readonly isNew: boolean }> {
    let visits = await this.visits();
    const mine = this.of(who, visits);
    if (mine?.token != null) {
      if (!lost) {
        await this.keep({ ...mine, leaving: null, seen: this.now() });
        return { id: mine.id, token: mine.token };
      }
      // It may have ended by itself some time ago.
      await this.end(mine, Math.min(this.now(), mine.seen + this.limits.IDLE_S * 1000));
      visits = await this.visits();
    }
    // Asked for twice at once (two pages): both get the one that is on its way.
    if (mine?.token === null) return { visit: mine, isNew: false };
    const why = await this.refusal(who, visits, null);
    if (why !== null) return { why };
    await this.tidy();
    const started = this.now();
    // Written down before it is there, so that nobody else is given the same place.
    const visit: Visit = { ...who, id: crypto.randomUUID(), token: null, started, seen: started, leaving: null };
    await this.keep(visit);
    await this.store.setAlarm(started + LOOK_EVERY_MS);
    return { visit, isNew: true };
  }

  private async sameAs(visit: Visit): Promise<Started> {
    for (let waited = 0; waited < STARTING_MS; waited += 500) {
      await new Promise((resolve) => setTimeout(resolve, 500));
      const now = await this.store.get<Visit>(`visit:${visit.id}`);
      if (now === undefined) break;
      if (now.token !== null) return { id: now.id, token: now.token };
    }
    return { why: 'broken' };
  }

  /** Something was asked of a session. */
  async seen(id: string): Promise<void> {
    const visit = await this.store.get<Visit>(`visit:${id}`);
    if (visit) await this.keep({ ...visit, seen: this.now() });
  }

  /** The page was closed, or is being loaded again: it is known in a moment which. */
  async leave(who: Visitor): Promise<void> {
    const mine = this.of(who, await this.visits());
    if (mine === null) return;
    await this.keep({ ...mine, leaving: this.now() });
    await this.store.setAlarm(this.now() + RELOAD_MS);
  }

  /** The incidents a model may be run for now: any (`*`), or those it was run for today already. */
  async mayRun(who: Visitor): Promise<string> {
    return (await this.left(who)) > 0 ? '*' : (await this.used('browser', who.browser)).incidents.join();
  }

  /** A model was run for an incident. */
  async ran(who: Visitor, incident: string): Promise<void> {
    for (const [kind, name] of this.both(who)) {
      const used = await this.used(kind, name);
      if (!used.incidents.includes(incident)) await this.store.put(`used:${kind}:${name}`, { ...used, incidents: [...used.incidents, incident] });
    }
  }

  /** Look after the sessions, every so often while there are any. */
  async alarm(): Promise<void> {
    const now = this.now();
    for (const visit of await this.visits()) {
      if (visit.token === null) {
        if (now - visit.started > STARTING_MS) await this.end(visit, now);
        continue;
      }
      const idleAt = visit.seen + this.limits.IDLE_S * 1000;
      if (now > idleAt + SEEN_EVERY_MS) await this.end(visit, idleAt);
      else if (visit.leaving !== null && now - visit.leaving >= RELOAD_MS) await this.end(visit, now);
      else {
        const running = await this.visits();
        if ((await this.overTime(visit, running)) || (await this.isSpent(running))) await this.end(visit, now);
      }
    }
    if ((await this.visits()).length > 0) await this.store.setAlarm(now + LOOK_EVERY_MS);
  }

  // --- the parts ----------------------------------------------------------------

  private async visits(): Promise<Visit[]> {
    return [...(await this.store.list<Visit>({ prefix: 'visit:' })).values()];
  }
  private of(who: Visitor, visits: readonly Visit[]): Visit | null {
    return visits.find((v) => v.browser === who.browser) ?? null;
  }
  private keep(visit: Visit): Promise<void> {
    return this.store.put(`visit:${visit.id}`, visit);
  }
  private both(who: Visitor) {
    return [['browser', who.browser], ['address', who.address]] as const;
  }
  private async used(kind: 'browser' | 'address', name: string): Promise<Used> {
    const day = dayOf(this.now());
    const used = await this.store.get<Used>(`used:${kind}:${name}`);
    return used?.day === day ? used : { day, incidents: [], seconds: 0 };
  }
  private async left(who: Visitor): Promise<number> {
    const [browser, address] = await Promise.all(this.both(who).map(([kind, name]) => this.used(kind, name)));
    return Math.max(0, Math.min(this.limits.INCIDENTS_A_DAY - browser!.incidents.length, this.limits.INCIDENTS_A_DAY_BY_ADDRESS - address!.incidents.length));
  }

  private async refusal(who: Visitor, visits: readonly Visit[], mine: Visit | null): Promise<Why | null> {
    if (await this.isSpent(visits)) return 'credit';
    if (await this.overTime(who, visits)) return 'time';
    const besideThem = visits.filter((v) => v.address === who.address).length;
    if (mine === null && (visits.length >= this.limits.MOST_VISITORS || besideThem >= this.limits.MOST_VISITORS_BY_ADDRESS)) return 'busy';
    return null;
  }
  /** `visits`: those still running, whose time is not written down yet. */
  private async overTime(who: Visitor, visits: readonly Visit[]): Promise<boolean> {
    for (const [kind, name] of this.both(who)) {
      const running = visits.filter((v) => v[kind] === name).reduce((sum, v) => sum + this.secondsOf(v, this.now()), 0);
      const most = kind === 'browser' ? this.limits.MINUTES_A_DAY : this.limits.MINUTES_A_DAY_BY_ADDRESS;
      if ((await this.used(kind, name)).seconds + running >= most * 60) return true;
    }
    return false;
  }
  private async isSpent(visits: readonly Visit[]): Promise<boolean> {
    const month = await this.store.get<{ month: string; seconds: number }>('month');
    const seconds = (month?.month === monthOf(this.now()) ? month.seconds : 0) + visits.reduce((sum, v) => sum + this.secondsOf(v, this.now()), 0);
    return seconds * this.limits.DOLLARS_A_SECOND >= this.limits.CREDIT_DOLLARS - this.limits.LEAVE_DOLLARS;
  }
  private secondsOf(visit: Visit, until: number): number {
    return Math.max(0, until - visit.started) / 1000;
  }

  /** End a session that lasted until then, and write down what it used. */
  private async end(visit: Visit, until: number): Promise<void> {
    await this.store.delete(`visit:${visit.id}`);
    const seconds = this.secondsOf(visit, until);
    for (const [kind, name] of this.both(visit)) {
      const used = await this.used(kind, name);
      await this.store.put(`used:${kind}:${name}`, { ...used, seconds: used.seconds + seconds });
    }
    const [month, before] = [monthOf(this.now()), await this.store.get<{ month: string; seconds: number }>('month')];
    await this.store.put('month', { month, seconds: (before?.month === month ? before.seconds : 0) + seconds });
    // Modal may have ended it by itself.
    if (visit.token !== null) await this.sessions.end(visit.token).catch((err: unknown) => console.warn('A session could not be ended:', err));
  }
  /** Forget what was used on other days. */
  private async tidy(): Promise<void> {
    const day = dayOf(this.now());
    if ((await this.store.get<string>('tidied')) === day) return;
    for (const [key, used] of await this.store.list<Used>({ prefix: 'used:' })) if (used.day !== day) await this.store.delete(key);
    await this.store.put('tidied', day);
  }
}

import { beforeEach, describe, expect, it, vi } from 'vitest';
import { Ledger, type Sessions, type Store, type Visitor } from '../src/ledger.ts';
import type { Limits } from '../src/limits.ts';

const LIMITS: Limits = {
  INCIDENTS_A_DAY: 2, INCIDENTS_A_DAY_BY_ADDRESS: 3, MINUTES_A_DAY: 30, MINUTES_A_DAY_BY_ADDRESS: 60, MOST_VISITORS: 3, MOST_VISITORS_BY_ADDRESS: 2, IDLE_S: 120,
  CREDIT_DOLLARS: 30, LEAVE_DOLLARS: 1, DOLLARS_A_SECOND: 0.0004,
};
const HOME = 'home';
const ann: Visitor = { browser: 'ann', address: HOME };
const ben: Visitor = { browser: 'ben', address: HOME };
const cat: Visitor = { browser: 'cat', address: 'elsewhere' };
const dan: Visitor = { browser: 'dan', address: 'abroad' };

class Shelf implements Store {
  readonly things = new Map<string, unknown>();
  alarmAt: number | null = null;
  get = async <T>(key: string) => structuredClone(this.things.get(key)) as T | undefined;
  put = async <T>(key: string, value: T) => void this.things.set(key, structuredClone(value));
  delete = async (key: string) => this.things.delete(key);
  list = async <T>({ prefix }: { prefix: string }) => new Map([...this.things].filter(([k]) => k.startsWith(prefix)).sort()) as Map<string, T>;
  setAlarm = async (at: number) => void (this.alarmAt = at);
}

let now: number;
let shelf: Shelf;
let ended: string[];
let modal: Sessions;
let ledger: Ledger;
beforeEach(() => {
  now = Date.parse('2027-01-10T12:00:00Z');
  shelf = new Shelf();
  ended = [];
  let n = 0;
  modal = { start: async () => `token${++n}`, end: async (token) => void ended.push(token) };
  ledger = new Ledger(shelf, { start: () => modal.start(), end: (t) => modal.end(t) }, LIMITS, () => now);
});
/** Time goes by, with the alarms that come in it. `using`: whose requests go on meanwhile. */
async function pass(seconds: number, using: readonly string[] = []) {
  const until = now + seconds * 1000;
  while (shelf.alarmAt !== null && shelf.alarmAt <= until) {
    now = shelf.alarmAt;
    shelf.alarmAt = null;
    for (const id of using) await ledger.seen(id);
    await ledger.alarm();
  }
  now = until;
}
async function start(who: Visitor, lost = false) {
  const made = await ledger.start(who, lost);
  if ('why' in made) throw new Error(made.why);
  return made;
}

describe('a session', () => {
  it('is the same one for whoever has one', async () => {
    const first = await start(ann);
    expect(await start(ann)).toEqual(first);
    expect((await start(cat)).token).toBe('token2');
    now += 30_000;
    expect(await ledger.standing(ann)).toMatchObject({ open: true, running: true, left: 2, age_s: 30 });
    expect(await ledger.standing(ben)).toMatchObject({ running: false, age_s: null });
  });
  it('is one when two pages ask at once', async () => {
    vi.useFakeTimers();
    let give = (_: string) => {};
    modal.start = () => new Promise((resolve) => (give = resolve));
    const both = Promise.all([ledger.start(ann, false), ledger.start(ann, false)]);
    await vi.advanceTimersByTimeAsync(2000);
    give('only one');
    await vi.advanceTimersByTimeAsync(1000);
    vi.useRealTimers();
    const [a, b] = await both;
    expect(a).toEqual(b);
    expect(a).toMatchObject({ token: 'only one' });
  });
  it('that was lost is ended, and another one started', async () => {
    await start(ann);
    now += 60_000;
    expect((await start(ann, true)).token).toBe('token2');
    expect(ended).toEqual(['token1']);
  });
  it('that ended by itself is not given again to who says so, nor paid for after its end', async () => {
    await start(ann);
    now += 135_000; // Modal has ended it, and that is not noticed here yet
    expect((await start(ann)).token).toBe('token1');
    now += 1000;
    expect((await start(ann, true)).token).toBe('token2');
    expect((await shelf.get<{ seconds: number }>('month'))!.seconds).toBeLessThanOrEqual(136 + 120);
  });
  it('ends a while after the last request, which is what is paid for', async () => {
    const { id } = await start(ann);
    await pass(300, [id]);
    expect((await ledger.standing(ann)).running).toBe(true);
    await pass(300);
    expect((await ledger.standing(ann)).running).toBe(false);
    const { seconds } = (await shelf.get<{ seconds: number }>('month'))!;
    expect(seconds).toBeGreaterThanOrEqual(300 + 120 - 15);
    expect(seconds).toBeLessThanOrEqual(300 + 120);
    // Nothing is left to look after.
    expect(shelf.alarmAt).toBeNull();
  });
  it('ends soon after the page is closed, and not when it is only loaded again', async () => {
    const { id } = await start(ann);
    await ledger.leave(ann);
    await ledger.standing(ann); // the first thing a page asks
    await pass(30, [id]);
    expect(ended).toEqual([]);
    await ledger.leave(ann);
    await pass(20, [id]);
    expect(ended).toEqual(['token1']);
    await ledger.leave(cat); // who has none
  });
  it('that Modal does not give leaves the place free, and says so', async () => {
    vi.spyOn(console, 'error').mockImplementation(() => {});
    modal.start = async () => { throw new Error('no'); };
    for (let i = 0; i < 5; i++) expect(await ledger.start(ann, false)).toEqual({ why: 'broken' });
    expect((await ledger.standing(ann)).open).toBe(true);
  });
});

describe('the limits', () => {
  it('count an incident once, however often a model is run for it', async () => {
    expect(await ledger.mayRun(ann)).toBe('*');
    for (const id of ['inc_1', 'inc_1', 'inc_2', 'inc_1']) await ledger.ran(ann, id);
    expect((await ledger.standing(ann)).left).toBe(0);
    // Those two can still be gone on with, and saved ones opened.
    expect(await ledger.mayRun(ann)).toBe('inc_1,inc_2');
    expect((await ledger.standing(ann)).open).toBe(true);
    now += 86_400_000;
    expect(await ledger.mayRun(ann)).toBe('*');
  });
  it('count an address too, as a cookie is easily thrown away', async () => {
    await ledger.ran(ann, 'inc_1');
    await ledger.ran(ann, 'inc_2');
    expect((await ledger.standing(ben)).left).toBe(1);
    await ledger.ran(ben, 'inc_3');
    expect(await ledger.mayRun(ben)).toBe('inc_3');
    expect((await ledger.standing(cat)).left).toBe(2);
  });
  it('end a session whose minutes for the day are used up', async () => {
    const { id } = await start(ann);
    await pass(29 * 60, [id]);
    expect(ended).toEqual([]);
    await pass(90, [id]);
    expect(ended).toEqual(['token1']);
    expect(await ledger.start(ann, false)).toEqual({ why: 'time' });
    expect(await ledger.standing(ann)).toMatchObject({ open: false, why: 'time', again: '2027-01-11T00:00:00.000Z' });
    expect((await ledger.standing(ben)).open).toBe(true);
    now = Date.parse('2027-01-11T00:00:01Z');
    expect((await ledger.standing(ann)).open).toBe(true);
  });
  it('are not more visitors at a time than there are places', async () => {
    await start(ann);
    await start(cat);
    await start(dan);
    expect(await ledger.start(ben, false)).toEqual({ why: 'busy' });
    expect(await ledger.standing(ben)).toMatchObject({ open: false, why: 'busy', again: null });
    expect((await ledger.standing(ann)).open).toBe(true);
    await pass(200);
    expect((await ledger.standing(ben)).open).toBe(true);
  });
  it('leave places for others when one address asks for many', async () => {
    await start(ann);
    await start(ben);
    expect(await ledger.start({ browser: 'another cookie', address: HOME }, false)).toEqual({ why: 'busy' });
    expect((await start(ann)).token).toBe('token1');
    await start(cat);
  });
  it('close the site for the month once its credit is used up, and end what runs', async () => {
    await shelf.put('month', { month: '2027-01', seconds: 29 / LIMITS.DOLLARS_A_SECOND - 60 });
    const { id } = await start(cat);
    await pass(90, [id]);
    expect(ended).toEqual(['token1']);
    expect(await ledger.start(ann, false)).toEqual({ why: 'credit' });
    expect(await ledger.standing(ann)).toMatchObject({ open: false, why: 'credit', again: '2027-02-01T00:00:00.000Z' });
    now = Date.parse('2027-02-01T00:00:01Z');
    expect((await ledger.standing(ann)).open).toBe(true);
  });
  it('do not pile up from other days', async () => {
    await ledger.ran(ann, 'inc_1');
    now += 86_400_000;
    await start(cat);
    expect([...shelf.things.keys()].filter((k) => k.startsWith('used:'))).toEqual([]);
  });
});

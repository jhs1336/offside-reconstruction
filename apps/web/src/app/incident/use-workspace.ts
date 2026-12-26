/**
 * What the user calls everyone, and how far they have been through the
 * steps: saved with the incident (`backend/api/workspace.py`), so that any
 * browser opens it as it was left. A change shows at once and is sent a
 * moment later; one that could not be saved is tried again until it is.
 */
import { useCallback, useEffect, useRef, useState } from 'react';
import { requestJson } from '../../video/api';
import { messageOf } from '../format';
import { forget, readKept } from '../keep';
import type { FlightKind } from './flight-path';

export interface Workspace {
  /** By key (`det_003`), and `team0` and `team1`. */
  readonly names: Readonly<Record<string, string>>;
  /** The furthest step they went on to. */
  readonly confirmed: number;
  readonly skippedBodies: boolean;
  readonly momentKept: boolean;
  /** Made referees by the app itself, once. */
  readonly referees: readonly string[];
  /** Flights into the 3D still to come. */
  readonly flights: readonly FlightKind[];
  /** Following the play was stopped, until they go on with it. */
  readonly held: boolean;
}
export const NOTHING_SAVED: Workspace = { names: {}, confirmed: 1, skippedBodies: false, momentKept: false, referees: [], flights: [], held: false };

interface Saved {
  readonly names: Readonly<Record<string, string>>;
  readonly confirmed: number;
  readonly skipped_bodies: boolean;
  readonly moment_kept: boolean;
  readonly referees: readonly string[];
  readonly flights: readonly FlightKind[];
  readonly held: boolean;
}
type Change = Partial<Saved>;

const fromSaved = (s: Saved): Workspace => ({
  names: s.names, confirmed: s.confirmed, skippedBodies: s.skipped_bodies, momentKept: s.moment_kept, referees: s.referees, flights: s.flights, held: s.held,
});
const toSaved = (w: Workspace): Saved => ({
  names: w.names, confirmed: w.confirmed, skipped_bodies: w.skippedBodies, moment_kept: w.momentKept, referees: w.referees, flights: w.flights, held: w.held,
});
const same = (a: unknown, b: unknown) => JSON.stringify(a) === JSON.stringify(b);

/** What to send to turn one into the other (null: nothing). A name taken away is sent empty. */
export function changeBetween(before: Workspace, after: Workspace): Change | null {
  const [a, b] = [toSaved(before), toSaved(after)];
  const names = Object.fromEntries([...new Set([...Object.keys(a.names), ...Object.keys(b.names)])]
    .filter((k) => (a.names[k] ?? '') !== (b.names[k] ?? '')).map((k) => [k, b.names[k] ?? '']));
  const rest = Object.fromEntries(Object.entries(b).filter(([k, v]) => k !== 'names' && !same(v, a[k as keyof Saved])));
  const change: Change = { ...rest, ...(Object.keys(names).length > 0 ? { names } : {}) };
  return Object.keys(change).length > 0 ? change : null;
}
const together = (a: Change | null, b: Change | null): Change | null =>
  a === null || b === null ? (a ?? b) : { ...a, ...b, ...(a.names || b.names ? { names: { ...a.names, ...b.names } } : {}) };
const withChange = (w: Workspace, change: Change | null): Workspace => {
  if (change === null) return w;
  const s = toSaved(w);
  return fromSaved({ ...s, ...change, names: { ...s.names, ...change.names } });
};

// --- what this browser kept before the backend did (until 2026-12-25) ---------
const oldKeys = (id: string) => [`names.${id}`, `progress.${id}`, `held.${id}`] as const;
/** Joined with what the backend has: that comes first, and nothing only this browser knows is lost. */
export function withBrowsers(id: string, saved: Workspace | null): Workspace {
  const [namesKey, progressKey, heldKey] = oldKeys(id);
  const names = readKept<Record<string, string>>(namesKey, {});
  const progress = readKept<Partial<Workspace>>(progressKey, {});
  const own = Object.fromEntries(Object.entries(names).filter(([, name]) => name.trim() !== ''));
  if (saved !== null) return { ...saved, names: { ...own, ...saved.names }, confirmed: Math.max(saved.confirmed, progress.confirmed ?? 1) };
  return { ...NOTHING_SAVED, ...progress, names: own, held: readKept(heldKey, false) };
}

const urlOf = (id: string) => `/api/incidents/${encodeURIComponent(id)}/workspace`;
/** Changes on their way, by incident: one opened again waits for its own. */
const sending = new Map<string, Promise<unknown>>();
const SOON_MS = 400;
const AGAIN_MS = 5000;

export function useWorkspace(id: string) {
  const [value, setValue] = useState(NOTHING_SAVED);
  const [ready, setReady] = useState(false);
  /** It could not be read. */
  const [error, setError] = useState<string | null>(null);
  /** The last change could not be saved yet, and why. */
  const [unsaved, setUnsaved] = useState<string | null>(null);
  const now = useRef(NOTHING_SAVED);
  const pending = useRef<Change | null>(null);
  const timer = useRef(0);
  const left = useRef(false);

  const show = useCallback((next: Workspace) => {
    now.current = next;
    setValue(next);
  }, []);
  /** Send what has changed, after whatever is on its way. Never throws: what fails stays to be sent. */
  const flush = useCallback(async function send(): Promise<void> {
    clearTimeout(timer.current);
    await sending.get(id);
    const change = pending.current;
    if (change === null) return;
    pending.current = null;
    const sent = requestJson(urlOf(id), { method: 'PATCH', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(change), keepalive: true }).then(
      () => setUnsaved(null),
      (err: unknown) => {
        pending.current = together(change, pending.current);
        setUnsaved(messageOf(err));
        if (!left.current) timer.current = window.setTimeout(() => void send(), AGAIN_MS);
      },
    ).finally(() => {
      if (sending.get(id) === sent) sending.delete(id);
    });
    sending.set(id, sent);
    await sent;
  }, [id]);
  const change = useCallback((next: (value: Workspace) => Workspace) => {
    const after = next(now.current);
    const by = changeBetween(now.current, after);
    if (by === null) return;
    show(after);
    pending.current = together(pending.current, by);
    clearTimeout(timer.current);
    timer.current = window.setTimeout(() => void flush(), SOON_MS);
  }, [show, flush]);
  /** Read it again: the backend gives everyone's names to their new keys when it has looked for them again. */
  const reload = useCallback(async () => {
    await flush();
    const saved = await requestJson<Saved | null>(urlOf(id));
    show(withChange(saved === null ? NOTHING_SAVED : fromSaved(saved), pending.current));
  }, [id, show, flush]);

  useEffect(() => {
    const controller = new AbortController();
    void (async () => {
      try {
        await sending.get(id);
        const saved = await requestJson<Saved | null>(urlOf(id), { signal: controller.signal });
        if (controller.signal.aborted) return;
        const there = saved === null ? null : fromSaved(saved);
        const all = withBrowsers(id, there);
        const handedOver = changeBetween(there ?? NOTHING_SAVED, all);
        pending.current = together(handedOver, pending.current);
        show(withChange(all, pending.current));
        setReady(true);
        await flush();
        // Only once the backend has it.
        if (pending.current === null) oldKeys(id).forEach(forget);
      } catch (err) {
        if (!controller.signal.aborted) setError(messageOf(err));
      }
    })();
    return () => controller.abort();
  }, [id, show, flush]);
  // Leaving within the moment before it is sent.
  useEffect(() => {
    left.current = false;
    const leave = () => void flush();
    window.addEventListener('pagehide', leave);
    return () => {
      window.removeEventListener('pagehide', leave);
      left.current = true;
      leave();
    };
  }, [flush]);

  return { value, ready, error, unsaved, change, reload, flush };
}

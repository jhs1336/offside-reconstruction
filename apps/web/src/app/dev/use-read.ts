import { useCallback, useEffect, useState } from 'react';
import { messageOf } from '../format';

export interface Read<T> {
  /** The latest answer: kept while it is read again, dropped when `key` changes. */
  readonly data: T | null;
  readonly error: string | null;
  readonly again: () => void;
}

/** Read something whenever `key` changes (null: not now), and every `everyMs` if given. When only `version` changes, what was read stays until the new is there. */
export function useRead<T>(key: string | null, read: (signal: AbortSignal) => Promise<T>, everyMs?: number, version?: string): Read<T> {
  const [answer, setAnswer] = useState<{ readonly key: string; readonly data: T | null; readonly error: string | null } | null>(null);
  const [round, setRound] = useState(0);
  useEffect(() => {
    if (key === null) return;
    const controller = new AbortController();
    let timer: number | undefined;
    const once = () => {
      read(controller.signal).then(
        (data) => setAnswer({ key, data, error: null }),
        (err: unknown) => {
          if (!controller.signal.aborted) setAnswer((a) => ({ key, data: a?.key === key ? a.data : null, error: messageOf(err) }));
        },
      ).finally(() => {
        if (everyMs !== undefined && !controller.signal.aborted) timer = window.setTimeout(once, everyMs);
      });
    };
    once();
    return () => {
      controller.abort();
      window.clearTimeout(timer);
    };
    // `read` belongs to `key`: it is read again when that changes, not on every draw.
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [key, round, everyMs, version]);
  const again = useCallback(() => setRound((n) => n + 1), []);
  const mine = answer !== null && answer.key === key ? answer : null;
  return { data: mine?.data ?? null, error: mine?.error ?? null, again };
}

/** One action at a time, with its error. */
export function useAct(): { readonly busy: string | null; readonly error: string | null; readonly act: (name: string, work: () => Promise<unknown>) => Promise<boolean> } {
  const [busy, setBusy] = useState<string | null>(null);
  const [error, setError] = useState<string | null>(null);
  const act = useCallback(async (name: string, work: () => Promise<unknown>) => {
    setBusy(name);
    setError(null);
    try {
      await work();
      return true;
    } catch (err) {
      setError(messageOf(err));
      return false;
    } finally {
      setBusy(null);
    }
  }, []);
  return { busy, error, act };
}

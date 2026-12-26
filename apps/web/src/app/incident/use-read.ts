import { useEffect, useState } from 'react';
import { messageOf } from '../format';

/** Read again whenever `version` changes (null: not now); what was read stays until then. */
export function useRead<T>(version: unknown, read: ((signal: AbortSignal) => Promise<T>) | null) {
  const [got, setGot] = useState<{ readonly value: T | null; readonly error: string | null }>({ value: null, error: null });
  const on = read !== null;
  useEffect(() => {
    if (read === null) return;
    const controller = new AbortController();
    read(controller.signal).then(
      (value) => !controller.signal.aborted && setGot({ value, error: null }),
      (err: unknown) => !controller.signal.aborted && setGot((g) => ({ ...g, error: messageOf(err) })),
    );
    return () => controller.abort();
    // `read` is another function on every draw, and always reads the same.
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [version, on]);
  return got;
}

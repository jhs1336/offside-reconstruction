/** Choices kept in this browser for next time (never anything the analysis rests on). */
import { useCallback, useState } from 'react';

const PREFIX = 'offside.';

export function readKept<T>(key: string, first: T): T {
  try {
    const text = localStorage.getItem(PREFIX + key);
    if (text === null) return first;
    const value = JSON.parse(text) as T;
    // New choices get their defaults in what was kept before they existed.
    return first !== null && typeof first === 'object' && !Array.isArray(first) ? { ...first, ...value } : value;
  } catch {
    return first;
  }
}

export function keep(key: string, value: unknown): void {
  try {
    localStorage.setItem(PREFIX + key, JSON.stringify(value));
  } catch {
    // Private windows can refuse: the choice then lasts for this visit.
  }
}

export function useKept<T>(key: string, first: T): [T, (change: (value: T) => T) => void] {
  const [held, setHeld] = useState(() => ({ key, value: readKept(key, first) }));
  if (held.key !== key) setHeld({ key, value: readKept(key, first) });
  const change = useCallback(
    (next: (value: T) => T) =>
      setHeld((h) => {
        const value = next(h.value);
        keep(h.key, value);
        return { key: h.key, value };
      }),
    [],
  );
  return [held.value, change];
}

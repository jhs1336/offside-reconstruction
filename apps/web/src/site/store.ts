/** A value outside React that the screen follows. */
import { useSyncExternalStore } from 'react';

export interface Store<T> {
  readonly get: () => T;
  readonly set: (part: Partial<T>) => void;
  readonly use: () => T;
}
export function makeStore<T extends object>(first: T): Store<T> {
  let value = first;
  const listeners = new Set<() => void>();
  const get = () => value;
  const follow = (changed: () => void) => {
    listeners.add(changed);
    return () => void listeners.delete(changed);
  };
  return {
    get,
    set: (part) => {
      value = { ...value, ...part };
      listeners.forEach((l) => l());
    },
    use: () => useSyncExternalStore(follow, get),
  };
}

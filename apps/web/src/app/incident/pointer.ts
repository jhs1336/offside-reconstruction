/** Where the pointer is on the pitch. Kept outside React's tree: only its readers redraw. */
import { useSyncExternalStore } from 'react';
import type { P2 } from '../pitch';

let point: P2 | null = null;
const readers = new Set<() => void>();
export function setPoint(p: P2 | null): void {
  if (p === point) return;
  point = p;
  readers.forEach((r) => r());
}
const subscribe = (r: () => void) => {
  readers.add(r);
  return () => void readers.delete(r);
};
export const usePoint = () => useSyncExternalStore(subscribe, () => point);

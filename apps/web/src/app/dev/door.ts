/**
 * The ways into the developer tools, which nothing in the app mentions:
 *
 * - `/dev` at the end of any of the app's addresses, or
 * - Ctrl + Alt + Shift + D, in a browser that has given the key before. In
 *   any other the keys do nothing. They also close the tools again.
 *
 * The backend decides who gets in (`backend/api/dev_access.py`).
 */
import { useSyncExternalStore } from 'react';

/** Kept in the browser once the key has been given. Only a hint for the keys above: it opens nothing. */
const BEEN_IN = 'offside.devtools';
/** The tools were open when the page was left, so they open again with it. */
const LEFT_OPEN = 'open';

export interface DoorState {
  /** `asked`: by the address. `again`: by a browser that has been in, which is never asked for the key. */
  readonly wanted: 'no' | 'asked' | 'again';
  /** Goes up when the app has to read everything again, as something under it was changed. */
  readonly round: number;
}
let state: DoorState = { wanted: 'no', round: 0 };
const watching = new Set<() => void>();
function set(to: Partial<DoorState>): void {
  state = { ...state, ...to };
  for (const changed of watching) changed();
}
const watch = (changed: () => void) => {
  watching.add(changed);
  return () => void watching.delete(changed);
};
export const useDoor = () => useSyncExternalStore(watch, () => state);

function kept(): string | null {
  try {
    return localStorage.getItem(BEEN_IN);
  } catch {
    return null;
  }
}
function keep(value: string | null): void {
  try {
    if (value === null) localStorage.removeItem(BEEN_IN);
    else localStorage.setItem(BEEN_IN, value);
  } catch {
    // Then the keys do not open them; the address still does.
  }
}

export const beenIn = () => keep(LEFT_OPEN);
/** `forget`: the keys no longer open them either. */
export function closeDoor(forget = false): void {
  if (forget) keep(null);
  else if (kept() !== null) keep('shut');
  set({ wanted: 'no' });
}
/** Have the app read everything again, as if the page were loaded anew. The tools stay as they are. */
export const reloadApp = () => set({ round: state.round + 1 });

/** An address without the `/dev` at its end, or null when it has none. */
export function withoutDev(hash: string): string | null {
  return /^#\/?(.*\/)?dev$/.test(hash) ? hash.replace(/\/?dev$/, '') || '#/' : null;
}

/** Take `/dev` off the address before the app reads it, and remember that it was there. */
function look(): void {
  const hash = withoutDev(location.hash);
  if (hash === null) return;
  history.replaceState(null, '', hash === '#' ? '#/' : hash);
  set({ wanted: 'asked' });
}

/** Watch for both. Called before the app is drawn, so that its own listeners come after. */
export function watchDoor(): () => void {
  const key = (event: KeyboardEvent) => {
    if (!(event.ctrlKey && event.altKey && event.shiftKey && event.code === 'KeyD') || kept() === null) return;
    event.preventDefault();
    event.stopImmediatePropagation();
    if (state.wanted === 'no') set({ wanted: 'again' });
    else closeDoor();
  };
  window.addEventListener('hashchange', look);
  window.addEventListener('keydown', key, true);
  if (kept() === LEFT_OPEN) set({ wanted: 'again' });
  look();
  return () => {
    window.removeEventListener('hashchange', look);
    window.removeEventListener('keydown', key, true);
  };
}

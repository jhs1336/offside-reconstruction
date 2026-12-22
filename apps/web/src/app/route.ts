/** Which screen is open, kept in the address so that reloading and the back button work. */
import { useSyncExternalStore } from 'react';

export const STEP_IDS = ['moment', 'pitch', 'players', 'teams', 'bodies', 'offside'] as const;
export type StepId = (typeof STEP_IDS)[number];

export type Route =
  | { readonly screen: 'library' }
  /** Choosing the moment in a video: `video` is its path, `at` the frame to open at. */
  | { readonly screen: 'new'; readonly video: string | null; readonly at: number | null }
  /** `step` null: wherever the incident has got to. */
  | { readonly screen: 'incident'; readonly id: string; readonly step: StepId | null };

export function parseRoute(hash: string): Route {
  const [path, query = ''] = hash.replace(/^#\/?/, '').split('?');
  const [screen, id, step] = path.split('/');
  if (screen === 'new') {
    const q = new URLSearchParams(query);
    const at = Number(q.get('at') ?? NaN);
    return { screen: 'new', video: q.get('video'), at: Number.isInteger(at) && at >= 0 ? at : null };
  }
  if (screen === 'incident' && id) {
    return { screen: 'incident', id: decodeURIComponent(id), step: STEP_IDS.find((s) => s === step) ?? null };
  }
  return { screen: 'library' };
}

export function routeHash(route: Route): string {
  switch (route.screen) {
    case 'library':
      return '#/';
    case 'new': {
      const q = new URLSearchParams();
      if (route.video !== null) q.set('video', route.video);
      if (route.at !== null) q.set('at', String(route.at));
      return `#/new${q.size > 0 ? `?${q}` : ''}`;
    }
    case 'incident':
      return `#/incident/${encodeURIComponent(route.id)}${route.step ? `/${route.step}` : ''}`;
  }
}

/** `replace`: do not add a step to the browser's history. */
export function go(route: Route, replace = false): void {
  const hash = routeHash(route);
  if (hash === location.hash) return;
  if (replace) {
    history.replaceState(null, '', hash);
    window.dispatchEvent(new HashChangeEvent('hashchange'));
  } else location.hash = hash;
}

const subscribe = (changed: () => void) => {
  window.addEventListener('hashchange', changed);
  return () => window.removeEventListener('hashchange', changed);
};
export const useHash = () => useSyncExternalStore(subscribe, () => location.hash);

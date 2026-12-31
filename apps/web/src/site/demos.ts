/**
 * Finished incidents that open without a backend: what one would answer was
 * written into files beforehand (deploy/website/demos.py), and lies beside
 * the interface. They can be looked at from every side, but not changed.
 */
import { parseRoute } from '../app/route';
import { sameQuestion } from './same-question';

export interface Demo {
  readonly id: string;
  /** Null: it goes by its time in the video. */
  readonly name: string | null;
  readonly file_name: string;
  readonly about: string;
  readonly time_s: number;
  /** Its frame, small, for the list. */
  readonly picture: string;
  /** What was asked, and the file with the answer (`same-question.ts`). */
  readonly answers: Readonly<Record<string, string>>;
}

let demos: readonly Demo[] = [];
/** The list of them; none where there are none. Before the page is drawn, as addresses are looked up in it. */
export async function loadDemos(): Promise<void> {
  const response = await fetch('/demos/index.json').catch(() => null);
  const type = response?.headers.get('content-type') ?? '';
  demos = response?.ok && type.includes('json') ? ((await response.json()) as readonly Demo[]) : [];
}
export const listDemos = (): readonly Demo[] => demos;
export const demoOf = (id: string): Demo | null => demos.find((d) => d.id === id) ?? null;
export const isDemo = (id: string): boolean => demoOf(id) !== null;

/** The one that is open: requests that name no incident are about it too. */
function openDemo(): Demo | null {
  const route = parseRoute(location.hash);
  return route.screen === 'incident' ? demoOf(route.id) : null;
}
const about = (url: string): Demo | null => demos.find((d) => url.includes(d.id)) ?? (url.startsWith('/api/') ? openDemo() : null);

/** Where the answer to this is, when it is a demo's; anything else stays as it is. */
export function demoUrl(path: string): string {
  if (demos.length === 0 || !path.startsWith('/api/')) return path;
  return about(path)?.answers[sameQuestion(path)] ?? path;
}

export const NO_CHANGES = 'This is a demo: it can be looked at, but not changed. Check a clip of your own to correct every step.';
const says = (value: unknown, status = 200) => Response.json(value, { status });
/** What was named, and how far the visitor went, while the page is open. */
const workspaces = new Map<string, Record<string, unknown>>();

/** The answer for a demo; null: this is not about one. */
export async function answerDemo(url: string, init?: RequestInit): Promise<Response | null> {
  if (url.startsWith('/demos/')) return fetch(url, init);
  const demo = url.startsWith('/api/') ? about(url) : null;
  if (demo === null) return null;
  const path = url.split('?')[0]!;
  const workspace = workspaces.get(demo.id);
  if ((init?.method ?? 'GET') === 'GET') {
    if (workspace !== undefined && path.endsWith('/workspace')) return says(workspace);
    const file = demoUrl(url);
    if (file !== url) return fetch(file, init);
    if (path === '/api/jobs') return says([]);
    // The interface takes that for something that was not made. Something it needs belongs in demos.py.
    console.debug('Not part of the demo:', url);
    return says({ detail: 'This is not part of the demo.' }, 404);
  }
  if (path === `/api/incidents/${demo.id}/workspace`) {
    const file = demo.answers[path];
    const before = workspace ?? (file === undefined ? null : ((await (await fetch(file)).json()) as Record<string, unknown> | null)) ?? { names: {} };
    const change = JSON.parse(String(init?.body ?? '{}')) as Record<string, unknown>;
    const after = { ...before, ...change, names: { ...(before.names as object), ...(change.names as object | undefined) } };
    workspaces.set(demo.id, after);
    return says(after);
  }
  if (path === '/api/projects') return says({ id: 'prj_demo' });
  if (path.endsWith('/open')) return says({ detail: 'The demo has only the frame the ball is played at.' }, 409);
  return says({ detail: NO_CHANGES }, 403);
}

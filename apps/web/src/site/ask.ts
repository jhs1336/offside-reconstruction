/** Requests of the website's own, past `send`: they are what brings a backend back, and must not wait for one. */
import { ApiError } from '../video/api';
import { WEBSITE } from './on';

/** The website's backend marks all of its answers (deploy/website/serve.py): others are the Worker's or Modal's, for want of one. */
export const isBackends = (response: Response): boolean => !WEBSITE || response.headers.has('x-offside-backend');

/** There is no backend, or not the one there was. */
export class NoBackend extends Error {
  /** It is gone for good, rather than not answering. */
  readonly gone: boolean;
  constructor(gone: boolean) {
    super('The server does not answer.');
    this.name = 'NoBackend';
    this.gone = gone;
  }
}

/** The backend's answer, whatever it says; throws when it gave none. */
export async function fromBackend(path: string, init?: RequestInit): Promise<Response> {
  const response = await fetch(path, init).catch((err: unknown) => {
    if (init?.signal?.aborted) throw err;
    throw new NoBackend(false);
  });
  if (!isBackends(response)) throw new NoBackend(response.status === 401);
  return response;
}

export async function ask(path: string, init?: RequestInit): Promise<Response> {
  const response = await fromBackend(path, init);
  if (response.ok) return response;
  const said = (await response.json().catch(() => null)) as { readonly detail?: unknown } | null;
  throw new ApiError(typeof said?.detail === 'string' ? said.detail : `${response.status}`, response.status);
}
export const askJson = async <T,>(path: string, init?: RequestInit): Promise<T> => (await (await ask(path, init)).json()) as T;
export const withJson = (method: string, body: unknown): RequestInit => ({ method, headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(body) });
export const pause = (ms: number) => new Promise<void>((resolve) => setTimeout(resolve, ms));

/**
 * Where the backend is. Usually where the page is from: the development server
 * passes `/api` on to it, and the desktop app serves both. For the website,
 * whose pages are on another host, `VITE_API_URL` gives its address when the
 * interface is built. Every request, picture and link to it goes through here,
 * but for the pictures of the labelling and developer tools, which are only ever
 * where the backend is.
 */
const BASE = (import.meta.env.VITE_API_URL ?? '').replace(/\/+$/, '');

/** What the website puts between the interface and the backend (`site/`): its demos have none, and others can be gone. */
export interface Between {
  /** Where something really is. */
  readonly url: (path: string) => string;
  /** `fetch` for a path; `url` is not asked first. */
  readonly send: (path: string, init?: RequestInit) => Promise<Response>;
  /** A picture did not come. */
  readonly failed: (url: string) => void;
}
let between: Between | null = null;
export function putBetween(it: Between | null): void {
  between = it;
}

/** The full address of a path on the backend; one that is an address already stays as it is. */
export const apiUrl = (path: string): string => (path.startsWith('/') ? `${BASE}${between?.url(path) ?? path}` : path);

/** `fetch`, for whatever is on the backend. */
export const apiFetch = (path: string, init?: RequestInit): Promise<Response> => (between !== null ? between.send(path, init) : fetch(apiUrl(path), init));

/** Say that a picture from the backend could not be loaded. */
export const pictureFailed = (url: string): void => between?.failed(url);

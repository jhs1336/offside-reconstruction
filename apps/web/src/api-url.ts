/**
 * Where the backend is. Usually where the page is from: the development server
 * passes `/api` on to it, and the desktop app serves both. For the website,
 * whose pages are on another host, `VITE_API_URL` gives its address when the
 * interface is built. Every request, picture and link to it goes through here,
 * but for the pictures of the labelling and developer tools, which are only ever
 * where the backend is.
 */
const BASE = (import.meta.env.VITE_API_URL ?? '').replace(/\/+$/, '');

/** The full address of a path on the backend; one that is an address already stays as it is. */
export const apiUrl = (path: string): string => (path.startsWith('/') ? `${BASE}${path}` : path);

/** Parts of an address that only keep the browser from showing an old picture. */
const NO_MATTER = new Set(['v', 't']);

/** A request's address, the same for every way of writing it: the demos' answers are filed under it (deploy/website/demos.py does the same). */
export function sameQuestion(path: string): string {
  const [address = '', query = ''] = path.split('?');
  const parts = [...new URLSearchParams(query)].filter(([name]) => !NO_MATTER.has(name)).sort(([a], [b]) => a.localeCompare(b));
  return parts.length > 0 ? `${address}?${parts.map(([name, value]) => `${name}=${value}`).join('&')}` : address;
}

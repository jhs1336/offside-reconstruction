/** A cookie only the Worker can read: it has the token of the visitor's session, which is for the Worker alone. */
const bytes = (text: string) => new TextEncoder().encode(text);
const toText = (data: Uint8Array) => btoa(String.fromCharCode(...data)).replaceAll('+', '-').replaceAll('/', '_').replaceAll('=', '');
const fromText = (text: string) => Uint8Array.from(atob(text.replaceAll('-', '+').replaceAll('_', '/')), (c) => c.charCodeAt(0));

const keyOf = async (secret: string) => crypto.subtle.importKey('raw', await crypto.subtle.digest('SHA-256', bytes(`seal ${secret}`)), 'AES-GCM', false, ['encrypt', 'decrypt']);

export async function seal(value: unknown, secret: string): Promise<string> {
  const iv = crypto.getRandomValues(new Uint8Array(12));
  const sealed = await crypto.subtle.encrypt({ name: 'AES-GCM', iv }, await keyOf(secret), bytes(JSON.stringify(value)));
  return `${toText(iv)}.${toText(new Uint8Array(sealed))}`;
}

/** What was sealed; null for anything else. */
export async function unseal<T>(text: string | null, secret: string): Promise<T | null> {
  const [iv, sealed] = (text ?? '').split('.');
  if (!iv || !sealed) return null;
  try {
    const plain = await crypto.subtle.decrypt({ name: 'AES-GCM', iv: fromText(iv) }, await keyOf(secret), fromText(sealed));
    return JSON.parse(new TextDecoder().decode(plain)) as T;
  } catch {
    return null;
  }
}

/** An address as it is counted: it cannot be read back from this. IPv6 is given out by the /64. */
export async function addressOf(ip: string, secret: string): Promise<string> {
  const known = ip.includes(':') ? firstHalf(ip) : ip;
  const key = await crypto.subtle.importKey('raw', bytes(`address ${secret}`), { name: 'HMAC', hash: 'SHA-256' }, false, ['sign']);
  return toText(new Uint8Array(await crypto.subtle.sign('HMAC', key, bytes(known)))).slice(0, 22);
}
function firstHalf(ip: string): string {
  const [head = '', tail] = ip.split('::');
  const [before, after] = [head.split(':').filter(Boolean), (tail ?? '').split(':').filter(Boolean)];
  const zeros = tail === undefined ? [] : Array<string>(Math.max(0, 8 - before.length - after.length)).fill('0');
  return [...before, ...zeros, ...after].slice(0, 4).map((part) => parseInt(part, 16).toString(16)).join(':');
}

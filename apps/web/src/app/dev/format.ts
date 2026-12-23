/** Numbers as the developer tools write them: a dash where there is none. */
const UNITS = ['B', 'kB', 'MB', 'GB', 'TB'];
export function bytes(n: number): string {
  let i = 0;
  while (n >= 1000 && i < UNITS.length - 1) {
    n /= 1000;
    i += 1;
  }
  return `${i === 0 || n >= 100 ? Math.round(n) : n.toFixed(1)} ${UNITS[i]}`;
}

export const when = (iso: string) => new Date(iso).toLocaleString();

type Maybe = number | null | undefined;
export const num = (v: Maybe, digits = 2, unit = '') => (v === null || v === undefined || !Number.isFinite(v) ? '–' : `${v.toFixed(digits)}${unit}`);
export const px = (v: Maybe, digits = 1) => num(v, digits, ' px');
export const m = (v: Maybe, digits = 2) => num(v, digits, ' m');
export const pct = (v: Maybe, digits = 0) => (v === null || v === undefined ? '–' : `${(v * 100).toFixed(digits)}%`);
export const cm = (v: Maybe, digits = 1) => (v === null || v === undefined ? '–' : `${(v * 100).toFixed(digits)} cm`);
/** How far off a figure could be, written after it: nothing where that is not known. */
export const within = (v: Maybe, digits = 2, unit = '') => (v === null || v === undefined ? '' : ` ±${v.toFixed(digits)}${unit}`);
/** One figure becoming another: 3.1 → 1.2 px. */
export const change = (a: Maybe, b: Maybe, digits = 2, unit = '') => `${num(a, digits)} → ${num(b, digits, unit)}`;
export const words = (name: string) => name.replaceAll('_', ' ');
export const at = (p: readonly number[] | null | undefined, digits = 1) => (p ? p.map((v) => v.toFixed(digits)).join(', ') : '–');
export function median(values: readonly Maybe[]): number | null {
  const s = values.filter((v): v is number => typeof v === 'number').sort((a, b) => a - b);
  const i = Math.floor(s.length / 2);
  return s.length === 0 ? null : s.length % 2 ? s[i] : (s[i - 1] + s[i]) / 2;
}

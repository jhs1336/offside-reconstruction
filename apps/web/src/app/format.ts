/** Times, distances and margins as the app writes them. */
import type { Classification } from '../offside/offside-api';

/** 0:30.28, or 1:02:03.40. */
export function clock(seconds: number, digits = 2): string {
  const scale = 10 ** digits;
  const total = Math.round(Math.max(0, seconds) * scale) / scale;
  const h = Math.floor(total / 3600);
  const m = Math.floor(total / 60) % 60;
  const s = (total % 60).toFixed(digits).padStart(digits > 0 ? 3 + digits : 2, '0');
  return h > 0 ? `${h}:${String(m).padStart(2, '0')}:${s}` : `${m}:${s}`;
}

/** 112 cm, 5.8 m: centimetres while they mean something. */
export function distance(m: number): string {
  const cm = Math.round(Math.abs(m) * 100);
  return cm >= 300 ? `${(cm / 100).toFixed(1)} m` : `${cm} cm`;
}
export function signed(m: number): string {
  if (Math.round(m * 100) === 0) return '0 cm';
  return `${m > 0 ? '+' : '−'}${distance(m)}`;
}
/** An uncertainty is never rounded down. */
export const plusMinus = (m: number) => (m >= 3 ? `±${(Math.ceil(m * 10 - 1e-6) / 10).toFixed(1)} m` : `±${Math.ceil(m * 100 - 1e-6)} cm`);
export function sideOf(m: number): string {
  if (Math.round(m * 100) === 0) return 'level with the line';
  return m > 0 ? 'beyond the line' : 'behind the line';
}

export const VERDICT: Readonly<Record<Classification, string>> = {
  offside_position: 'Offside position',
  onside_position: 'Onside position',
  indeterminate: 'Too close to tell',
};
export const DISCLAIMER = 'An estimate from one camera, not a referee’s decision.';

/** "leicester_60s.mkv" -> "leicester_60s". */
export const videoName = (file: string) => file.replace(/\.[a-z0-9]{2,4}$/i, '');
export const plural = (n: number, one: string, many = `${one}s`) => `${n} ${n === 1 ? one : many}`;
/** 45 seconds, 3 minutes. */
export function duration(seconds: number): string {
  if (seconds < 55) return plural(Math.max(5, Math.round(seconds / 5) * 5), 'second');
  if (seconds < 5400) return plural(Math.max(1, Math.round(seconds / 60)), 'minute');
  return `${(seconds / 3600).toFixed(1)} hours`;
}
export const sentence = (text: string) => text.charAt(0).toUpperCase() + text.slice(1);
export const messageOf = (err: unknown) => (err instanceof Error ? err.message : String(err));

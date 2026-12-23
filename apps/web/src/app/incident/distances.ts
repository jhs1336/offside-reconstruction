/**
 * The distances to the offside line that are drawn, on the footage and in
 * the 3D: that of the attacker looked at, and quietly those of the others it
 * could be about, for the one nearest the line need not be the one who
 * played a part. Numbers that would lie over each other or over a player's
 * are left out until there is room, or until the player is pointed at.
 */
import type { AttackerMargin } from '../../offside/offside-api';
import type { Paint } from '../people';

/** Whoever is further behind the line than this (m) is clearly onside: their distance is only in the list. */
export const NEAR = 6;

/** The other attackers whose distance is worth drawing: the one pointed at first, then the nearest to the line. */
export function othersOf(attackers: readonly AttackerMargin[], main: AttackerMargin | null, hover: string | null): readonly AttackerMargin[] {
  const rank = (a: AttackerMargin) => (a.key === hover ? -1 : Math.abs(a.margin_m));
  return attackers.filter((a) => a.key !== main?.key && (a.margin_m > -NEAR || a.key === hover)).sort((a, b) => rank(a) - rank(b));
}

export interface Label {
  readonly key: string;
  readonly text: string;
  /** Of the attacker looked at: always written. */
  readonly main: boolean;
  /** Of whoever is pointed at: written even where there is no room. */
  readonly pointed: boolean;
  /** The middle of the distance, on screen. */
  readonly x: number;
  readonly y: number;
}
export interface Box {
  readonly x: number;
  readonly y: number;
  readonly width: number;
  readonly height: number;
}
/** On screen, as `.distance` in app.css draws it. */
const sizeOf = ({ text, main }: Label) => (main ? { width: 14 + 7.6 * text.length, height: 21 } : { width: 10 + 6.6 * text.length, height: 17 });
/** The number over a player whose tag points at this spot. */
export const tagBox = (x: number, bottom: number): Box => ({ x: x - 10, y: bottom - 17, width: 20, height: 17 });
const GAP = 2;
const apart = (a: Box, b: Box) => a.x + a.width + GAP <= b.x || b.x + b.width + GAP <= a.x || a.y + a.height + GAP <= b.y || b.y + b.height + GAP <= a.y;

/** Where each is written, in the order given: under its line, else over it, else lower. Missing: there is no room. */
export function laidOut(labels: readonly Label[], taken: readonly Box[]): ReadonlyMap<string, Box> {
  const written = new Map<string, Box>();
  for (const l of labels) {
    const size = sizeOf(l);
    const at = (y: number): Box => ({ x: l.x - size.width / 2, y, ...size });
    const under = at(l.y + (l.main ? 10 : 6));
    const place = l.main ? under : [under, at(l.y - 6 - size.height), at(l.y + 8 + size.height)].find((b) => [...taken, ...written.values()].every((o) => apart(b, o)));
    if (place || l.pointed) written.set(l.key, place ?? under);
  }
  return written;
}

export const INK = '#17130a';
/** The other attackers' are the line's colour on dark, instead of the other way round. */
export const paintOfDistance = (main: boolean, line: string): Paint => (main ? { fill: line, ink: INK } : { fill: 'rgb(19 20 22 / 78%)', ink: line });

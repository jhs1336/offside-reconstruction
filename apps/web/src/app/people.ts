/**
 * What the app calls everyone, and their colours. A person keeps one number
 * through every step: it comes from their key, which the frame, the lists
 * and the 3D share, so finding or adding someone else never changes it.
 */
import type { OffsideSelection, ScenePerson } from '../selection/selection-api';
import type { TeamId, TeamKit } from '../teams/teams-api';

const MANUAL_FROM = 51;

export function numberOf(key: string): number {
  const n = Number(key.match(/(\d+)$/)?.[1] ?? 0);
  return key.startsWith('man_') ? MANUAL_FROM + n : n + 1;
}
type Named = Pick<ScenePerson, 'key' | 'class_name'>;
export function badgeOf(p: Named): string {
  if (p.class_name === 'goalkeeper') return 'GK';
  if (p.class_name === 'referee') return 'REF';
  return String(numberOf(p.key));
}
export function plainName(p: Named): string {
  if (p.class_name === 'goalkeeper') return 'Goalkeeper';
  if (p.class_name === 'referee') return 'Referee';
  return `Player ${numberOf(p.key)}`;
}
const RANK: Readonly<Record<string, number>> = { goalkeeper: 1, referee: 2 };
export const byNumber = (a: Named, b: Named) =>
  (RANK[a.class_name] ?? 0) - (RANK[b.class_name] ?? 0) || numberOf(a.key) - numberOf(b.key);

export interface Paint {
  readonly fill: string;
  readonly ink: string;
}
export interface TeamLook extends Paint {
  readonly name: string;
}
/** Before the teams are known nobody has a colour. */
export const PLAIN: Paint = { fill: '#e4e6e9', ink: '#17181a' };
const KEEPER: Paint = { fill: '#a7abb3', ink: '#17181a' };
const REFEREE: Paint = { fill: '#3c4046', ink: '#ffffff' };
const FALLBACK: readonly [Paint, Paint] = [
  { fill: '#4a6ff0', ink: '#ffffff' },
  { fill: '#dcab52', ink: '#261b00' },
];

function hsl(hex: string): [number, number, number] {
  const n = Number.parseInt(hex.slice(1), 16);
  const [r, g, b] = [(n >> 16) & 255, (n >> 8) & 255, n & 255].map((v) => v / 255);
  const [max, min] = [Math.max(r, g, b), Math.min(r, g, b)];
  const l = (max + min) / 2;
  const d = max - min;
  if (d === 0) return [0, 0, l];
  const h = max === r ? ((g - b) / d + 6) % 6 : max === g ? (b - r) / d + 2 : (r - g) / d + 4;
  return [h * 60, d / (1 - Math.abs(2 * l - 1)), l];
}
/** As `#rrggbb`: the 3D does not read the newer ways of writing a colour. */
function hex(h: number, s: number, l: number): string {
  const part = (n: number) => {
    const k = (n + h / 30) % 12;
    const v = l - s * Math.min(l, 1 - l) * Math.max(-1, Math.min(k - 3, 9 - k, 1));
    return Math.round(255 * v).toString(16).padStart(2, '0');
  };
  return `#${part(0)}${part(8)}${part(4)}`;
}
const HUES: readonly (readonly [number, string])[] = [
  [15, 'Red'], [42, 'Orange'], [72, 'Yellow'], [165, 'Green'], [200, 'Light blue'], [255, 'Blue'], [290, 'Purple'], [335, 'Pink'], [361, 'Red'],
];
/**
 * A kit's colour as it is on the shirt is dark and dull in a frame: its hue
 * is kept and the rest made bright enough to tell apart on grass.
 */
export function lookOf(colour: string | null): TeamLook | null {
  if (colour === null) return null;
  const [h, s, l] = hsl(colour);
  if (l > 0.68 && s < 0.45) return { name: 'White', fill: '#f1f2f4', ink: '#17181a' };
  if (s < 0.06) return l < 0.2 ? { name: 'Black', fill: '#34373d', ink: '#ffffff' } : { name: 'Grey', fill: '#c3bfae', ink: '#1d1b14' };
  const name = HUES.find(([to]) => h < to)![1];
  const light = name === 'Yellow' || name === 'Orange' ? 0.6 : name === 'Green' ? 0.42 : 0.6;
  const vivid = name === 'Yellow' || name === 'Orange' ? 0.66 : 0.8;
  return {
    name,
    fill: hex(name === 'Yellow' ? Math.min(h, 46) : h, vivid, light),
    ink: ['Yellow', 'Orange', 'Light blue'].includes(name) ? '#1f1700' : '#ffffff',
  };
}

export interface Teams {
  readonly looks: readonly [TeamLook, TeamLook];
  /** The team's name (the user's, else its colour). */
  readonly nameOf: (team: TeamId) => string;
}
export function teamsOf(kits: readonly TeamKit[], names: Readonly<Record<string, string>> = {}): Teams {
  const [a, b] = ([0, 1] as const).map((t) => lookOf(kits.find((k) => k.team === t)?.colour ?? null));
  // Two kits that would look alike, or were not both seen, get colours that do not.
  const looks: readonly [TeamLook, TeamLook] =
    a === null || b === null || a.name === b.name
      ? [{ name: 'Team A', ...FALLBACK[0] }, { name: 'Team B', ...FALLBACK[1] }]
      : [a, b];
  return { looks, nameOf: (team) => names[`team${team}`]?.trim() || looks[team].name };
}
export function paintOf(p: Pick<ScenePerson, 'class_name' | 'team'>, teams: Teams | null): Paint {
  if (teams === null) return PLAIN;
  if (p.team !== null) return teams.looks[p.team];
  return p.class_name === 'referee' ? REFEREE : KEEPER;
}

/** Everyone by the side they play for in this attack. */
export interface Sides {
  readonly attacking: readonly ScenePerson[];
  readonly defending: readonly ScenePerson[];
  readonly others: readonly ScenePerson[];
}
/** `opponents`: whom the calculation counts as defending (a goalkeeper's kit is no team's). */
export function sidesOf(selection: OffsideSelection, opponents: ReadonlySet<string>): Sides {
  const { team, direction } = selection.attack;
  const { length } = selection.dimensions;
  const people = [...selection.people].sort(byNumber);
  const out = { attacking: [] as ScenePerson[], defending: [] as ScenePerson[], others: [] as ScenePerson[] };
  for (const p of people) {
    if (p.class_name === 'referee') out.others.push(p);
    else if (opponents.has(p.key)) out.defending.push(p);
    else if (p.team !== null && team !== null) out[p.team === team ? 'attacking' : 'defending'].push(p);
    else if (p.class_name === 'goalkeeper' && direction !== null) {
      // Before the calculation has run: the keeper by the goal attacked is defending it.
      out[(p.pitch_m[0] < length / 2) === (direction === 'left') ? 'defending' : 'attacking'].push(p);
    } else out.others.push(p);
  }
  return out;
}

/**
 * The offside estimate as 3D scene content, kept pure so it can be tested
 * without WebGL: what the plane is called, the distances drawn from people
 * to it, and what is said of it when it is selected. Every number is the
 * backend's.
 */
import type { Vector3 } from '../selection/selection-api';
import { CLASSIFICATION_COLOUR, plusMinusCm, shownAttacker, signedCm } from '../offside/margins';
import type { OffsideInputs, OffsideLine, OffsideResult, OffsideStatus } from '../offside/offside-api';

/** What is selected when the plane is. */
export const PLANE_KEY = 'offside_line';
export const PLANE_COLOUR = '#ffeb3b';
/** A plane slid away from the boundary: only something to look along. */
export const MOVED_PLANE_COLOUR = '#cbd5e1';
const OPPONENT_COLOUR = '#c4b5fd';

/** A person's distance to the plane, along the pitch. */
export interface PlaneDistance {
  readonly key: string;
  /** The body point measured, and the plane at the same height and distance across. */
  readonly from: Vector3;
  readonly to: Vector3;
  readonly text: string;
  readonly colour: string;
  readonly shown: boolean;
}

/**
 * Everyone measured, with their distance to the boundary: from the deciding
 * point of their body straight along the pitch. Shown: the attackers chosen
 * (else the most forward), and whoever is selected; with `everyone`, every
 * attacker.
 */
export function planeDistances(
  inputs: OffsideInputs | null,
  result: OffsideResult | null,
  selectedKey: string | null,
  everyone: boolean,
): PlaneDistance[] {
  const line = result?.line ?? null;
  if (inputs === null || result === null || line === null) return [];
  const lead = shownAttacker(result, selectedKey)?.key;
  const to = (p: Vector3): Vector3 => [line.world_x_m, p[1], p[2]];
  const attackers = result.attackers.map((a) => ({
    key: a.key,
    from: a.leading.point.world_m,
    to: to(a.leading.point.world_m),
    text: `${signedCm(a.margin_m)} ${plusMinusCm(a.uncertainty.range_m)}`,
    colour: CLASSIFICATION_COLOUR[a.classification],
    shown: everyone || a.selected || a.key === lead,
  }));
  const measured = new Set(attackers.map((a) => a.key));
  const opponents = inputs.opponents
    // The one the plane goes through has no distance to it.
    .filter((o) => o.key !== line.key && !measured.has(o.key))
    .map((o) => ({
      key: o.key,
      from: o.goal_side.world_m,
      to: to(o.goal_side.world_m),
      text: signedCm(o.attack_x_m - line.attack_x_m),
      colour: OPPONENT_COLOUR,
      shown: o.key === selectedKey,
    }));
  return [...attackers, ...opponents];
}

/** Who or what the boundary is at, in a few words. */
export function boundaryAt(line: OffsideLine, inputs: OffsideInputs | null): string {
  if (line.set_by === 'user') return 'placed by you';
  if (line.set_by === 'ball') return 'the ball';
  const point = inputs?.opponents.find((o) => o.key === line.key)?.goal_side;
  return point !== undefined && point.part !== 'ground position' ? `${line.key}, ${point.part}` : `${line.key}`;
}

/** The plane's label: what it is, and what sets it. */
export function planeLabel(line: OffsideLine, inputs: OffsideInputs | null): string {
  return `Offside boundary${line.complete ? '' : ' (at least)'} · ${boundaryAt(line, inputs)}`;
}

/** Half the width (m) of the band around the plane: the uncertainty of the attacker shown. */
export function bandOf(result: OffsideResult | null, selectedKey: string | null): { readonly key: string; readonly range: number } | null {
  if (result === null || result.line === null) return null;
  const a = shownAttacker(result, selectedKey);
  return a === null ? null : { key: a.key, range: a.uncertainty.range_m };
}

/** Where the system's own boundary is, when the user's corrections moved it (world x). */
export function systemBoundary(status: OffsideStatus | null): number | null {
  const own = status?.automatic?.result?.line ?? null;
  const used = status?.result?.line ?? null;
  if (own === null || (used !== null && Math.abs(own.world_x_m - used.world_x_m) < 0.005)) return null;
  return own.world_x_m;
}

/** What the inspector lists for the plane: label, value. */
export function boundaryFacts(status: OffsideStatus): [string, string][] {
  const line = status.result?.line ?? null;
  if (line === null) return [];
  const from = (x: number | null) =>
    x === null ? 'not known' : `${(line.attack_x_m + line.goal_distance_m - x).toFixed(2)} m from the goal line`;
  const own = status.automatic?.result?.line ?? null;
  return [
    ['Set by', boundaryAt(line, status.inputs)],
    ['Where', `x ${line.world_x_m.toFixed(2)} m, ${line.goal_distance_m.toFixed(2)} m from the goal line`],
    ['Second-last opponent', from(line.second_last_attack_x_m)],
    ['Ball', from(line.ball_attack_x_m)],
    ...(own !== null ? ([['System’s own', `x ${own.world_x_m.toFixed(2)} m, ${boundaryAt(own, status.automatic!.inputs)}`]] as [string, string][]) : []),
  ];
}

/** The process: six steps in order, how far an incident has got, and what a change puts out of date. */
import { STEP_IDS, type StepId } from '../route';

export interface Step {
  readonly id: StepId;
  readonly name: string;
  readonly question: string;
}
export const STEPS: readonly Step[] = [
  { id: 'moment', name: 'Moment', question: 'When was the ball played?' },
  { id: 'pitch', name: 'Pitch', question: 'Do the drawn lines sit on the painted ones?' },
  { id: 'players', name: 'Players', question: 'Is everyone found, and the ball?' },
  { id: 'teams', name: 'Teams', question: 'Is everyone on the right team?' },
  { id: 'bodies', name: 'Bodies', question: 'Do the bodies match the players?' },
  { id: 'offside', name: 'Offside', question: 'Was anyone in an offside position?' },
];
export const stepIndex = (id: StepId) => STEP_IDS.indexOf(id);

/** What an incident has saved, as far as the steps go. */
export interface Progress {
  readonly calibrated: boolean;
  readonly detected: boolean;
  /** The attacking team and its direction are known. */
  readonly attack: boolean;
  readonly bodies: boolean;
  /** The user chose to go on without bodies. */
  readonly skippedBodies: boolean;
}

/** The furthest step its results allow. */
export function furthest(p: Progress): number {
  if (!p.calibrated) return 1;
  if (!p.detected) return 2;
  if (!p.attack) return 3;
  return p.bodies || p.skippedBodies ? 5 : 4;
}
/**
 * The furthest step open: what the user confirmed, as far as the results
 * allow. Results made before this app (or elsewhere) count: a calibrated
 * incident has its pitch, and one with bodies has everything before them.
 */
export function openUpTo(p: Progress, confirmed: number): number {
  const made = p.bodies ? 5 : p.calibrated ? 2 : 1;
  return Math.min(furthest(p), Math.max(made, confirmed));
}

export type StepState = 'done' | 'open' | 'locked' | 'stale';
/** `staleFrom`: the first step whose result is out of date (null: none). */
export function stateOf(i: number, open: number, staleFrom: number | null): StepState {
  if (i > open) return 'locked';
  if (staleFrom !== null && i >= staleFrom) return 'stale';
  return i < open ? 'done' : 'open';
}

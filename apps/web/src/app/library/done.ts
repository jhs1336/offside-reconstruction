import type { SceneListEntry } from '../../world/scene-api';

/** How many of the six steps have a saved result. From its files: the moment always, then the pitch, everyone in it, and the bodies (the answer follows from those). */
export function doneOf(s: SceneListEntry | null): number {
  if (s === null || !s.calibration) return 1;
  if (!s.detections) return 2;
  return s.bodies.length > 0 ? 6 : 3;
}
export const STATE: Readonly<Record<number, string>> = { 1: 'Next: the pitch', 2: 'Next: the players', 3: 'Next: teams and bodies', 6: 'Has an answer' };

/**
 * Words, colours and marks for the reprojection check (the world scene drawn
 * back into the frame). Status colours are the fixed status palette (good,
 * warning, critical) and always come with a mark and a label: never colour
 * alone.
 */
import type {
  PersonReprojection,
  PointReprojection,
  PointStatus,
  ReprojectionVerdict,
  SceneReprojection,
} from './world-api';

export const GOOD = '#0aac23';
export const WARNING = '#fbb315';
export const CRITICAL = '#dc3c3d';
export const NEUTRAL = '#94a3b8';

export const VERDICT_COLOUR: Record<ReprojectionVerdict, string> = {
  consistent: GOOD,
  check: WARNING,
  inconsistent: CRITICAL,
  unchecked: NEUTRAL,
};
export const VERDICT_MARK: Record<ReprojectionVerdict, string> = {
  consistent: '✓',
  check: '◐',
  inconsistent: '✕',
  unchecked: '–',
};
export const VERDICT_LABEL: Record<ReprojectionVerdict, string> = {
  consistent: 'Consistent',
  check: 'Check',
  inconsistent: 'Inconsistent',
  unchecked: 'Unchecked',
};
export const VERDICTS: readonly ReprojectionVerdict[] = ['inconsistent', 'check', 'consistent', 'unchecked'];

/** The points that are drawn with an error line: compared, or seen too weakly to count. */
const DRAWN: ReadonlySet<PointStatus> = new Set(['agrees', 'off', 'far', 'weak']);
export const COUNTED: ReadonlySet<PointStatus> = new Set(['agrees', 'off', 'far']);

export const STATUS_COLOUR: Record<PointStatus, string> = {
  agrees: GOOD,
  off: WARNING,
  far: CRITICAL,
  weak: NEUTRAL,
  unobserved: NEUTRAL,
  outside: NEUTRAL,
  behind: NEUTRAL,
};
/** A mark beside every status colour: never colour alone. */
export const STATUS_MARK: Partial<Record<PointStatus, string>> = { agrees: '✓', off: '◐', far: '✕' };
export const STATUS_LABEL: Record<PointStatus, string> = {
  agrees: 'agrees',
  off: 'off',
  far: 'far off',
  weak: 'landmark too weak to compare',
  unobserved: 'not seen in the frame',
  outside: 'outside the frame',
  behind: 'behind the camera',
};

/** Line style by status, so it reads without colour: agrees thin, off dashed, far thick, weak dotted. */
export function lineStyle(status: PointStatus, unit: number): { width: number; dash: string | undefined } {
  switch (status) {
    case 'agrees':
      return { width: 0.8 * unit, dash: undefined };
    case 'off':
      return { width: 1.2 * unit, dash: `${3 * unit} ${2 * unit}` };
    case 'far':
      return { width: 1.8 * unit, dash: undefined };
    default:
      return { width: 0.7 * unit, dash: `${1 * unit} ${2 * unit}` };
  }
}

export function isDrawn(p: PointReprojection): boolean {
  return p.predicted_px !== null && (DRAWN.has(p.status) || p.observed_px === null);
}

export function partName(name: string): string {
  return name === 'ground_point' ? 'ground point' : name.replace(/_/g, ' ');
}

export const GROUP_LABEL: Record<string, string> = {
  head: 'Head',
  neck: 'Neck',
  shoulders: 'Shoulders',
  elbows: 'Elbows',
  wrists: 'Wrists',
  hips: 'Hips',
  knees: 'Knees',
  ankles: 'Ankles',
  feet: 'Feet',
  ground: 'Ground point',
};

export const pct = (v: number | null | undefined, digits = 0) =>
  v === null || v === undefined ? '—' : `${(v * 100).toFixed(digits)}%`;
export const px = (v: number | null | undefined, digits = 1) =>
  v === null || v === undefined ? '—' : `${v.toFixed(digits)} px`;

/** "13 consistent, 1 check" (only the verdicts that occur, the worst first). */
export function verdictCounts(r: SceneReprojection): string {
  const parts = VERDICTS.filter((v) => (r.verdicts[v] ?? 0) > 0).map((v) => `${r.verdicts[v]} ${v}`);
  return parts.length ? parts.join(', ') : 'nobody to check';
}

/** The people that need a look, the worst first. */
export function flagged(r: SceneReprojection): PersonReprojection[] {
  const rank: Record<ReprojectionVerdict, number> = { inconsistent: 0, check: 1, unchecked: 2, consistent: 3 };
  return r.people
    .filter((p) => p.verdict === 'inconsistent' || p.verdict === 'check')
    .sort((a, b) => rank[a.verdict] - rank[b.verdict] || (b.median_fraction ?? 0) - (a.median_fraction ?? 0));
}

/** A shift in words: "8 px right, 2 px down". */
export function shiftWords([du, dv]: readonly [number, number]): string {
  const parts: string[] = [];
  if (Math.abs(du) >= 0.5) parts.push(`${Math.abs(du).toFixed(0)} px ${du > 0 ? 'right' : 'left'}`);
  if (Math.abs(dv) >= 0.5) parts.push(`${Math.abs(dv).toFixed(0)} px ${dv > 0 ? 'down' : 'up'}`);
  return parts.length ? parts.join(', ') : 'none';
}

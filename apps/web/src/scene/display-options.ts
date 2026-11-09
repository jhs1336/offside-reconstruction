import type { TeamId } from './mock-scene';

/**
 * Viewer display options and the pure helpers behind the display panel.
 * Cosmetic only: none of these change scene data or analysis results.
 */

export interface DisplayOptions {
  readonly showBall: boolean;
  /** Pitch line markings and spots. The grass is always shown. */
  readonly showMarkings: boolean;
  /** Goal frames and nets. */
  readonly showGoals: boolean;
  readonly showOffsidePlane: boolean;
  /** Ground-level line along the offside plane. */
  readonly showOffsideMarker: boolean;
  readonly showPlayerIds: boolean;
  /** World XYZ coordinates (metres) of each player's ground point and the ball. */
  readonly showCoordinates: boolean;
}

export const DEFAULT_DISPLAY_OPTIONS: DisplayOptions = {
  showBall: true,
  showMarkings: true,
  showGoals: true,
  showOffsidePlane: true,
  showOffsideMarker: true,
  showPlayerIds: false,
  showCoordinates: false,
};

export type TeamColors = Readonly<Record<TeamId, string>>;

export const DEFAULT_TEAM_COLORS: TeamColors = {
  home: '#1e88e5',
  away: '#e53935',
};

export function swapTeamColors(colors: TeamColors): TeamColors {
  return { home: colors.away, away: colors.home };
}

/** Visibility of a group of players: every one shown, none shown, or a mix. */
export type GroupVisibility = 'all' | 'none' | 'some';

export function groupVisibility(
  ids: readonly string[],
  hidden: ReadonlySet<string>,
): GroupVisibility {
  if (ids.length === 0) return 'none';
  const hiddenCount = ids.filter((id) => hidden.has(id)).length;
  if (hiddenCount === 0) return 'all';
  if (hiddenCount === ids.length) return 'none';
  return 'some';
}

/** Show or hide every player in `ids`, leaving other players unchanged. */
export function setGroupVisible(
  ids: readonly string[],
  hidden: ReadonlySet<string>,
  visible: boolean,
): ReadonlySet<string> {
  const next = new Set(hidden);
  for (const id of ids) {
    if (visible) next.delete(id);
    else next.add(id);
  }
  return next;
}

export function togglePlayer(
  id: string,
  hidden: ReadonlySet<string>,
): ReadonlySet<string> {
  const next = new Set(hidden);
  if (next.has(id)) next.delete(id);
  else next.add(id);
  return next;
}

/** Round to centimetres, and print -0 as 0. */
function formatMetres(value: number): string {
  const rounded = Math.round(value * 100) / 100;
  return (rounded === 0 ? 0 : rounded).toFixed(2);
}

/** e.g. "x 18.00 · y 0.00 · z 14.00 m" */
export function formatCoordinates([x, y, z]: readonly [number, number, number]): string {
  return `x ${formatMetres(x)} · y ${formatMetres(y)} · z ${formatMetres(z)} m`;
}

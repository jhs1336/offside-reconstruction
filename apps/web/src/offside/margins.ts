import type { AttackerMargin, Classification, ErrorSource, OffsideResult } from './offside-api';

export const CLASSIFICATION_LABEL: Record<Classification, string> = {
  offside_position: 'Offside position',
  onside_position: 'Onside position',
  indeterminate: 'Indeterminate',
};

/** The same colours in the panel and the 3D scene. */
export const CLASSIFICATION_COLOUR: Record<Classification, string> = {
  offside_position: '#ff8a80',
  onside_position: '#80cbc4',
  indeterminate: '#ffb74d',
};

export const SOURCE_LABEL: Record<ErrorSource, string> = {
  pitch_calibration: 'Pitch calibration',
  camera_model: 'Camera model',
  player_localization: 'Where the players stand',
  pose_estimation: 'Body reconstruction',
  ball_localization: 'Where the ball is',
  contact_time: 'Moment of the pass',
};

/** From here on (m) a distance is written in metres. */
const METRES_FROM = 10;

/** A signed margin: `+12 cm`, `−4 cm`, `0 cm`; far ones in metres. */
export function signedCm(m: number): string {
  const far = Math.abs(m) >= METRES_FROM;
  const text = far ? Math.abs(m).toFixed(1) : String(Math.round(Math.abs(m) * 100));
  const sign = Number(text) === 0 ? '' : m > 0 ? '+' : '−';
  return `${sign}${text} ${far ? 'm' : 'cm'}`;
}

/** An uncertainty, never rounded down: `±15 cm`. */
export const plusMinusCm = (m: number) => `±${Math.ceil(m * 100 - 1e-6)} cm`;

/** A chance in whole percent, never as certain as 0% or 100%. */
export function chanceText(p: number): string {
  if (p > 0.99) return 'over 99%';
  if (p < 0.01) return 'under 1%';
  return `${Math.round(p * 100)}%`;
}

/** Whose margin is shown in full: the selected person's, else the most
 * forward chosen attacker's, else the most forward one's. */
export function shownAttacker(result: OffsideResult, selectedKey: string | null): AttackerMargin | null {
  return (
    result.attackers.find((a) => a.key === selectedKey) ??
    result.attackers.find((a) => a.selected) ??
    result.attackers[0] ??
    null
  );
}

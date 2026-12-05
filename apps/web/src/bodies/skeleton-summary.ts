import type { FrameSkeletons } from './bodies-api';

export const fixed = (v: number | null | undefined, digits = 2, unit = '') =>
  v === null || v === undefined ? '—' : `${v.toFixed(digits)}${unit}`;

export function median(values: readonly number[]): number | null {
  if (values.length === 0) return null;
  const s = [...values].sort((a, b) => a - b);
  const m = Math.floor(s.length / 2);
  return s.length % 2 ? s[m] : (s[m - 1] + s[m]) / 2;
}

/** One line on approach B's whole fit. */
export function skeletonSummary(result: FrameSkeletons): string {
  const ps = result.people;
  const px = median(ps.flatMap((p) => (p.reprojection.median_px === null ? [] : [p.reprojection.median_px])));
  const depth = median(ps.flatMap((p) => (p.placement.depth_sigma_m === null ? [] : [p.placement.depth_sigma_m])));
  const ambiguous = ps.filter((p) => p.alternatives.length > 0).length;
  const swapped = ps.filter((p) => p.label_swap !== null).length;
  const window = result.window.used
    ? `over up to ${result.window.window} frames each side (neighbours’ 2D: ${result.window.landmark_model ?? '—'})`
    : `on the incident frame alone${result.window.reason ? ` (${result.window.reason})` : ''}`;
  return (
    `${ps.length} skeleton${ps.length === 1 ? '' : 's'} fitted ${window} in ${result.elapsed_s.toFixed(1)} s` +
    `${result.landmark_model ? ` from ${result.landmark_model}` : ''}. Median ${fixed(px, 1, ' px')} off the 2D landmarks; ` +
    `body placed within ${fixed(depth, 2, ' m')} along the camera ray (one sigma, median); ` +
    `${ambiguous} with another plausible solution${swapped ? `; ${swapped} fitted with 2D left/right labels swapped` : ''}. ` +
    (result.settings.proportions_model
      ? `Bone proportions measured for ${result.settings.proportions_model}.`
      : 'Bone proportions from the template.')
  );
}

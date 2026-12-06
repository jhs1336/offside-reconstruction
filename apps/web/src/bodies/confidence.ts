/**
 * The body parts' confidence, as the viewer shows it: three levels, each a
 * colour, a word and a hint, the same on the 3D bodies, on the frame and in
 * the panel (never colour alone). High parts are a quiet grey so the
 * uncertain ones stand out: amber for medium, red for low.
 */
import type { ConfidenceInfo, ConfidenceLevel, LandmarkConfidence, QualityComponent, Visibility } from './bodies-api';

export const LEVELS: readonly ConfidenceLevel[] = ['high', 'medium', 'low'];

export const LEVEL_COLOUR: Record<ConfidenceLevel, string> = {
  high: '#cbd5e1',
  medium: '#fbb315',
  low: '#dc3c3d',
};
/** Parts with no confidence (a record made before the summaries). */
export const UNKNOWN_COLOUR = '#64748b';

export const LEVEL_LABEL: Record<ConfidenceLevel, string> = {
  high: 'High confidence',
  medium: 'Medium',
  low: 'Low',
};

export const LEVEL_HINT: Record<ConfidenceLevel, string> = {
  high: 'seen, and where the frame shows it',
  medium: 'weakly seen, behind the own body, or a little off',
  low: 'hidden, outside the frame, not found, or far off',
};

/** Marks next to the level's name, so the level never rests on colour alone. */
export const LEVEL_MARK: Record<ConfidenceLevel, string> = { high: '●', medium: '◐', low: '○' };

export const VISIBILITY_LABEL: Record<Visibility, string> = {
  visible: 'visible',
  self_occluded: 'behind own body',
  occluded: 'behind another person',
  outside: 'outside the frame',
};

export const COMPONENT_LABEL: Record<QualityComponent, string> = {
  landmarks: 'Body parts',
  fit: 'Fit to 2D landmarks',
  silhouette: 'Silhouette vs mask',
  ground: 'Feet vs ground position',
  plausibility: 'Height and lean',
  placement: 'Depth spread',
};

export interface Thresholds {
  readonly high: number;
  readonly medium: number;
}

export const DEFAULT_THRESHOLDS: Thresholds = { high: 0.6, medium: 0.25 };

export function thresholds(info: ConfidenceInfo | null | undefined): Thresholds {
  return info ? { high: info.high, medium: info.medium } : DEFAULT_THRESHOLDS;
}

export function levelOf(confidence: number, t: Thresholds = DEFAULT_THRESHOLDS): ConfidenceLevel {
  return confidence >= t.high ? 'high' : confidence >= t.medium ? 'medium' : 'low';
}

/** `left_big_toe` → `left big toe`. */
export const partName = (name: string) => name.replace(/_/g, ' ');

/** Which way the facing points, in words: the pitch's four directions. */
export function facingWords(deg: number | null): string {
  if (deg === null) return 'unknown';
  const sectors = ['the right goal (+x)', 'the near touchline (+z)', 'the left goal (−x)', 'the far touchline (−z)'];
  return `${deg.toFixed(0)}°, towards ${sectors[Math.round(deg / 90) % 4]}`;
}

/** The reason a part is not high, or its level's hint. */
export function partReason(lm: LandmarkConfidence): string {
  return lm.reason ?? LEVEL_HINT[lm.level];
}

/** Lowest confidence first; ties by name. */
export function byConfidence(landmarks: readonly LandmarkConfidence[]): LandmarkConfidence[] {
  return [...landmarks].sort((a, b) => a.confidence - b.confidence || a.name.localeCompare(b.name));
}

function hexRgb(hex: string): [number, number, number] {
  const n = Number.parseInt(hex.slice(1), 16);
  return [(n >> 16) & 255, (n >> 8) & 255, n & 255].map((v) => v / 255) as [number, number, number];
}

/** sRGB (0-1) to linear light: three.js takes vertex colours as linear. */
export function srgbToLinear(v: number): number {
  return v <= 0.04045 ? v / 12.92 : ((v + 0.055) / 1.055) ** 2.4;
}

const LINEAR: Record<ConfidenceLevel | 'unknown', [number, number, number]> = {
  high: hexRgb(LEVEL_COLOUR.high).map(srgbToLinear) as [number, number, number],
  medium: hexRgb(LEVEL_COLOUR.medium).map(srgbToLinear) as [number, number, number],
  low: hexRgb(LEVEL_COLOUR.low).map(srgbToLinear) as [number, number, number],
  unknown: hexRgb(UNKNOWN_COLOUR).map(srgbToLinear) as [number, number, number],
};

/** Half-width of the blend across a threshold, so a part fades into the next. */
const BLEND = 0.04;

function mix(a: readonly number[], b: readonly number[], w: number): [number, number, number] {
  return [a[0] + (b[0] - a[0]) * w, a[1] + (b[1] - a[1]) * w, a[2] + (b[2] - a[2]) * w];
}

/** A confidence's colour, linear RGB: its level's, blended across the thresholds. */
export function confidenceColour(c: number, t: Thresholds = DEFAULT_THRESHOLDS): [number, number, number] {
  if (!Number.isFinite(c)) return LINEAR.unknown;
  const step = (edge: number) => Math.min(1, Math.max(0, (c - (edge - BLEND)) / (2 * BLEND)));
  if (c < (t.medium + t.high) / 2) return mix(LINEAR.low, LINEAR.medium, step(t.medium));
  return mix(LINEAR.medium, LINEAR.high, step(t.high));
}

/** Per-vertex colours (linear RGB, 3 per vertex) of per-vertex confidences. */
export function vertexColours(confidence: Float32Array, t: Thresholds = DEFAULT_THRESHOLDS): Float32Array {
  const out = new Float32Array(confidence.length * 3);
  for (let i = 0; i < confidence.length; i++) {
    const [r, g, b] = confidenceColour(confidence[i], t);
    out[3 * i] = r;
    out[3 * i + 1] = g;
    out[3 * i + 2] = b;
  }
  return out;
}

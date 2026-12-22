/**
 * The pitch in the app: its painted lines by the names the calibration gives
 * them, and the way between them and the frame's pixels.
 *
 * Pitch points are metres (x from the left goal line, z from the top
 * touchline), as everywhere in the backend.
 */
import { applyHomography, imageToPitch } from '../calibration/calibration';
import type { Matrix3 } from '../calibration/calibration-api';
import { distortPixel } from '../scene/virtual-camera';
import type { PitchDimensions } from '../scene/pitch-dimensions';

export type P2 = readonly [number, number];
export interface Marking {
  readonly id: string;
  readonly name: string;
  readonly points: readonly P2[];
  /** A straight painted line (only these can be drawn over). */
  readonly straight: boolean;
}

const ARC_POINTS = 48;

/** `side`: +1 when the camera is beyond the bottom touchline (z = width), -1 beyond the top one. */
export function markingsOf(pitch: PitchDimensions, side: 1 | -1 = 1): Marking[] {
  const { length: L, width: W, centreCircleRadius: R } = pitch;
  const C = W / 2;
  const near = (edge: 'top' | 'bottom') => ((edge === 'bottom') === (side > 0) ? 'near' : 'far');
  const half = Math.acos(Math.min(1, (pitch.penaltyAreaDepth - pitch.penaltySpotDistance) / R));
  const arc = (x: number, from: number, to: number): P2[] =>
    Array.from({ length: ARC_POINTS + 1 }, (_, i) => {
      const t = from + ((to - from) * i) / ARC_POINTS;
      return [x + R * Math.cos(t), C + R * Math.sin(t)];
    });
  const line = (id: string, name: string, a: P2, b: P2): Marking => ({ id, name, points: [a, b], straight: true });
  const end = (which: 'left' | 'right'): Marking[] => {
    const x = (d: number) => (which === 'left' ? d : L - d);
    const End = which === 'left' ? 'Left' : 'Right';
    const box = (id: string, name: string, depth: number, width: number): Marking[] => {
      const [a, b] = [C - width / 2, C + width / 2];
      return [
        line(`${id}_${which}_front`, `${End} ${name}, front`, [x(depth), a], [x(depth), b]),
        line(`${id}_${which}_top`, `${End} ${name}, ${near('top')} side`, [x(0), a], [x(depth), a]),
        line(`${id}_${which}_bottom`, `${End} ${name}, ${near('bottom')} side`, [x(0), b], [x(depth), b]),
      ];
    };
    const spot = pitch.penaltySpotDistance;
    return [
      line(`goal_line_${which}`, `${End} goal line`, [x(0), 0], [x(0), W]),
      ...box('penalty_area', 'penalty area', pitch.penaltyAreaDepth, pitch.penaltyAreaWidth),
      ...box('goal_area', 'goal area', pitch.goalAreaDepth, pitch.goalAreaWidth),
      {
        id: `penalty_arc_${which}`,
        name: `${End} penalty arc`,
        points: which === 'left' ? arc(spot, -half, half) : arc(L - spot, Math.PI - half, Math.PI + half),
        straight: false,
      },
    ];
  };
  return [
    line('touchline_top', `${near('top') === 'far' ? 'Far' : 'Near'} touchline`, [0, 0], [L, 0]),
    line('touchline_bottom', `${near('bottom') === 'far' ? 'Far' : 'Near'} touchline`, [0, W], [L, W]),
    line('halfway_line', 'Halfway line', [L / 2, 0], [L / 2, W]),
    { id: 'centre_circle', name: 'Centre circle', points: arc(L / 2, 0, 2 * Math.PI), straight: false },
    ...end('left'),
    ...end('right'),
  ];
}

/** Between the frame's pixels and the ground, through one calibration (lens included). */
export interface GroundMap {
  readonly width: number;
  readonly height: number;
  /** Null behind the camera. */
  readonly toFrame: (x: number, z: number) => P2 | null;
  /** Null above the horizon. */
  readonly toPitch: (u: number, v: number) => P2 | null;
}

export function groundMap(pitchToImage: Matrix3, imageToPitchH: Matrix3, lensK: number, width: number, height: number): GroundMap {
  const lens = { focal: 1, cx: width / 2, cy: height / 2, width, height, lensK };
  return {
    width,
    height,
    toFrame: (x, z) => {
      const p = applyHomography(pitchToImage, x, z);
      return p === null ? null : distortPixel(p, lens);
    },
    toPitch: (u, v) => imageToPitch(pitchToImage, imageToPitchH, lensK, width, height, u, v),
  };
}

/** Pitch points as SVG path data in frame pixels, sampled so that the lens can bend it. Breaks where it leaves the view. */
export function framePath(map: Pick<GroundMap, 'toFrame' | 'width' | 'height'>, points: readonly P2[]): string {
  const out: string[] = [];
  let pen = false;
  const add = (x: number, z: number) => {
    const p = map.toFrame(x, z);
    const inside = p !== null && Math.abs(p[0] - map.width / 2) < 3 * map.width && Math.abs(p[1] - map.height / 2) < 3 * map.height;
    if (inside) out.push(`${pen ? 'L' : 'M'}${p[0].toFixed(1)} ${p[1].toFixed(1)}`);
    pen = inside;
  };
  for (let i = 0; i + 1 < points.length; i += 1) {
    const [[x0, z0], [x1, z1]] = [points[i], points[i + 1]];
    const n = points.length > 8 ? 1 : 64;
    for (let j = i === 0 ? 0 : 1; j <= n; j += 1) add(x0 + ((x1 - x0) * j) / n, z0 + ((z1 - z0) * j) / n);
  }
  return out.length < 2 ? '' : out.join('');
}

/** The part of the pitch the frame shows, as a polygon of pitch points (empty: none of it). */
export function footprint(map: GroundMap, pitch: { readonly length: number; readonly width: number }, margin = 4): P2[] {
  const seen = (u: number, v: number): P2 | null => {
    const p = map.toPitch(u, v);
    return p !== null && p[0] > -margin && p[0] < pitch.length + margin && p[1] > -margin && p[1] < pitch.width + margin ? p : null;
  };
  const COLUMNS = 32;
  const ROWS = 48;
  const low: P2[] = [];
  const high: P2[] = [];
  for (let i = 0; i <= COLUMNS; i += 1) {
    const u = (map.width * i) / COLUMNS;
    let bottom: P2 | null = null;
    let top: P2 | null = null;
    for (let j = ROWS; j >= 0; j -= 1) {
      const p = seen(u, (map.height * j) / ROWS);
      if (p === null) continue;
      bottom ??= p;
      top = p;
    }
    if (bottom !== null && top !== null) {
      low.push(bottom);
      high.push(top);
    }
  }
  return low.length < 2 ? [] : [...low, ...high.reverse()];
}

/** How far a drawn line's ends are from a painted one as the calibration has it (px), and how much they differ in angle. */
function missOf(map: GroundMap, marking: Marking, a: P2, b: P2): { px: number; turn: number } | null {
  const [p, q] = marking.points;
  let best: { px: number; turn: number } | null = null;
  // Only its visible stretch counts, so it is measured in short pieces.
  const N = 40;
  const at = (i: number) => map.toFrame(p[0] + ((q[0] - p[0]) * i) / N, p[1] + ((q[1] - p[1]) * i) / N);
  const mid: P2 = [(a[0] + b[0]) / 2, (a[1] + b[1]) / 2];
  const angle = Math.atan2(b[1] - a[1], b[0] - a[0]);
  for (let i = 0; i < N; i += 1) {
    const [s, t] = [at(i), at(i + 1)];
    if (s === null || t === null) continue;
    const [dx, dy] = [t[0] - s[0], t[1] - s[1]];
    const size = dx * dx + dy * dy;
    if (size === 0) continue;
    const k = Math.min(1, Math.max(0, ((mid[0] - s[0]) * dx + (mid[1] - s[1]) * dy) / size));
    const px = Math.hypot(mid[0] - s[0] - k * dx, mid[1] - s[1] - k * dy);
    const between = Math.abs(((Math.atan2(dy, dx) - angle + 2.5 * Math.PI) % Math.PI) - Math.PI / 2);
    if (best === null || px < best.px) best = { px, turn: between };
  }
  return best;
}

/** Which painted line a drawn one most likely follows; null when none is near it and pointing the same way. */
export function lineUnder(map: GroundMap, markings: readonly Marking[], a: P2, b: P2): string | null {
  let best: { id: string; cost: number } | null = null;
  for (const m of markings) {
    if (!m.straight) continue;
    const miss = missOf(map, m, a, b);
    if (miss === null || miss.turn > 0.35 || miss.px > map.width * 0.12) continue;
    const cost = miss.px + miss.turn * map.width * 0.15;
    if (best === null || cost < best.cost) best = { id: m.id, cost };
  }
  return best?.id ?? null;
}

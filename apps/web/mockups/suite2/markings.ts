/** The pitch's painted lines, by the names the calibration gives them, with how well each one fitted this frame. */
import { pitch } from '../_shared/data';

export type P2 = readonly [number, number];
export interface Marking {
  readonly id: string;
  readonly name: string;
  /** On the pitch: metres from the goal line, metres from the far touchline. */
  readonly points: readonly P2[];
  /** Typical distance (px) from the painted line in the frame; null when it is not in the picture. */
  readonly px: number | null;
}

/** calibration.json of this incident: rms per marking found. */
const FOUND: Readonly<Record<string, number>> = {
  touchline_top: 0.51, goal_line_left: 0.89, penalty_area_left_top: 1.44, penalty_area_left_front: 1.04,
  penalty_area_left_bottom: 1.39, goal_area_left_top: 0.74, goal_area_left_front: 1.41, goal_area_left_bottom: 0.44,
  penalty_arc_left: 1.52,
};
const { length: L, width: W } = pitch;
const C = W / 2;
const arc = (x: number, from: number, to: number): P2[] =>
  Array.from({ length: 49 }, (_, i) => {
    const t = from + ((to - from) * i) / 48;
    return [x + pitch.centreCircleRadius * Math.cos(t), C + pitch.centreCircleRadius * Math.sin(t)];
  });
const HALF = Math.acos((pitch.penaltyAreaDepth - pitch.penaltySpotDistance) / pitch.centreCircleRadius);

function end(side: 'left' | 'right'): [string, string, P2[]][] {
  const x = (d: number) => (side === 'left' ? d : L - d);
  const box = (id: string, name: string, depth: number, width: number): [string, string, P2[]][] => {
    const [a, b] = [C - width / 2, C + width / 2];
    return [
      [`${id}_${side}_top`, `${name}, far side`, [[x(0), a], [x(depth), a]]],
      [`${id}_${side}_front`, `${name}, front`, [[x(depth), a], [x(depth), b]]],
      [`${id}_${side}_bottom`, `${name}, near side`, [[x(0), b], [x(depth), b]]],
    ];
  };
  return [
    [`goal_line_${side}`, 'Goal line', [[x(0), 0], [x(0), W]]],
    ...box('penalty_area', 'Penalty area', pitch.penaltyAreaDepth, pitch.penaltyAreaWidth),
    ...box('goal_area', 'Goal area', pitch.goalAreaDepth, pitch.goalAreaWidth),
    [`penalty_arc_${side}`, 'Penalty arc', side === 'left' ? arc(pitch.penaltySpotDistance, -HALF, HALF) : arc(L - pitch.penaltySpotDistance, Math.PI - HALF, Math.PI + HALF)],
  ];
}

export const markings: readonly Marking[] = (
  [
    ['touchline_top', 'Far touchline', [[0, 0], [L, 0]]],
    ...end('left'),
    ['touchline_bottom', 'Near touchline', [[0, W], [L, W]]],
    ['halfway', 'Halfway line', [[L / 2, 0], [L / 2, W]]],
    ['centre_circle', 'Centre circle', arc(L / 2, 0, 2 * Math.PI)],
    ...end('right'),
  ] as [string, string, P2[]][]
).map(([id, name, points]) => ({ id, name, points, px: FOUND[id] ?? null }));
export const foundMarkings = markings.filter((m) => m.px !== null);

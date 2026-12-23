/** Where the 3D is seen from: each view as a camera pose, for either goal and either side of the pitch. */
import type { P2 } from '../pitch';
import type { WorldCamera } from '../../world/world-api';
import type { IconName } from '../ui/Icon';

export type View = 'camera' | 'behind' | 'line' | 'side' | 'top';
export const VIEWS: readonly { readonly id: View; readonly name: string; readonly icon: IconName }[] = [
  { id: 'camera', name: 'TV camera', icon: 'camera' },
  { id: 'behind', name: 'Pitchside', icon: 'behind' },
  { id: 'line', name: 'Along the line', icon: 'along' },
  { id: 'side', name: 'Side on', icon: 'side' },
  { id: 'top', name: 'Above', icon: 'top' },
];

export type P3 = readonly [number, number, number];
export interface Pose {
  readonly position: P3;
  readonly target: P3;
  /** Degrees up and down on a canvas `aspect` wide; narrower ones keep the width. */
  readonly fov: number;
  readonly aspect: number;
}
export interface Stage {
  readonly camera: WorldCamera | null;
  /** +1: the recording camera is beyond the bottom touchline; -1: beyond the top one. */
  readonly side: 1 | -1;
  /** +1: the attack goes to the goal at x = 0, so upfield is +x; -1: the other way. */
  readonly upfield: 1 | -1;
  /** What the close views stand by: whoever is looked at, on the pitch. */
  readonly focus: P2;
  /** The offside line, or where the views that look along it should stand. */
  readonly lineX: number;
  /** What the line stands at, up to its top: the ball or the second-last opponent. Null: nothing has to be in the picture beside `focus`. */
  readonly decider: P3 | null;
  readonly people: readonly P2[];
}

const FAR = 200;
const UP = 120;
const TALL = 1.9;

/** Whoever is looked at with the line beside them, and what it stands at, from the grass up: a distance to the line means little without both. */
export const bothOf = ({ focus: [x, z], lineX, decider: d }: Stage): readonly P3[] =>
  d === null ? [] : [[x, 0, z], [x, TALL, z], [x + Math.max(-6, Math.min(6, lineX - x)), 1, z], [d[0], 0, d[2]], d];

export const dot = (a: P3, b: P3) => a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
/** To the right and up in the picture, for a camera that looks from the way `back` (a unit vector) points. */
export function axesOf(back: P3): readonly [across: P3, over: P3] {
  const flat = Math.hypot(back[0], back[2]);
  const across: P3 = [back[2] / flat, 0, -back[0] / flat];
  return [across, [back[1] * across[2], back[2] * across[0] - back[0] * across[2], -back[1] * across[0]]];
}
/** How much can be seen to each side of straight ahead, per metre away. */
export interface Opening {
  readonly left: number;
  readonly right: number;
  readonly up: number;
  readonly down: number;
}
/** Points that have to be in the picture stay off its edge: a player is half a metre wide, and a number goes over them. */
const ROOM = 0.8;
/**
 * The camera, moved back and to the side without turning, no further than
 * needed for every point to be in the picture: not at all when they all are.
 */
export function standBack(position: P3, target: P3, points: readonly P3[], { left, right, up, down }: Opening): Pick<Pose, 'position' | 'target'> {
  const to = [position[0] - target[0], position[1] - target[1], position[2] - target[2]] as const;
  const length = Math.hypot(...to);
  const back: P3 = [to[0] / length, to[1] / length, to[2] / length];
  const [across, over] = axesOf(back);
  const [l, r, u, d] = [left * ROOM, right * ROOM, up * ROOM, down * ROOM];
  const at = points.map((p) => [dot(p, across), dot(p, over), dot(p, back)] as const);
  // Each edge of the picture, pushed out until everything is inside it.
  const [east, west] = [Math.max(...at.map(([a, , c]) => a + r * c)), Math.min(...at.map(([a, , c]) => a - l * c))];
  const [top, bottom] = [Math.max(...at.map(([, b, c]) => b + u * c)), Math.min(...at.map(([, b, c]) => b - d * c))];
  const far = Math.max(dot(position, back), (east - west) / (l + r), (top - bottom) / (u + d));
  const between = (v: number, low: number, high: number) => Math.min(high, Math.max(low, v));
  const x = between(dot(position, across), east - r * far, west + l * far);
  const y = between(dot(position, over), top - u * far, bottom + d * far);
  const spot = (depth: number): P3 => [0, 1, 2].map((i) => x * across[i] + y * over[i] + depth * back[i]) as unknown as P3;
  return { position: spot(far), target: spot(dot(target, back)) };
}
/** The same view, from as far back as it takes to see both. */
function withBoth(pose: Pose, stage: Stage): Pose {
  if (stage.decider === null) return pose;
  const up = Math.tan((pose.fov * Math.PI) / 360);
  const side = up * pose.aspect;
  return { ...pose, ...standBack(pose.position, pose.target, bothOf(stage), { left: side, right: side, up, down: up }) };
}

export function poseOf(view: View, stage: Stage): Pose {
  const { camera, side, upfield, focus, lineX, decider, people } = stage;
  // Between the line and the person, so that both are in the picture.
  const x = lineX + Math.max(-6, Math.min(6, (focus[0] - lineX) / 2));
  const z = focus[1];
  switch (view) {
    case 'camera': {
      if (camera === null) return poseOf('behind', stage);
      const [cx, cy, cz] = camera.position_m;
      const target = camera.target_m ?? ([cx + 60 * camera.forward[0], cy + 60 * camera.forward[1], cz + 60 * camera.forward[2]] as const);
      return { position: camera.position_m, target, fov: camera.fov_deg[1], aspect: camera.image_width / camera.image_height };
    }
    case 'behind':
      return withBoth({ position: [x + upfield * 9.5, 5, z + side * 22], target: [x + upfield * 0.9, 0.7, z - side * 3], fov: 20, aspect: 1.7 }, stage);
    case 'line': {
      // Higher up when what the line stands at is on the near side, to see over it to the player.
      const between = decider === null ? 0 : Math.min(15, Math.max(0, side * (decider[2] - z) - 3));
      return withBoth({ position: [lineX + upfield * 0.6, 2.3 + between * 0.25, z + side * 17], target: [lineX - upfield * 0.4, 0.85, z - side * 4], fov: 21, aspect: 1.7 }, stage);
    }
    case 'side':
      // From so far away that there is next to no perspective: along the pitch, everything is where it is.
      return { position: [x + upfield * 1.2, 1.6, z + side * FAR], target: [x + upfield * 1.2, 1.5, z], fov: 1.95, aspect: 1.9 };
    case 'top': {
      const near = people.filter((p) => Math.hypot(p[0] - x, p[1] - z) < 26);
      const xs = [...near.map((p) => p[0]), lineX, focus[0]];
      const zs = [...near.map((p) => p[1]), z, decider?.[2] ?? z];
      const [x0, x1, z0, z1] = [Math.min(...xs), Math.max(...xs), Math.min(...zs), Math.max(...zs)];
      const half = Math.max((z1 - z0) / 2, (x1 - x0) / 2 / 1.5) + 4;
      const [mx, mz] = [(x0 + x1) / 2, (z0 + z1) / 2];
      // A hair towards the camera's side, so that its touchline is at the bottom of the picture.
      return { position: [mx, UP, mz + side * 0.02], target: [mx, 0, mz], fov: (2 * Math.atan(half / UP) * 180) / Math.PI, aspect: 1.5 };
    }
  }
}

/** The view's angle up and down on this canvas (degrees). */
export function fovOn(pose: Pose, size: { readonly width: number; readonly height: number }): number {
  const across = Math.tan((pose.fov * Math.PI) / 360) * Math.max(1, pose.aspect / (size.width / Math.max(1, size.height)));
  return (2 * Math.atan(across) * 180) / Math.PI;
}

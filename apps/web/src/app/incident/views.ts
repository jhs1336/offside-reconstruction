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

type P3 = readonly [number, number, number];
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
  readonly people: readonly P2[];
}

const FAR = 200;
const UP = 120;

export function poseOf(view: View, { camera, side, upfield, focus, lineX, people }: Stage): Pose {
  // Between the line and the person, so that both are in the picture.
  const x = lineX + Math.max(-6, Math.min(6, (focus[0] - lineX) / 2));
  const z = focus[1];
  switch (view) {
    case 'camera': {
      if (camera === null) return poseOf('behind', { camera, side, upfield, focus, lineX, people });
      const [cx, cy, cz] = camera.position_m;
      const target = camera.target_m ?? ([cx + 60 * camera.forward[0], cy + 60 * camera.forward[1], cz + 60 * camera.forward[2]] as const);
      return { position: camera.position_m, target, fov: camera.fov_deg[1], aspect: camera.image_width / camera.image_height };
    }
    case 'behind':
      return { position: [x + upfield * 9.5, 5, z + side * 22], target: [x + upfield * 0.9, 0.7, z - side * 3], fov: 20, aspect: 1.7 };
    case 'line':
      return { position: [lineX + upfield * 0.6, 2.3, z + side * 17], target: [lineX - upfield * 0.4, 0.85, z - side * 4], fov: 21, aspect: 1.7 };
    case 'side':
      // From so far away that there is next to no perspective: along the pitch, everything is where it is.
      return { position: [x + upfield * 1.2, 1.6, z + side * FAR], target: [x + upfield * 1.2, 1.5, z], fov: 1.95, aspect: 1.9 };
    case 'top': {
      const near = people.filter((p) => Math.hypot(p[0] - x, p[1] - z) < 26);
      const xs = [...near.map((p) => p[0]), lineX, focus[0]];
      const zs = [...near.map((p) => p[1]), z];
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

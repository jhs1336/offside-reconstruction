import { Matrix4, PerspectiveCamera, Vector3 } from 'three';
import { describe, expect, it } from 'vitest';
import { projectionMatrix, renderPixel } from '../../scene/virtual-camera';
import type { WorldCamera } from '../../world/world-api';
import type { P2 } from '../pitch';
import { clearWay, coveredAt, fitted, poseShot, positionOf, recordingShot, shotAt, shotsBetween, TIMING, WAYS, type FlightKind, type Shot } from './flight-path';
import { poseOf, type Stage } from './views';

/** A TV camera high in the stands, leaning a little, looking at the left penalty area. */
function tvCamera(): WorldCamera {
  const eye = new PerspectiveCamera();
  eye.position.set(48.7, 13.5, 98.6);
  eye.up.set(0.01, 1, 0).normalize();
  eye.lookAt(12.2, 0, 42.6);
  eye.updateMatrixWorld();
  const e = eye.matrixWorld.elements;
  const right = [e[0], e[1], e[2]] as const;
  const up = [e[4], e[5], e[6]] as const;
  const forward = [-e[8], -e[9], -e[10]] as const;
  return {
    position_m: [48.7, 13.5, 98.6], rotation_world_to_camera: [right, [-up[0], -up[1], -up[2]], forward], forward, up, right, target_m: [12.2, 0, 42.6],
    focal_px: 3936, image_width: 1280, image_height: 720, lens_k: 0.02, fov_deg: [18.5, 10.5], principal_point_px: [652, 351],
  };
}
const camera = tvCamera();
const canvas = { width: 1056, height: 906 };
const pane = { x: 0, y: 490, width: 1056, height: 416 };
const people: readonly P2[] = [[13, 35.6], [15.7, 41.6], [11, 38], [20, 47]];
const stage: Stage = { camera, side: 1, upfield: 1, focus: [13, 35.5], lineX: 11.7, decider: null, people };
const frame = { x: 210, y: 40, width: 640, height: 360 };
const first = recordingShot(camera, frame, stage.focus);
const last = poseShot(poseOf('behind', stage), pane);
const path = (kind: FlightKind, way: readonly [number, number] = WAYS[0]) => [first, ...shotsBetween(kind, stage, canvas, way), last];

/** Where a spot of the world is on the canvas, as the flying camera draws it. */
function seen(shot: Shot, spot: readonly [number, number, number]): P2 {
  const eye = new PerspectiveCamera();
  eye.position.set(...positionOf(shot));
  eye.up.set(shot.lean[0], 1, shot.lean[1]).normalize();
  eye.lookAt(...shot.target);
  eye.updateMatrixWorld();
  const p = new Vector3(...spot).applyMatrix4(new Matrix4().copy(eye.matrixWorld).invert());
  p.applyMatrix4(projectionMatrix({ focal: shot.focal, cx: shot.centre[0], cy: shot.centre[1], ...canvas, lensK: 0 }, 1, 400));
  return [((p.x + 1) / 2) * canvas.width, ((1 - p.y) / 2) * canvas.height];
}

describe('the flight into the 3D', () => {
  it('starts as the recording camera, with the frame where it lies on the screen', () => {
    for (const spot of [[13, 1.1, 35.6], [0, 2.44, 38], [16.5, 0, 14], [24, 0, 60]] as const) {
      const px = renderPixel(camera, spot)!;
      const at = seen(shotAt(path('bodies'), TIMING.bodies.moves, 0), spot);
      expect(at[0]).toBeCloseTo(frame.x + px[0] / 2, 2);
      expect(at[1]).toBeCloseTo(frame.y + px[1] / 2, 2);
    }
  });
  it.each(['bodies', 'offside'] as const)('ends in the view that is open, in its own place (%s)', (kind) => {
    const end = shotAt(path(kind), TIMING[kind].moves, TIMING[kind].total);
    const pose = poseOf('behind', stage);
    positionOf(end).forEach((v, i) => expect(v).toBeCloseTo(pose.position[i], 6));
    expect(end.centre).toEqual([528, 698]);
    expect(end.focal).toBeCloseTo(last.focal, 6);
    expect(coveredAt(kind, TIMING[kind].total, canvas, pane)).toEqual(pane);
    expect(coveredAt(kind, 1, canvas, pane)).toEqual({ x: 0, y: 0, ...canvas });
  });
  it.each(['bodies', 'offside'] as const)('never jumps, stops short, or goes under the grass (%s)', (kind) => {
    const { moves, total } = TIMING[kind];
    const at = (t: number) => new Vector3(...positionOf(shotAt(path(kind), moves, t)));
    let before = 0;
    for (let t = 0; t < total; t += 1 / 60) {
      const speed = at(t + 1 / 60).distanceTo(at(t));
      // Metres in a sixtieth of a second, and how much that changes from one to the next.
      expect(speed).toBeLessThan(1);
      expect(Math.abs(speed - before)).toBeLessThan(0.05);
      expect(at(t).y).toBeGreaterThan(1);
      before = speed;
    }
  });
  it('keeps clear of whoever stands in its way', () => {
    expect(clearWay('bodies', first, last, stage, canvas, people)).toEqual(WAYS[0]);
    const low = positionOf(shotAt(path('bodies'), TIMING.bodies.moves, 5.2));
    expect(clearWay('bodies', first, last, stage, canvas, [...people, [low[0], low[2]]])).not.toEqual(WAYS[0]);
  });
  it('keeps both the player and what the line stands at in the picture, from the line being drawn to the end', () => {
    // The ball out on the wing, the player in the middle.
    const wide: Stage = { ...stage, focus: [13.3, 43.4], lineX: 11, decider: [11.1, 0.6, 58.7] };
    const shots = (s: Stage, way: readonly [number, number]) => [first, ...shotsBetween('offside', s, canvas, way), poseShot(poseOf('behind', s), pane)];
    const missing = (s: Stage, way: readonly [number, number]) => {
      const out: string[] = [];
      for (let t = TIMING.offside.plane[0]; t <= TIMING.offside.total; t += 0.1) {
        const { x, y, width, height } = coveredAt('offside', t, canvas, pane);
        for (const [name, spot] of [['ball', wide.decider!], ['player', [13.3, 1, 43.4]]] as const) {
          const [px, py] = seen(shotAt(shots(s, way), TIMING.offside.moves, t), spot);
          if (px < x + 15 || px > x + width - 15 || py < y + 15 || py > y + height - 15) out.push(`${name} ${t.toFixed(1)}`);
        }
      }
      return out;
    };
    for (const way of WAYS) expect(missing(wide, way)).toEqual([]);
    // Framed on the player alone, the ball is lost.
    expect(missing({ ...wide, decider: null }, WAYS[0]).filter((m) => m.startsWith('ball')).length).toBeGreaterThan(20);
  });
  it('goes the short way round for either goal and either side of the pitch', () => {
    for (const side of [1, -1] as const) {
      for (const upfield of [1, -1] as const) {
        const s = { ...stage, side, upfield };
        const shots = [poseShot(poseOf('line', s), pane), ...shotsBetween('bodies', s, canvas, WAYS[0]), poseShot(poseOf('behind', s), pane)];
        let far = 0;
        for (let t = 0; t < 8; t += 0.05) far += Math.abs(shotAt(shots, TIMING.bodies.moves, t + 0.05).azimuth - shotAt(shots, TIMING.bodies.moves, t).azimuth);
        expect(far).toBeLessThan(Math.PI);
      }
    }
  });
  it('starts from the whole frame when the footage is not on screen', () => {
    expect(fitted(camera, canvas)).toEqual({ x: 0, y: 156, width: 1056, height: 594 });
  });
});

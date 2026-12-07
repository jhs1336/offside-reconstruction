import { describe, expect, it } from 'vitest';
import { Matrix4, Quaternion, Vector3 as V3 } from 'three';
import type { Vector3 } from '../selection/selection-api';
import type { WorldCamera } from '../world/world-api';
import {
  cameraQuaternion,
  intrinsicsOf,
  lensOverscan,
  lensSource,
  orbitUp,
  pixelToUv,
  renderPixel,
} from './virtual-camera';
import fixture from './virtual-camera.fixture.json';

/**
 * The fixture is the backend's own projection (`Camera.project_undistorted`
 * and `Camera.project`, lens included) of world points seen across the
 * frame, corners included, for a real incident's camera (inc_1f78, k =
 * 0.028) and a synthetic barrel lens (k = -0.08, roll 2°).
 */
interface Case {
  readonly name: string;
  readonly camera: WorldCamera;
  readonly points: readonly { world: Vector3; undistorted: [number, number]; pixel: [number, number] }[];
}
const CASES = fixture as unknown as readonly Case[];

describe('virtual camera', () => {
  it.each(CASES.map((c) => [c.name, c] as const))('%s: the pinhole render lands where the backend projects', (_, c) => {
    expect(c.points.length).toBeGreaterThanOrEqual(8);
    for (const p of c.points) {
      const px = renderPixel(c.camera, p.world);
      expect(px).not.toBeNull();
      expect(px![0]).toBeCloseTo(p.undistorted[0], 1);
      expect(px![1]).toBeCloseTo(p.undistorted[1], 1);
    }
  });

  it.each(CASES.map((c) => [c.name, c] as const))('%s: the lens puts each point at its frame pixel', (_, c) => {
    const k = intrinsicsOf(c.camera);
    const m = lensOverscan(k.lensK);
    for (const p of c.points) {
      // The frame pixel shows the render where the lens samples it ...
      const [tu, tv] = lensSource(pixelToUv(p.pixel, k), k, m);
      const sampled = [k.width / 2 + (tu - 0.5) * m * k.width, k.height / 2 - (tv - 0.5) * m * k.height];
      // ... and the (overscanned) render has the world point there.
      const rendered = renderPixel(c.camera, p.world, 0.1, 1000, m)!;
      expect(Math.hypot(sampled[0] - rendered[0], sampled[1] - rendered[1])).toBeLessThan(0.05);
    }
  });

  it('enlarges the render only for a barrel lens', () => {
    expect(lensOverscan(0.03)).toBe(1);
    expect(lensOverscan(0)).toBe(1);
    expect(lensOverscan(-0.08)).toBeCloseTo(1 / 0.92, 9);
    // The frame's corners sample inside the enlarged render.
    const k = intrinsicsOf(CASES[1].camera);
    const m = lensOverscan(k.lensK);
    const corner = lensSource([1, 1], k, m);
    expect(corner[0]).toBeCloseTo(1, 9);
    expect(corner[1]).toBeCloseTo(1, 9);
  });

  it('keeps the roll: the camera looks along its forward axis with its up', () => {
    const c = CASES[1].camera;
    const q = cameraQuaternion(c);
    const forward = new V3(0, 0, -1).applyQuaternion(q);
    const up = new V3(0, 1, 0).applyQuaternion(q);
    expect(forward.toArray()).toEqual(c.forward.map((v) => expect.closeTo(v, 6)));
    expect(up.toArray()).toEqual(c.up.map((v) => expect.closeTo(v, 6)));
    expect(c.roll_deg).not.toBe(0);
  });

  it.each(CASES.map((c) => [c.name, c] as const))(
    '%s: orbiting starts from the exact view, and its up leans only by the roll',
    (_, c) => {
      const cam = c.camera;
      const up = orbitUp(cam);
      // What OrbitControls does: look from the camera at its target with this up.
      const m = new Matrix4().lookAt(new V3(...cam.position_m), new V3(...cam.target_m!), new V3(...up));
      const q = new Quaternion().setFromRotationMatrix(m);
      expect(q.angleTo(cameraQuaternion(cam))).toBeLessThan(1e-5);
      const lean = (Math.acos(up[1]) * 180) / Math.PI;
      expect(lean).toBeCloseTo(Math.abs(cam.roll_deg!), 1);
    },
  );

  it('follows the principal point', () => {
    const c = CASES[0].camera;
    const shifted: WorldCamera = {
      ...c,
      principal_point_px: [c.image_width / 2 + 12, c.image_height / 2 - 7],
    };
    for (const p of CASES[0].points) {
      const a = renderPixel(c, p.world)!;
      const b = renderPixel(shifted, p.world)!;
      expect(b[0] - a[0]).toBeCloseTo(12, 6);
      expect(b[1] - a[1]).toBeCloseTo(-7, 6);
    }
  });
});

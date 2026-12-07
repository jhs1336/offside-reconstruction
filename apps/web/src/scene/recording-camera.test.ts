import { describe, expect, it } from 'vitest';
import type { WorldCamera } from '../world/world-api';
import { IMAGE_PLANE_M, recordingCameraGeometry } from './recording-camera';

const norm = (v: readonly number[]) => Math.hypot(...v);
const unit = (v: readonly number[]) => v.map((x) => x / norm(v)) as [number, number, number];

/** Looking down at 30° towards -z, level: the top corners' rays miss the pitch. */
function camera(): WorldCamera {
  const forward = unit([0, -0.5, -Math.sqrt(3) / 2]);
  const up = unit([0, Math.sqrt(3) / 2, -0.5]);
  const rays = [unit([-0.3, 0.1, -1]), unit([0.3, 0.1, -1]), unit([0.3, -0.9, -1]), unit([-0.3, -0.9, -1])];
  return {
    position_m: [50, 15, 100],
    rotation_world_to_camera: [
      [1, 0, 0],
      [-up[0], -up[1], -up[2]],
      forward,
    ],
    forward,
    up,
    right: [1, 0, 0],
    target_m: [50, 0, 100 - 15 * Math.sqrt(3)],
    focal_px: 1000,
    image_width: 1280,
    image_height: 720,
    lens_k: 0,
    fov_deg: [65, 40],
    frustum: {
      corner_rays: rays,
      corner_pitch_m: [null, null, [40, 80], [60, 80]],
      footprint_m: [
        [30, 20],
        [70, 20],
        [60, 80],
        [40, 80],
      ],
      footprint_margin_m: 15,
      horizon_in_frame: true,
    },
  };
}

describe('recordingCameraGeometry', () => {
  it('draws the frame ahead, the edges to the pitch and the footprint on it', () => {
    const c = camera();
    const g = recordingCameraGeometry(c)!;
    expect(g.centre).toEqual([50, 15, 100]);
    // Every frame corner is IMAGE_PLANE_M ahead along the optical axis.
    for (const p of g.frame) {
      const d = [p[0] - 50, p[1] - 15, p[2] - 100];
      expect(d[0] * c.forward[0] + d[1] * c.forward[1] + d[2] * c.forward[2]).toBeCloseTo(IMAGE_PLANE_M, 9);
    }
    // The up mark points above the frame's top edge.
    expect(g.upMark[2][1]).toBeGreaterThan((g.frame[0][1] + g.frame[1][1]) / 2);
    // Corners that see the pitch end on it; the others stop along their rays.
    expect(g.edges[2]).toEqual([40, 0, 80]);
    expect(g.edges[3]).toEqual([60, 0, 80]);
    expect(g.edges[0][1]).toBeGreaterThan(15);
    expect(g.footprint).toHaveLength(4);
    expect(g.footprint.every((p) => p[1] > 0 && p[1] < 0.05)).toBe(true);
  });

  it('needs the frustum (older records have none)', () => {
    expect(recordingCameraGeometry({ ...camera(), frustum: null })).toBeNull();
  });
});

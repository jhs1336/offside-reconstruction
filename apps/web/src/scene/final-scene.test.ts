import { describe, expect, it } from 'vitest';
import type { Vector3 } from '../selection/selection-api';
import type { WorldCamera, WorldObject, WorldScene } from '../world/world-api';
import { sceneReadiness, type SceneListEntry } from '../world/scene-api';
import type { BodyGeometry } from '../bodies/glb';
import { planeInFrame } from './final-scene';
import { cameraSide, viewPreset, worldBodies, SIDE_SPAN_M } from './incident-scene';
import { DEFAULT_PITCH } from './pitch-dimensions';
import { distortPixel, framePixel, intrinsicsOf, lensSource, pixelToUv } from './virtual-camera';
import fixture from './virtual-camera.fixture.json';

interface Case {
  readonly name: string;
  readonly camera: WorldCamera;
  readonly points: readonly { world: Vector3; undistorted: [number, number]; pixel: [number, number] }[];
}
const CASES = fixture as unknown as readonly Case[];
const PITCH = DEFAULT_PITCH;
const SIZE = { width: 1200, height: 675 };

describe('views', () => {
  it('looks from the recording camera’s side', () => {
    expect(cameraSide(97.6, PITCH)).toBe(1);
    expect(cameraSide(-30, PITCH)).toBe(-1);
    expect(cameraSide(null, PITCH)).toBe(1);
    const free = viewPreset('free', PITCH, 30, 1, SIZE);
    expect(free.position[2]).toBeGreaterThan(PITCH.width);
    expect(free.zoom).toBeNull();
    expect(viewPreset('free', PITCH, 30, -1, SIZE).position[2]).toBeLessThan(0);
  });

  it('fits the whole pitch top-down, the camera’s touchline at the bottom', () => {
    const top = viewPreset('top', PITCH, 30, 1, SIZE);
    expect(top.position[0]).toBe(PITCH.length / 2);
    // Straight down, a hair towards the camera's side.
    expect(top.position[2] - top.target[2]).toBeGreaterThan(0);
    expect(top.position[2] - top.target[2]).toBeLessThan(0.01);
    // The pitch (and its margin) fits the canvas both ways.
    expect(top.zoom! * PITCH.length).toBeLessThanOrEqual(SIZE.width);
    expect(top.zoom! * PITCH.width).toBeLessThanOrEqual(SIZE.height);
  });

  it('stands side-on and along the line on the plane', () => {
    const side = viewPreset('side', PITCH, 12.5, 1, SIZE);
    // Looking straight across at the plane: no sideways component, so every x is drawn where it is.
    expect(side.position[0]).toBe(12.5);
    expect(side.target[0]).toBe(12.5);
    expect(side.position[1]).toBe(side.target[1]);
    expect(side.zoom).toBeCloseTo(SIZE.width / SIDE_SPAN_M);
    // The pitch is below the middle of the canvas, above the buttons.
    const groundFromBottom = SIZE.height / 2 - side.target[1] * side.zoom!;
    expect(groundFromBottom).toBeGreaterThan(0.1 * SIZE.height);
    expect(groundFromBottom).toBeLessThan(0.4 * SIZE.height);
    // Along the line, just beyond the people near it (towards the camera); the far-off ones do not count.
    const people = [[10, 12], [14, 20], [60, 60]] as const;
    expect(viewPreset('line', PITCH, 12.5, 1, SIZE, people).position[2]).toBe(32);
    expect(viewPreset('line', PITCH, 12.5, -1, SIZE, people).position[2]).toBe(0);
    // The free view starts over everyone.
    expect(viewPreset('free', PITCH, 12.5, 1, SIZE, people).target).toEqual([28, 0, 92 / 3]);
    const line = viewPreset('line', PITCH, 120, -1, SIZE);
    // Clamped onto the pitch; from beyond the top touchline, looking across.
    expect(line.position[0]).toBe(PITCH.length);
    expect(line.position[2]).toBeLessThan(0);
    expect(line.target[2]).toBeGreaterThan(PITCH.width);
  });
});

describe('the lens, forwards', () => {
  it.each(CASES.map((c) => [c.name, c] as const))('%s: frame pixels as the backend projects them', (_, c) => {
    for (const p of c.points) {
      const px = framePixel(c.camera, p.world)!;
      expect(Math.hypot(px[0] - p.pixel[0], px[1] - p.pixel[1])).toBeLessThan(0.1);
    }
  });

  it('undoes what the lens pass samples', () => {
    for (const lensK of [0.03, -0.08]) {
      const k = { focal: 1000, cx: 640, cy: 360, width: 1280, height: 720, lensK };
      for (const p of [[10, 10], [640, 360], [1200, 700], [300, 500]] as [number, number][]) {
        const d = distortPixel(p, k)!;
        const [u, v] = lensSource(pixelToUv(d, k), k, 1);
        expect(u * k.width).toBeCloseTo(p[0], 6);
        expect((1 - v) * k.height).toBeCloseTo(p[1], 6);
      }
    }
    expect(distortPixel([5000, 5000], { focal: 1, cx: 640, cy: 360, width: 1280, height: 720, lensK: 0.9 })).toBeNull();
  });
});

describe('the offside plane in the frame', () => {
  it('draws its pitch line and its top through the recording camera', () => {
    const camera = CASES[0].camera;
    const k = intrinsicsOf(camera);
    const plane = planeInFrame(camera, 12, PITCH.width, 2)!;
    expect(plane.ground.length).toBe(33);
    expect(plane.outline.length).toBe(66);
    // The line's ends are its touchline points; the top is above (smaller v) the line.
    expect(plane.ground[0]).toEqual(framePixel(camera, [12, 0, 0]));
    expect(plane.outline[plane.outline.length - 1][1]).toBeLessThan(plane.ground[0][1]);
    expect(plane.ground.some(([u, v]) => u >= 0 && u <= k.width && v >= 0 && v <= k.height)).toBe(true);
  });
});

describe('scene bodies', () => {
  it('takes each world object’s mesh by name, at its feet', () => {
    const geometry = { positions: new Float32Array(9) } as unknown as BodyGeometry;
    const object = (key: string, mesh: string | null) =>
      ({ key, pitch_m: [10, 20], body: mesh === null ? null : { mesh, quality: 0.8 } }) as unknown as WorldObject;
    const world = { objects: [object('det_000', 'person_0'), object('det_001', null), object('det_002', 'gone')] } as unknown as WorldScene;
    const bodies = worldBodies(world, new Map([['person_0', geometry]]))!;
    expect([...bodies.keys()]).toEqual(['det_000']);
    expect(bodies.get('det_000')).toEqual({ geometry, support: [10, 20], quality: 0.8 });
    expect(worldBodies(world, null)).toBeNull();
  });
});

describe('scene list', () => {
  const entry: SceneListEntry = {
    id: 'inc_1', file_name: 'a.mkv', time_s: 1, frame_index: 25, calibration: true, detections: true,
    camera_track: true, player_tracks: true, ball_track: true, bodies: ['appearance', 'hybrid'], stored_at: null,
  };
  it('says how far each incident has got', () => {
    expect(sceneReadiness(entry)).toEqual({ level: 'ok', text: 'bodies AH · tracks' });
    expect(sceneReadiness({ ...entry, bodies: [] }).level).toBe('partial');
    expect(sceneReadiness({ ...entry, calibration: false })).toEqual({ level: 'missing', text: 'no calibration' });
  });
});

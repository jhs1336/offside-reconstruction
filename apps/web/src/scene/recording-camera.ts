/**
 * The recording camera drawn in the scene, from the world scene's camera:
 * where it stands, its frame a few metres ahead of it (with a mark on the
 * frame's top edge, so the roll shows), the frustum's edges down to where
 * the frame's corners meet the pitch, its optical axis, and its footprint:
 * the part of the pitch the frame shows.
 */
import type { Vector3 } from '../selection/selection-api';
import type { WorldCamera } from '../world/world-api';

/** The frame is drawn this far ahead of the camera (m, along its optical axis). */
export const IMAGE_PLANE_M = 8;
/** A corner's edge above the horizon is drawn this long (m). */
const SKY_EDGE_M = 60;
/** The footprint sits this high, over the pitch's markings. */
const FOOTPRINT_Y = 0.025;

export interface RecordingCameraGeometry {
  readonly centre: Vector3;
  /** The frame's corners at `IMAGE_PLANE_M` ahead: top-left, top-right, bottom-right, bottom-left. */
  readonly frame: readonly Vector3[];
  /** A triangle on the frame's top edge, pointing to the camera's up. */
  readonly upMark: readonly Vector3[];
  /** The far ends of the frustum's edges: each corner's point on the pitch, or a stretch of its ray above the horizon. */
  readonly edges: readonly Vector3[];
  /** Where the optical axis meets the pitch. */
  readonly target: Vector3 | null;
  /** The pitch inside the frame, just above the pitch (closed: first point not repeated). */
  readonly footprint: readonly Vector3[];
}

const add = (a: Vector3, b: Vector3, s = 1): Vector3 => [a[0] + s * b[0], a[1] + s * b[1], a[2] + s * b[2]];
const dot = (a: Vector3, b: Vector3) => a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
const lerp = (a: Vector3, b: Vector3, t: number): Vector3 => add(a, [b[0] - a[0], b[1] - a[1], b[2] - a[2]], t);

export function recordingCameraGeometry(camera: WorldCamera): RecordingCameraGeometry | null {
  const f = camera.frustum;
  if (!f || f.corner_rays.length !== 4) return null;
  const c = camera.position_m;
  const frame = f.corner_rays.map((ray) => add(c, ray, IMAGE_PLANE_M / Math.max(dot(ray, camera.forward), 1e-6)));
  const [tl, tr] = frame;
  const width = Math.hypot(tr[0] - tl[0], tr[1] - tl[1], tr[2] - tl[2]);
  const upMark = [lerp(tl, tr, 0.4), lerp(tl, tr, 0.6), add(lerp(tl, tr, 0.5), camera.up, 0.12 * width)];
  const edges = f.corner_rays.map((ray, i) => {
    const hit = f.corner_pitch_m[i];
    return hit ? ([hit[0], 0, hit[1]] as Vector3) : add(c, ray, SKY_EDGE_M);
  });
  return {
    centre: c,
    frame,
    upMark,
    edges,
    target: camera.target_m,
    footprint: f.footprint_m.map(([x, z]) => [x, FOOTPRINT_Y, z] as Vector3),
  };
}

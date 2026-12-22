/** Between the frame's pixels and the world, through the recording camera (lens included). */
import type { BodyGeometry } from '../../src/bodies/glb';
import { distortPixel, framePixel, intrinsicsOf, lensSource } from '../../src/scene/virtual-camera';
import { lineX, people, pitch, scene, type Kit } from '../_shared/data';
import type { P2 } from './markings';

export const W = 1280;
export const H = 720;
const camera = scene.world.camera!;
const K = intrinsicsOf(camera);
const [RX, RY, RZ] = camera.rotation_world_to_camera;
const [CX, CY, CZ] = camera.position_m;

export const pixelOf = (x: number, y: number, z: number) => framePixel(camera, [x, y, z]);

/** The spot on the ground under a frame pixel: metres from the goal line and from the far touchline. */
export function groundAt(u: number, v: number): P2 | null {
  const [su, sv] = lensSource([u / W, 1 - v / H], K);
  const [a, b] = [(su * W - K.cx) / K.focal, ((1 - sv) * H - K.cy) / K.focal];
  // The ray in the world: the rotation's transpose times (a, b, 1).
  const dx = RX[0] * a + RY[0] * b + RZ[0];
  const dy = RX[1] * a + RY[1] * b + RZ[1];
  const dz = RX[2] * a + RY[2] * b + RZ[2];
  if (dy >= 0) return null;
  const t = -CY / dy;
  const [x, z] = [CX + t * dx, CZ + t * dz];
  return x > -4 && x < pitch.length + 4 && z > -4 && z < pitch.width + 4 ? [x, z] : null;
}

/** Points on the pitch as an SVG path in frame pixels, sampled so that the lens can bend it. */
export function framePath(points: readonly P2[], y = 0): string {
  const out: string[] = [];
  for (let i = 0; i + 1 < points.length; i += 1) {
    const [[x0, z0], [x1, z1]] = [points[i], points[i + 1]];
    const n = points.length > 8 ? 1 : 48;
    for (let j = i === 0 ? 0 : 1; j <= n; j += 1) {
      const p = pixelOf(x0 + ((x1 - x0) * j) / n, y, z0 + ((z1 - z0) * j) / n);
      if (p !== null && Math.abs(p[0]) < 4 * W && Math.abs(p[1]) < 4 * H) out.push(`${p[0].toFixed(1)} ${p[1].toFixed(1)}`);
    }
  }
  return out.length < 2 ? '' : `M${out.join('L')}`;
}

/** The offside plane in the frame: its fill, its line on the ground, and how it fades towards the top. */
export const PLANE_HEIGHT = 2.44;
export const plane = (() => {
  const across: P2[] = [[lineX, 0], [lineX, pitch.width]];
  const ground = framePath(across);
  const top = framePath(across, PLANE_HEIGHT);
  const reversed = `L${top.slice(1).split('L').reverse().join('L')}Z`;
  // The fade runs square to the ground line, as far as the top edge, by where the play is.
  const [a, b] = [pixelOf(lineX, 0, 30)!, pixelOf(lineX, 0, 45)!];
  const up = pixelOf(lineX, PLANE_HEIGHT, 37.5)!;
  const length = Math.hypot(b[0] - a[0], b[1] - a[1]);
  const normal = [(b[1] - a[1]) / length, -(b[0] - a[0]) / length];
  const mid = pixelOf(lineX, 0, 37.5)!;
  const far = (up[0] - mid[0]) * normal[0] + (up[1] - mid[1]) * normal[1];
  return { fill: ground + reversed, ground, top, fade: { x1: mid[0], y1: mid[1], x2: mid[0] + normal[0] * far, y2: mid[1] + normal[1] * far } };
})();

const SCALE = 2;
/** Fill a body's outline as the camera sees it. `keep` drops triangles by their centre's distance from the goal line. */
function drawBody(ctx: CanvasRenderingContext2D, g: BodyGeometry, keep?: (x: number) => boolean) {
  const n = g.positions.length / 3;
  const px = new Float32Array(2 * n);
  for (let i = 0; i < n; i += 1) {
    const [x, y, z] = [g.positions[3 * i] - CX, g.positions[3 * i + 1] - CY, g.positions[3 * i + 2] - CZ];
    const depth = RZ[0] * x + RZ[1] * y + RZ[2] * z;
    const p = distortPixel([(K.focal * (RX[0] * x + RX[1] * y + RX[2] * z)) / depth + K.cx, (K.focal * (RY[0] * x + RY[1] * y + RY[2] * z)) / depth + K.cy], K)!;
    px[2 * i] = p[0] * SCALE;
    px[2 * i + 1] = p[1] * SCALE;
  }
  ctx.beginPath();
  for (let t = 0; t < g.indices.length; t += 3) {
    const [a, b, c] = [g.indices[t], g.indices[t + 1], g.indices[t + 2]];
    const [ax, ay, bx, by, cx, cy] = [px[2 * a], px[2 * a + 1], px[2 * b], px[2 * b + 1], px[2 * c], px[2 * c + 1]];
    // One side only: front and back would cancel out.
    if ((bx - ax) * (cy - ay) - (by - ay) * (cx - ax) >= 0) continue;
    if (keep && !keep((g.positions[3 * a] + g.positions[3 * b] + g.positions[3 * c]) / 3)) continue;
    ctx.moveTo(ax, ay);
    ctx.lineTo(bx, by);
    ctx.lineTo(cx, cy);
  }
  ctx.fill();
  ctx.stroke();
}
const canvasOf = () => {
  const canvas = document.createElement('canvas');
  [canvas.width, canvas.height] = [W * SCALE, H * SCALE];
  const ctx = canvas.getContext('2d')!;
  ctx.lineWidth = 0.8;
  return { canvas, ctx };
};
const urlOf = (canvas: HTMLCanvasElement) => new Promise<string>((done) => canvas.toBlob((b) => done(URL.createObjectURL(b!)), 'image/png'));

export interface Outlines {
  /** Everybody's body over the frame, in their team's colour. */
  readonly bodies: string;
  /** Black where someone stands in front of the offside plane: it passes behind them. */
  readonly inFront: string;
}
export async function outlinesOf(bodies: ReadonlyMap<string, BodyGeometry>, colours: Readonly<Record<Kit, string>>): Promise<Outlines> {
  const all = canvasOf();
  const front = canvasOf();
  front.ctx.fillStyle = front.ctx.strokeStyle = '#000';
  // Furthest from the camera first, so that nearer people cover them.
  const far = (key: string) => { const p = people.find((q) => q.key === key)!; return Math.hypot(p.x - CX, p.z - CZ); };
  for (const [key, g] of [...bodies].filter(([k]) => people.some((p) => p.key === k)).sort((a, b) => far(b[0]) - far(a[0]))) {
    all.ctx.fillStyle = all.ctx.strokeStyle = colours[people.find((p) => p.key === key)!.kit];
    drawBody(all.ctx, g);
    drawBody(front.ctx, g, (x) => x > lineX);
    await new Promise((r) => setTimeout(r));
  }
  return { bodies: await urlOf(all.canvas), inFront: await urlOf(front.canvas) };

}

/**
 * The bodies as the recording camera sees them, drawn once into pictures
 * that lie over the frame: everybody's body, and who stands in front of
 * the offside plane (so that it passes behind them).
 */
import { useEffect, useState } from 'react';
import type { BodyGeometry } from '../../bodies/glb';
import { distortPixel, framePixel, intrinsicsOf } from '../../scene/virtual-camera';
import type { WorldCamera } from '../../world/world-api';
import type { P2 } from '../pitch';
import { PLANE_HEIGHT } from './World';

export interface PlacedBody {
  readonly key: string;
  readonly geometry: BodyGeometry;
  readonly offset: readonly [number, number, number];
  readonly colour: string;
}
export interface Silhouettes {
  readonly bodies: string;
  /** Black where someone stands in front of the plane (null: no plane). */
  readonly inFront: string | null;
}

/** Fill a body's outline as the camera sees it. `keep` drops triangles by their centre's place along the pitch. */
function drawBody(ctx: CanvasRenderingContext2D, camera: WorldCamera, body: PlacedBody, scale: number, keep?: (x: number) => boolean) {
  const k = intrinsicsOf(camera);
  const [RX, RY, RZ] = camera.rotation_world_to_camera;
  const [CX, CY, CZ] = camera.position_m;
  const { positions, indices } = body.geometry;
  const [ox, oy, oz] = body.offset;
  const n = positions.length / 3;
  const px = new Float32Array(2 * n);
  for (let i = 0; i < n; i += 1) {
    const [x, y, z] = [positions[3 * i] + ox - CX, positions[3 * i + 1] + oy - CY, positions[3 * i + 2] + oz - CZ];
    const depth = RZ[0] * x + RZ[1] * y + RZ[2] * z;
    const p = depth > 0 ? distortPixel([(k.focal * (RX[0] * x + RX[1] * y + RX[2] * z)) / depth + k.cx, (k.focal * (RY[0] * x + RY[1] * y + RY[2] * z)) / depth + k.cy], k) : null;
    px[2 * i] = p === null ? NaN : p[0] * scale;
    px[2 * i + 1] = p === null ? NaN : p[1] * scale;
  }
  ctx.beginPath();
  for (let t = 0; t < indices.length; t += 3) {
    const [a, b, c] = [indices[t], indices[t + 1], indices[t + 2]];
    const [ax, ay, bx, by, cx, cy] = [px[2 * a], px[2 * a + 1], px[2 * b], px[2 * b + 1], px[2 * c], px[2 * c + 1]];
    // One side only: front and back would cancel out. (Not a number, behind the camera, fails this too.)
    if (!((bx - ax) * (cy - ay) - (by - ay) * (cx - ax) < 0)) continue;
    if (keep && !keep((positions[3 * a] + positions[3 * b] + positions[3 * c]) / 3 + ox)) continue;
    ctx.moveTo(ax, ay);
    ctx.lineTo(bx, by);
    ctx.lineTo(cx, cy);
  }
  ctx.fill();
  ctx.stroke();
}
const canvasOf = (width: number, height: number) => {
  const canvas = document.createElement('canvas');
  [canvas.width, canvas.height] = [width, height];
  const ctx = canvas.getContext('2d')!;
  ctx.lineWidth = 0.8;
  return { canvas, ctx };
};
const urlOf = (canvas: HTMLCanvasElement) =>
  new Promise<string>((done, fail) => canvas.toBlob((b) => (b ? done(URL.createObjectURL(b)) : fail(new Error('No picture'))), 'image/png'));

async function draw(camera: WorldCamera, bodies: readonly PlacedBody[], planeX: number | null, stopped: () => boolean): Promise<Silhouettes | null> {
  // Twice the frame's size for a small one, so that the outlines stay smooth zoomed in.
  const scale = camera.image_width > 1500 ? 1 : 2;
  const [w, h] = [camera.image_width * scale, camera.image_height * scale];
  const all = canvasOf(w, h);
  const front = canvasOf(w, h);
  front.ctx.fillStyle = front.ctx.strokeStyle = '#000';
  const [CX, , CZ] = camera.position_m;
  const far = ({ geometry: { positions: p } }: PlacedBody) => Math.hypot(p[0] - CX, p[2] - CZ);
  // Furthest from the camera first, so that nearer people cover them.
  for (const body of [...bodies].sort((a, b) => far(b) - far(a))) {
    all.ctx.fillStyle = all.ctx.strokeStyle = body.colour;
    drawBody(all.ctx, camera, body, scale);
    // The camera's side of the plane is the near one.
    if (planeX !== null) drawBody(front.ctx, camera, body, scale, CX > planeX ? (x) => x > planeX : (x) => x < planeX);
    await new Promise((r) => setTimeout(r));
    if (stopped()) return null;
  }
  return { bodies: await urlOf(all.canvas), inFront: planeX === null ? null : await urlOf(front.canvas) };
}

/** Drawn again whenever `bodies` (keep it the same while nothing changes) or the plane does; the last ones stay until then. */
export function useSilhouettes(camera: WorldCamera | null, bodies: readonly PlacedBody[] | null, planeX: number | null): Silhouettes | null {
  const [made, setMade] = useState<{ readonly of: readonly PlacedBody[]; readonly planeX: number | null; readonly pictures: Silhouettes } | null>(null);
  useEffect(() => {
    if (camera === null || bodies === null || bodies.length === 0) return;
    let on = true;
    void draw(camera, bodies, planeX, () => !on).then((pictures) => {
      if (on && pictures !== null) setMade({ of: bodies, planeX, pictures });
    }, () => undefined);
    return () => {
      on = false;
    };
  }, [camera, bodies, planeX]);
  useEffect(() => {
    if (made === null) return;
    const { pictures } = made;
    return () => {
      URL.revokeObjectURL(pictures.bodies);
      if (pictures.inFront !== null) URL.revokeObjectURL(pictures.inFront);
    };
  }, [made]);
  if (made === null || made.of !== bodies) return null;
  return made.planeX === planeX ? made.pictures : { bodies: made.pictures.bodies, inFront: null };
}

export interface FramePlane {
  /** Path data in frame pixels: the plane's face, its line on the ground, its top edge. */
  readonly fill: string;
  readonly ground: string;
  readonly top: string;
  /** Where its colour runs from and to: firmest on the grass. */
  readonly fade: { readonly x1: number; readonly y1: number; readonly x2: number; readonly y2: number };
}
/** The offside plane in the frame, from touchline to touchline. */
export function planeOf(camera: WorldCamera, x: number, pitchWidth: number, playZ: number): FramePlane | null {
  const N = 64;
  const along = (y: number) => {
    const out: P2[] = [];
    for (let i = 0; i <= N; i += 1) {
      const p = framePixel(camera, [x, y, (pitchWidth * i) / N]);
      if (p !== null && Math.abs(p[0]) < 6 * camera.image_width && Math.abs(p[1]) < 6 * camera.image_height) out.push(p);
    }
    return out;
  };
  const text = (points: readonly P2[]) => points.map((p) => `${p[0].toFixed(1)} ${p[1].toFixed(1)}`).join('L');
  const [low, high] = [along(0), along(PLANE_HEIGHT)];
  const [a, b, up] = [framePixel(camera, [x, 0, playZ - 5]), framePixel(camera, [x, 0, playZ + 5]), framePixel(camera, [x, PLANE_HEIGHT, playZ])];
  const mid = framePixel(camera, [x, 0, playZ]);
  if (low.length < 2 || high.length < 2 || !a || !b || !up || !mid) return null;
  // The fade runs square to the ground line, as far as the top edge, by where the play is.
  const length = Math.hypot(b[0] - a[0], b[1] - a[1]) || 1;
  const [nx, ny] = [(b[1] - a[1]) / length, -(b[0] - a[0]) / length];
  const far = (up[0] - mid[0]) * nx + (up[1] - mid[1]) * ny;
  return {
    fill: `M${text(low)}L${text([...high].reverse())}Z`,
    ground: `M${text(low)}`,
    top: `M${text(high)}`,
    fade: { x1: mid[0], y1: mid[1], x2: mid[0] + nx * far, y2: mid[1] + ny * far },
  };
}

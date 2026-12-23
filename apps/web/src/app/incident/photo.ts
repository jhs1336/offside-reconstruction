/**
 * The frame as something the 3D can wear. Seen from the recording camera,
 * every spot of the world has one place in the frame, so the frame can be
 * laid over the pitch, the stands and everyone's body: from that camera it
 * is the photograph itself, and from anywhere else the photograph has depth.
 *
 * Two pictures are needed: the frame, and the same without the people. When
 * the camera moves, a body no longer covers its own place on the grass
 * behind it, and there must not be a second one lying there.
 */
import { LinearFilter, LinearMipmapLinearFilter, Texture } from 'three';
import type { ScenePerson } from '../../selection/selection-api';

export interface Photo {
  readonly frame: Texture;
  readonly empty: Texture;
}

const loaded = async (src: string): Promise<HTMLImageElement> => {
  const image = new Image();
  image.src = src;
  await image.decode();
  return image;
};
/** Its colours are used as they are: what they are drawn over is in the screen's colours already. */
function textureOf(source: HTMLImageElement | HTMLCanvasElement): Texture {
  const texture = new Texture(source as HTMLImageElement);
  texture.minFilter = LinearMipmapLinearFilter;
  texture.magFilter = LinearFilter;
  texture.anisotropy = 8;
  texture.needsUpdate = true;
  return texture;
}
const canvasOf = (width: number, height: number) => {
  const canvas = document.createElement('canvas');
  [canvas.width, canvas.height] = [Math.max(1, width), Math.max(1, height)];
  return { canvas, ctx: canvas.getContext('2d')! };
};

/** Fill what was cut out from its surroundings: ever smaller copies, in which the holes close, are laid under it. */
function fill(cut: HTMLCanvasElement): void {
  const smaller: HTMLCanvasElement[] = [];
  for (let from = cut; from.width > 2 && from.height > 2;) {
    const half = canvasOf(from.width >> 1, from.height >> 1);
    half.ctx.drawImage(from, 0, 0, half.canvas.width, half.canvas.height);
    smaller.push(half.canvas);
    from = half.canvas;
  }
  const ctx = cut.getContext('2d')!;
  ctx.globalCompositeOperation = 'destination-over';
  ctx.imageSmoothingQuality = 'high';
  for (const s of smaller) ctx.drawImage(s, 0, 0, cut.width, cut.height);
}

/** `outlines`: everyone's body as the camera sees it (null: none drawn); whoever has none is cut out by their box. */
export async function photoOf(src: string, people: readonly ScenePerson[], bodies: ReadonlySet<string>, outlines: string | null): Promise<Photo> {
  const [image, shapes] = await Promise.all([loaded(src), outlines === null ? null : loaded(outlines)]);
  const [w, h] = [image.naturalWidth, image.naturalHeight];
  const { canvas, ctx } = canvasOf(w, h);
  ctx.drawImage(image, 0, 0);
  ctx.globalCompositeOperation = 'destination-out';
  for (const { key, box: b } of people) {
    if (b === null) continue;
    const tall = b.y_max - b.y_min;
    const pad = tall * (shapes !== null && bodies.has(key) ? 0.16 : 0.05);
    const [x, y, across, down] = [b.x_min - pad, b.y_min - pad, b.x_max - b.x_min + 2 * pad, tall + 2 * pad];
    ctx.save();
    ctx.beginPath();
    ctx.roundRect(x, y, across, down, pad);
    if (shapes !== null && bodies.has(key)) {
      // Drawn all round: hair, a loose shirt and boots reach past the body in them, and what is left of them would tint the grass.
      ctx.clip();
      const k = shapes.naturalWidth / w;
      for (const reach of [0.04, 0.08, 0.12]) {
        for (let i = 0; i < 12; i += 1) {
          const [dx, dy] = [Math.cos((i * Math.PI) / 6) * reach * tall, Math.sin((i * Math.PI) / 6) * reach * tall];
          ctx.drawImage(shapes, (x - dx) * k, (y - dy) * k, across * k, down * k, x, y, across, down);
        }
      }
    } else ctx.fill();
    ctx.restore();
  }
  fill(canvas);
  return { frame: textureOf(image), empty: textureOf(canvas) };
}

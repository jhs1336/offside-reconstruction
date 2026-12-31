/**
 * A call as a lens without any bend would have filmed it. The app's 3D is drawn
 * through such a lens, and a real one bends the picture: by up to 15 pixels in
 * the corners of these frames. So the frame is straightened before the two are
 * laid over each other, and the camera that goes with it has no bend either:
 * whatever is drawn through it fits both.
 */
import { intrinsicsOf } from '../../../src/scene/virtual-camera';
import { loadCall, useLoaded, type Call, type CallId } from './calls';

/** Larger than the frame, so that drawing it anew does not soften it. */
const WIDTH = 1920;
const DEG = 360 / Math.PI;

/** `k` and `s2` as in `virtual-camera`: a point r from the middle belongs at r / (1 + k r² / s2). `grow`: enlarged by this, so that no edge is left empty. */
async function redraw(src: string, width: number, height: number, k: number, s2: number, grow: number): Promise<string> {
  const image = new Image();
  image.src = src;
  await image.decode();
  const canvas = document.createElement('canvas');
  const ctx = canvas.getContext('2d', { willReadFrequently: true })!;
  [canvas.width, canvas.height] = [width, height];
  ctx.drawImage(image, 0, 0, width, height);
  const { data: from } = ctx.getImageData(0, 0, width, height);
  const h = Math.round((WIDTH * height) / width);
  const out = new ImageData(WIDTH, h);
  const step = width / WIDTH / grow;
  for (let j = 0; j < h; j += 1) {
    // In pieces, so that the page goes on meanwhile.
    if (j % 60 === 59) await new Promise((r) => setTimeout(r));
    const dy = (j + 0.5 - h / 2) * step;
    for (let i = 0; i < WIDTH; i += 1) {
      const dx = (i + 0.5 - WIDTH / 2) * step;
      const c = (k * (dx * dx + dy * dy)) / s2;
      const bent = Math.abs(c) < 1e-9 ? 1 : (1 - Math.sqrt(1 - 4 * c)) / (2 * c);
      const x = Math.min(width - 1.001, Math.max(0, width / 2 + dx * bent - 0.5));
      const y = Math.min(height - 1.001, Math.max(0, height / 2 + dy * bent - 0.5));
      const [x0, y0] = [Math.floor(x), Math.floor(y)];
      const [u, v] = [x - x0, y - y0];
      const [a, to] = [4 * (y0 * width + x0), 4 * (j * WIDTH + i)];
      const b = a + 4 * width;
      for (let n = 0; n < 3; n += 1) out.data[to + n] = (from[a + n] * (1 - u) + from[a + 4 + n] * u) * (1 - v) + (from[b + n] * (1 - u) + from[b + 4 + n] * u) * v;
      out.data[to + 3] = 255;
    }
  }
  [canvas.width, canvas.height] = [WIDTH, h];
  ctx.putImageData(out, 0, 0);
  return new Promise((done, fail) => canvas.toBlob((blob) => (blob ? done(URL.createObjectURL(blob)) : fail(new Error('No picture'))), 'image/jpeg', 0.93));
}

const made = new Map<CallId, Promise<Call>>();
function loadStraight(id: CallId): Promise<Call> {
  const straight = made.get(id) ?? loadCall(id).then(async (call): Promise<Call> => {
    const { selection, world } = call.scene;
    const camera = world.camera!;
    const { focal, cx, cy, width: w, height: h, lensK: k } = intrinsicsOf(camera);
    const s2 = (w * w + h * h) / 4;
    const grow = Math.max(1, 1 + k);
    const put = (x: number, y: number) => {
      const by = grow / (1 + (k * ((x - w / 2) ** 2 + (y - h / 2) ** 2)) / s2);
      return [w / 2 + (x - w / 2) * by, h / 2 + (y - h / 2) * by] as const;
    };
    const people = selection.people.map((p) => {
      if (p.box === null) return p;
      const [[x_min, y_min], [x_max, y_max]] = [put(p.box.x_min, p.box.y_min), put(p.box.x_max, p.box.y_max)];
      return { ...p, box: { ...p.box, x_min, y_min, x_max, y_max } };
    });
    const through = {
      ...camera, lens_k: 0, focal_px: focal * grow,
      principal_point_px: [w / 2 + (cx - w / 2) * grow, h / 2 + (cy - h / 2) * grow] as const,
      fov_deg: [Math.atan(w / 2 / focal / grow) * DEG, Math.atan(h / 2 / focal / grow) * DEG] as const,
    };
    return { ...call, frame: await redraw(call.frame, w, h, k, s2, grow), scene: { ...call.scene, selection: { ...selection, people }, world: { ...world, camera: through } } };
  });
  made.set(id, straight);
  return straight;
}
export const useStraight = (id: CallId, wanted: boolean) => useLoaded(id, loadStraight, wanted);
